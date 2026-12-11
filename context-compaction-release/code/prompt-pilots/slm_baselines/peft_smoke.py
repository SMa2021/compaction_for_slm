"""Check finite QLoRA loss, gradients, real parameter updates, and measured VRAM."""

import argparse
import json
from pathlib import Path

from .common import environment, load_examples, public_input, render_context, sha256_file, write_json
from .evaluate import ANSWER_SYSTEM, answer_user, cap_context
from .modeling import chat_ids, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qwen35_4b.json")
    parser.add_argument("--data", default="data/musique/musique_ans_v1.0_train.jsonl")
    parser.add_argument("--output", default="artifacts/qlora-smoke-2048.json")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    args = parser.parse_args()
    if args.steps < 1 or args.max_seq_length < 256:
        parser.error("Use at least one step and sequence length >= 256")
    if "train" not in Path(args.data).name:
        parser.error("Use training data for the adapter smoke test")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import set_seed

    config = json.loads(Path(args.config).read_text())
    set_seed(config["seed"])
    examples = load_examples(args.data)
    model, tokenizer = load_model(config)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules="all-linear", bias="none",
    ))
    model.config.use_cache = False
    model.train()
    parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not parameters or any("lora_" not in name for name, _ in parameters):
        raise RuntimeError("Expected only LoRA adapter weights to be trainable")
    before = {name: parameter.detach().cpu().clone() for name, parameter in parameters}
    optimizer = torch.optim.AdamW([parameter for _, parameter in parameters], lr=2e-4)
    torch.cuda.reset_peak_memory_stats()
    losses, lengths, used_ids = [], [], []
    for step in range(args.steps):
        example = examples[step % len(examples)]
        public = public_input(example)
        context = render_context(public["paragraphs"])
        target = tokenizer.encode(example["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
        overhead = len(chat_ids(tokenizer, ANSWER_SYSTEM, answer_user(public["question"], "")))
        budget = args.max_seq_length - overhead - len(target) - 8
        if budget < 1:
            raise ValueError("Question and target already exceed the training sequence budget")
        context = cap_context(tokenizer, context, budget)
        prompt = chat_ids(tokenizer, ANSWER_SYSTEM, answer_user(public["question"], context))
        tokens = prompt + target
        if len(tokens) > args.max_seq_length:
            raise ValueError("Training sequence exceeds its explicit cap")
        inputs = torch.tensor([tokens], dtype=torch.long, device="cuda:0")
        labels = torch.tensor([[-100] * len(prompt) + target], dtype=torch.long, device="cuda:0")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            # Only the last prompt position and answer positions contribute to
            # shifted causal loss. Avoid allocating vocabulary logits for the
            # thousands of masked prompt positions; keep the full backbone input.
            keep = len(target) + 1
            result = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                           labels=labels[:, -keep:], logits_to_keep=keep, use_cache=False)
        if not torch.isfinite(result.loss):
            raise RuntimeError("Non-finite training loss")
        result.loss.backward()
        gradients = [p.grad for _, p in parameters if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
            raise RuntimeError("Missing or non-finite LoRA gradients")
        if not any(g.abs().max().item() > 0 for g in gradients):
            raise RuntimeError("All LoRA gradients are zero")
        torch.nn.utils.clip_grad_norm_([p for _, p in parameters], 1.0)
        optimizer.step()
        losses.append(result.loss.item())
        lengths.append(len(tokens))
        used_ids.append(example["id"])
        print(json.dumps({"step": step + 1, "loss": losses[-1], "tokens": lengths[-1]}), flush=True)
        del result, inputs, labels
    updated = [name for name, p in parameters if not torch.equal(before[name], p.detach().cpu())]
    if not updated:
        raise RuntimeError("Optimizer did not change any adapter weights")
    report = {
        "status": "passed", "purpose": "Feasibility smoke test only; not a trained compactor or quality result",
        "config": config, "environment": environment(), "dataset_sha256": sha256_file(args.data),
        "gpu": torch.cuda.get_device_name(0), "steps": args.steps, "max_seq_length": args.max_seq_length,
        "loss_logits": "answer tokens plus preceding prompt position; full backbone sequence",
        "actual_sequence_lengths": lengths, "train_ids": used_ids, "losses": losses,
        "trainable_parameters": sum(p.numel() for _, p in parameters),
        "updated_parameter_tensors": len(updated),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
