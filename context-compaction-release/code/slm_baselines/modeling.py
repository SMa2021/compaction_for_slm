"""Text-only Qwen3.5 loading and timed, deterministic single-example generation."""

import time


def load_model(config):
    import torch
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM

    if config["quantization"] != "nf4" or config["compute_dtype"] != "bfloat16":
        raise ValueError("This loader implements NF4 with BF16 computation only")
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires the NVIDIA GPU; refusing CPU offload.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The configured experiment requires BF16 CUDA support.")
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    full_config = AutoConfig.from_pretrained(config["model"], revision=config["revision"])
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    # Map the released multimodal checkpoint's text weights into the text model.
    # Missing text weights must fail instead of silently evaluating random tensors.
    model, loading = Qwen3_5ForCausalLM.from_pretrained(
        config["model"], revision=config["revision"], config=full_config.text_config,
        key_mapping={r"^model\.language_model\.": "model."},
        dtype=torch.bfloat16, quantization_config=quantization,
        device_map={"": 0}, attn_implementation="sdpa", output_loading_info=True,
    )
    if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise RuntimeError(f"Text checkpoint loading failed: {loading}")
    unexpected = [key for key in loading.get("unexpected_keys", [])
                  if not key.startswith(("mtp.", "model.visual."))]
    if unexpected:
        raise RuntimeError(f"Unexpected non-vision checkpoint weights: {unexpected}")
    model.eval()
    return model, tokenizer


def chat_ids(tokenizer, system, user):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
    )


def generate(model, tokenizer, system, user, max_new_tokens, max_input_tokens):
    import torch

    ids = chat_ids(tokenizer, system, user)
    if len(ids) > max_input_tokens:
        raise ValueError(
            f"Prompt has {len(ids)} tokens, exceeding {max_input_tokens}. "
            "Increase the explicit limit; full-context inputs are never silently truncated."
        )
    inputs = torch.tensor([ids], dtype=torch.long, device="cuda:0")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs),
            max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
            use_cache=True, pad_token_id=tokenizer.pad_token_id, logits_to_keep=1,
        )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    generated = output[0, len(ids):].tolist()
    return {
        "text": tokenizer.decode(generated, skip_special_tokens=True),
        "input_tokens": len(ids), "output_tokens": len(generated),
        "generation_seconds": seconds,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "hit_output_limit": len(generated) == max_new_tokens and generated[-1] not in (
            [model.generation_config.eos_token_id] if isinstance(model.generation_config.eos_token_id, int)
            else (model.generation_config.eos_token_id or [])
        ),
    }
