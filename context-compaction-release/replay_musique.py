"""Replay a saved MuSiQue reader input and optionally regenerate its synopsis."""

import argparse
import json

from verify_results import MATCHED, OUTPUTS, ROOT, load_cases, read
from compaction_dpo.core import READER, fingerprint, reader_message
from compaction_dpo.modeling import Runtime
from full_compaction_training.protocol import Config
from slm_baselines.common import extract_answer


WRITERS = {
    ("matched", "prompted_memory_rag512"): "base",
    ("matched", "nll1250_memory_rag512"): "nll1250",
    ("qwen1500", "memory_rag512"): "qwen1500",
    ("gpt1000", "memory_rag512"): "gpt1000",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=("matched", "qwen1500", "gpt1000"), default="matched")
    parser.add_argument("--condition", help="Defaults to the trained memory condition")
    parser.add_argument("--id", help="Defaults to the first saved question ID")
    parser.add_argument("--regenerate-memory", action="store_true")
    args = parser.parse_args()
    panel = {row["id"]: row for row in read(MATCHED / "data.json")["records"]}
    condition = args.condition or ("nll1250_memory_rag512" if args.run == "matched" else "memory_rag512")
    conditions = (read(MATCHED / "manifest.json")["conditions"] if args.run == "matched" else
                  read(OUTPUTS / "musique-final-judges-20261209/manifest.json")["conditions"])
    if condition not in conditions:
        parser.error(f"Conditions for {args.run}: {', '.join(conditions)}")
    sid = args.id or next(iter(panel))
    if sid not in panel:
        parser.error(f"Unknown question ID: {sid}")
    writer = WRITERS.get((args.run, condition))
    if args.regenerate_memory and writer is None:
        parser.error("Memory regeneration requires a writer condition")

    row = load_cases(args.run, panel, conditions)[condition][sid]
    config_dir = ROOT / "code/configs"
    config = read(config_dir / "full_compaction_qwen_20261125.json")
    config["model_config"] = str(config_dir / "mised_qwen35_4b.json")
    runtime = Runtime(Config(**config).validate())
    qa = dict(panel[sid]["qas"][0], retrieved=row["retrieved_evidence"])
    memory = row["memory"]
    prefix = runtime.ids(READER, reader_message(memory, qa))
    if fingerprint(prefix) != row["answer"]["generation"]["prefix_sha256"]:
        raise ValueError("Reader prefix disagrees with the archived generation")
    result = {"id": sid, "run": args.run, "condition": condition, "question": qa["question"],
              "reference": qa["answers"][0], "saved_prediction": row["answer"]["prediction"],
              "saved_nll": row["final_nll"]}
    if args.regenerate_memory:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        if writer != "base":
            state = load_file(str(ROOT / "adapters" / writer / "adapter_model.safetensors"))
            set_peft_model_state_dict(runtime.model, state, adapter_name="judge")
            expected = read(ROOT / "adapters/manifest.json")[writer]["policy_sha256"]
            if runtime.adapter_digest("judge") != expected:
                raise ValueError("Loaded adapter disagrees with the archived policy")
        source = {key: panel[sid][key] for key in ("id", "source", "source_tokens")}
        arm = "nll" if writer == "base" else "judge"
        candidate = runtime.generate_memory(arm, source, 0, 0, evaluation=True)
        memory = candidate["memory"] if candidate["valid"] else ""
        prefix = runtime.ids(READER, reader_message(memory, qa))
        result.update(regenerated_memory_tokens=candidate["tokens"],
                      regenerated_memory_failure=candidate["failure"],
                      memory_matches_archive=(memory == row["memory"]))
    target = runtime.tok.encode(qa["answers"][0], add_special_tokens=False)
    result["replayed_nll"] = -runtime.reference_logp(prefix, target) / len(target)
    with runtime.frozen():
        generation = runtime._generate(READER, reader_message(memory, qa),
                                       runtime.base_cfg["max_answer_tokens"], runtime.cfg.seed, False)
    result["replayed_prediction"] = extract_answer(generation["text"])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
