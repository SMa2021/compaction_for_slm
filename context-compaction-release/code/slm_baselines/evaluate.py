"""Evaluate fixed-solver context baselines; save resumable per-question evidence."""

import argparse
import fcntl
import json
from pathlib import Path
import time

from .common import (
    answer_scores, bm25_order, environment, extract_answer, fingerprint,
    load_examples, public_input, render_context, retained_support_fraction,
    select_examples, sha256_file, write_json,
)
from .modeling import chat_ids, generate, load_model

ANSWER_SYSTEM = (
    "Answer the question using only the supplied context. Follow evidence across "
    "passages when necessary. Return only the short answer, without explanation. "
    "If the context is insufficient, return UNKNOWN."
)
SUMMARY_SYSTEM = (
    "Compress the supplied passages into concise factual notes. Preserve named "
    "entities, dates, relationships, and links between facts. Do not add facts. "
    "These notes will be used to answer an unknown future question."
)
METHODS = ("full", "truncate", "bm25", "summary")


def answer_user(question, context):
    return f"Context:\n{context}\n\nQuestion: {question}\n\nShort answer:"


def token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


def cap_context(tokenizer, text, budget):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= budget:
        return text
    text = tokenizer.decode(ids[:budget], skip_special_tokens=True)
    # Decoding then encoding may change token boundaries.
    while token_count(tokenizer, text) > budget:
        ids = tokenizer.encode(text, add_special_tokens=False)
        text = tokenizer.decode(ids[:-1], skip_special_tokens=True)
    return text


def compact(public, method, tokenizer, config, model=None):
    started = time.perf_counter()
    raw = render_context(public["paragraphs"])
    budget = config["context_budget"]
    cost = {"input_tokens": 0, "output_tokens": 0, "generation_seconds": 0.0,
            "peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0, "hit_output_limit": False}
    if method == "full":
        context = raw
    elif method == "truncate":
        context = cap_context(tokenizer, raw, budget)
    elif method == "bm25":
        chosen = []
        for index in bm25_order(public["question"], public["paragraphs"]):
            candidate = chosen + [public["paragraphs"][index]]
            if token_count(tokenizer, render_context(candidate)) <= budget:
                chosen = candidate
        # A very long passage can exceed the entire budget. Make that case explicit.
        if chosen:
            context = render_context(chosen)
        else:
            first = bm25_order(public["question"], public["paragraphs"])[0]
            context = cap_context(tokenizer, render_context([public["paragraphs"][first]]), budget)
    elif method == "summary":
        generated = generate(
            model, tokenizer, SUMMARY_SYSTEM, "Passages:\n" + raw,
            config["max_summary_tokens"], config["max_input_tokens"],
        )
        context = cap_context(tokenizer, extract_answer(generated["text"]), budget)
        cost = generated
    else:
        raise ValueError(f"Unknown method: {method}")
    return context, cost, time.perf_counter() - started


def aggregate(rows, expected_count):
    methods = {}
    for method in sorted({row["method"] for row in rows}):
        subset = [row for row in rows if row["method"] == method]
        count = len(subset)
        average = lambda key: sum(row[key] for row in subset) / count
        support = [r["retained_support_fraction"] for r in subset if r["retained_support_fraction"] is not None]
        original = sum(r["raw_context_tokens"] for r in subset)
        retained = sum(r["context_tokens"] for r in subset)
        metrics = {
            "n": count, "expected_n": expected_count, "complete": count == expected_count,
            "answer_em": average("answer_em"), "answer_f1": average("answer_f1"),
            "mean_raw_context_tokens": average("raw_context_tokens"),
            "mean_context_tokens": average("context_tokens"),
            "retained_context_token_ratio": retained / max(original, 1),
            "mean_solver_input_tokens": average("solver_input_tokens"),
            "mean_solver_output_tokens": average("solver_output_tokens"),
            "mean_compactor_input_tokens": average("compactor_input_tokens"),
            "mean_compactor_output_tokens": average("compactor_output_tokens"),
            "mean_total_model_tokens": average("total_model_tokens"),
            "mean_compaction_seconds": average("compaction_seconds"),
            "mean_solver_generation_seconds": average("solver_generation_seconds"),
            "mean_end_to_end_seconds": average("end_to_end_seconds"),
            "peak_allocated_gib": max(r["peak_allocated_gib"] for r in subset),
            "peak_reserved_gib": max(r["peak_reserved_gib"] for r in subset),
            "answer_output_limit_rate": average("answer_hit_output_limit"),
            "summary_output_limit_rate": average("summary_hit_output_limit"),
            "mean_fully_retained_support_fraction": sum(support) / len(support) if support else None,
            "by_hops": {},
        }
        for hops in sorted({r["hops"] for r in subset}):
            group = [r for r in subset if r["hops"] == hops]
            metrics["by_hops"][str(hops)] = {
                "n": len(group),
                "answer_em": sum(r["answer_em"] for r in group) / len(group),
                "answer_f1": sum(r["answer_f1"] for r in group) / len(group),
            }
        methods[method] = metrics
    return methods


def read_results(path):
    """Recover a single torn final append; reject any earlier corruption."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    rows, valid = [], bytearray()
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError(f"Corrupt results at line {index + 1}")
            path.write_bytes(valid)
            return rows
        valid.extend(line)
    if lines and not lines[-1].endswith(b"\n"):
        with path.open("ab") as stream:
            stream.write(b"\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qwen35_4b.json")
    parser.add_argument("--data", default="data/musique/musique_ans_v1.0_dev.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--limit", type=int, default=128, help="0 means the entire labeled dev split")
    parser.add_argument("--dry-run", action="store_true", help="Validate data/config without loading model weights")
    args = parser.parse_args()
    if args.limit < 0 or len(set(args.methods)) != len(args.methods):
        parser.error("Limit must be nonnegative and methods must be unique")
    config = json.loads(Path(args.config).read_text())
    if config["context_budget"] < 1 or config["max_answer_tokens"] < 1:
        parser.error("Token budgets must be positive")
    examples = select_examples(load_examples(args.data), args.limit, config["seed"])
    signature = {
        "schema": 1, "config": config, "dataset_sha256": sha256_file(args.data),
        "ids": [e["id"] for e in examples], "methods": args.methods,
        "answer_system": ANSWER_SYSTEM, "summary_system": SUMMARY_SYSTEM,
        "code_sha256": {
            path.name: sha256_file(path) for path in sorted(Path(__file__).parent.glob("*.py"))
        },
    }
    signature["fingerprint"] = fingerprint(signature)
    if args.dry_run:
        print(json.dumps(signature, indent=2))
        return
    import torch
    from transformers import set_seed

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    writer_lock = (output / "writer.lock").open("a")
    fcntl.flock(writer_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_path = output / "manifest.json"
    current_environment = environment()
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["signature"] != signature or previous["environment"]["packages"] != current_environment["packages"]:
            raise ValueError("Run identity or dependencies changed; choose a new output directory")
    elif (output / "predictions.jsonl").exists():
        raise ValueError("Predictions exist without a manifest; choose a new output directory")
    else:
        write_json(manifest_path, {"signature": signature, "environment": current_environment})
    rows = read_results(output / "predictions.jsonl")
    done = {(r["id"], r["method"]) for r in rows}
    allowed = {(e["id"], m) for e in examples for m in args.methods}
    if len(done) != len(rows) or not done <= allowed:
        raise ValueError("Duplicate or unexpected predictions in existing run")
    if done == allowed:
        write_json(output / "metrics.json", aggregate(rows, len(examples)))
        print("Run already complete")
        return
    set_seed(config["seed"])
    model, tokenizer = load_model(config)
    write_json(output / "hardware.json", {
        "gpu": torch.cuda.get_device_name(0), "total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "torch_cuda": torch.version.cuda,
    })
    # Exclude one warmup from latency comparisons.
    generate(model, tokenizer, ANSWER_SYSTEM, answer_user("What is 1 + 1?", "1 + 1 = 2."), 8, config["max_input_tokens"])
    with (output / "predictions.jsonl").open("a", buffering=1) as stream:
        for example in examples:
            public = public_input(example)
            raw = render_context(public["paragraphs"])
            full_solver_tokens = len(chat_ids(tokenizer, ANSWER_SYSTEM, answer_user(public["question"], raw)))
            if full_solver_tokens > config["max_input_tokens"]:
                raise ValueError(f"Full context exceeds input cap for {example['id']}; no examples were silently skipped")
            for method in args.methods:
                if (example["id"], method) in done:
                    continue
                started = time.perf_counter()
                context, cost, compaction_seconds = compact(public, method, tokenizer, config, model)
                prediction = generate(
                    model, tokenizer, ANSWER_SYSTEM, answer_user(public["question"], context),
                    config["max_answer_tokens"], config["max_input_tokens"],
                )
                answer = extract_answer(prediction["text"])
                row = {
                    "id": example["id"], "method": method,
                    "hops": len(example["question_decomposition"]),
                    "question": public["question"], "prediction": answer,
                    "raw_prediction": prediction["text"], "context": context,
                    "answer": example["answer"], "answer_aliases": example.get("answer_aliases", []),
                    **answer_scores(answer, [example["answer"]] + example.get("answer_aliases", [])),
                    "raw_context_tokens": token_count(tokenizer, raw),
                    "context_tokens": token_count(tokenizer, context),
                    "full_solver_input_tokens": full_solver_tokens,
                    "solver_input_tokens": prediction["input_tokens"],
                    "solver_output_tokens": prediction["output_tokens"],
                    "compactor_input_tokens": cost["input_tokens"],
                    "compactor_output_tokens": cost["output_tokens"],
                    "total_model_tokens": sum([prediction["input_tokens"], prediction["output_tokens"], cost["input_tokens"], cost["output_tokens"]]),
                    "compaction_seconds": compaction_seconds,
                    "solver_generation_seconds": prediction["generation_seconds"],
                    "end_to_end_seconds": time.perf_counter() - started,
                    "peak_allocated_gib": max(prediction["peak_allocated_gib"], cost["peak_allocated_gib"]),
                    "peak_reserved_gib": max(prediction["peak_reserved_gib"], cost["peak_reserved_gib"]),
                    "answer_hit_output_limit": prediction["hit_output_limit"],
                    "summary_hit_output_limit": cost["hit_output_limit"],
                    "retained_support_fraction": None if method == "summary" else retained_support_fraction(example, context),
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                write_json(output / "metrics.json", aggregate(rows, len(examples)))
                print(json.dumps({key: row[key] for key in ("id", "method", "answer_em", "answer_f1", "context_tokens", "end_to_end_seconds")}), flush=True)
    print(json.dumps(aggregate(rows, len(examples)), indent=2))


if __name__ == "__main__":
    main()
