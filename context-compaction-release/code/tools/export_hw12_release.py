"""Export the allowlisted HW12 reproducibility files from the experiment host."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys


RUNS = Path("artifacts/full-compaction-20261125")
SNAPSHOT = RUNS / "source-snapshot"
MATCHED = "musique-final-matched-20261208"
JUDGES = "musique-final-judges-20261209"
TACO = Path("artifacts/taco-transfer-20261206")
CHECKPOINTS = {
    "nll1250": "nll-1250-20261205/nll-weighted/epoch-004",
    "nll1750": "nll-1750-20261206/nll-weighted/epoch-006",
    "gpt1000": "feedback-1000-20261129/gpt-strict/epoch-003",
    "qwen1500": "qwen-1500-20261202/qwen-strict/epoch-005",
}
MODULES = (
    "clean_test_baselines", "compaction_dpo", "compaction_dpo_branches",
    "compaction_dpo_independent", "experiments/retrieval_memory",
    "feedback_extension", "feedback_revision", "full_compaction_training",
    "judge_training", "mised_baselines", "qwen_continuation", "qwen_more",
    "slm_baselines",
)
TOOLS = (
    "audit_musique_passage_overlap", "continue_feedback_1000",
    "continue_nll_1250", "continue_nll_blocks", "continue_qwen_1250",
    "continue_qwen_1500", "evaluate_compaction_no_titles", "evaluate_dev49_loras",
    "evaluate_qwen_1500_no_titles", "evaluate_musique_final_judges",
    "hop_memory_pilot_v2", "launch_feedback_revision", "plot_dev49_lora_frontier",
    "run_feedback_revision", "run_musique_final_matched", "taco_sandbox",
    "taco_transfer",
)
SCRIPTS = (
    "run_full_compaction_inspection", "run_feedback_revision",
    "run_musique_final_matched", "run_musique_final_judges", "run_taco_transfer",
)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def jsonl_gz(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        with gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as stream:
            for row in rows:
                stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                              + "\n").encode())


def copy_verified_run(source, target, extra=()):
    completion = read(source / "COMPLETE.json")
    if sha(source / "results.json") != completion["results_sha256"]:
        raise ValueError(f"Invalid completion hash for {source}")
    for name in ("results.json", "COMPLETE.json", *extra):
        copy_file(source / name, target / name)


def copy_code(project, dest):
    for folder in MODULES:
        frozen = project / SNAPSHOT / folder
        source = frozen if frozen.is_dir() else project / folder
        for path in sorted(source.glob("*.py")):
            copy_file(path, dest / folder / path.name)
    copy_file(project / "experiments/__init__.py", dest / "experiments/__init__.py")
    for name in TOOLS:
        source = project / "tools" / (name + ".py")
        if source.is_file():
            copy_file(source, dest / "tools" / source.name)
    for name in SCRIPTS:
        source = project / "scripts" / (name + ".sh")
        copy_file(source, dest / "scripts" / source.name)
    copy_file(Path(__file__), dest / "tools/export_hw12_release.py")
    for name in ("mised_qwen35_4b.json", "full_compaction_qwen_20261125.json",
                 "full_compaction_gpt_20261125.json", "full_compaction_nll_20261125.json"):
        copy_file(project / SNAPSHOT / "configs" / name, dest / "configs" / name)


def copy_outputs(project, out):
    base = project / RUNS
    matched = base / MATCHED
    panel = read(matched / "data.json")["records"]
    ids = [r["id"] for r in panel]
    data_hash = sha(matched / "data.json")
    copy_verified_run(matched, out / MATCHED, ("manifest.json", "data.json",
                                                 "reader-preflight.json"))
    manifest = read(matched / "manifest.json")
    if manifest["data_sha256"] != data_hash:
        raise ValueError("The frozen MuSiQue inputs changed")
    for label, source, conditions in (
        ("matched", matched, manifest["conditions"]),
        ("gpt1000", base / JUDGES / "gpt1000", ("memory_rag512", "matched_rag")),
        ("qwen1500", base / JUDGES / "qwen1500", ("memory_rag512", "matched_rag")),
    ):
        def rows():
            for sid in ids:
                for condition in conditions:
                    row = read(source / "cases" / sid / (condition + ".json"))
                    if (row["id"], row["condition"], row["data_sha256"]) != (sid, condition, data_hash):
                        raise ValueError(f"Stale output for {label}/{sid}/{condition}")
                    yield row
        jsonl_gz(out / "musique-cases" / (label + ".jsonl.gz"), rows())
    jsonl_gz(out / "musique-cases/retrieval-rankings.jsonl.gz", (
        dict(read(path), cache_key=path.stem) for path in sorted((matched / "retrieval").glob("*.json"))
    ))
    copy_verified_run(base / JUDGES, out / JUDGES, ("manifest.json",))
    for arm in ("gpt1000", "qwen1500"):
        copy_verified_run(base / JUDGES / arm, out / JUDGES / arm, ("reader-preflight.json",))
    copy_verified_run(project / TACO, out / TACO.name, ("manifest.json", "run-config.json"))
    for name in ("clean-dev49-20261204", "clean-dev49-loras-20261204",
                 "nll-1250-20261205", "nll-1750-20261206"):
        source = base / name
        files = tuple(n for n in ("selection.json", "question-ids.txt", "plan.json",
                                   "config.json", "gap-rule.json", "manifest.json")
                      if (source / n).is_file())
        copy_verified_run(source, out / name, files)
    copy_file(base / "nll-1250-20261205/frontier/frontier-data.csv",
              out / "nll-1250-20261205/frontier/frontier-data.csv")
    copy_file(base / "official-validation-disjoint-audit-20261204.json",
              out / "official-validation-disjoint-audit.json")
    copy_file(project / "artifacts/retrieval-memory-models/models.json",
              out / "retrieval-models.json")
    for run, arm in (("feedback-1000-20261129", "gpt-strict"),
                     ("qwen-1500-20261202", "qwen-strict")):
        copy_file(base / run / "plan.json", out / run / "plan.json")
        copy_file(base / run / arm / "manifest.json", out / run / arm / "manifest.json")
    protected = read(base / "nll-1750-20261206/data.json")
    write_json(out / "training-and-development-ids.json", {
        "splits": {
            split: [{"source_id": rec["id"], "question_ids": [q["id"] for q in rec["qas"]]}
                    for rec in rows]
            for split, rows in protected["splits"].items()
        },
        "input_files": protected["provenance"]["input_files"],
        "original_training_order_sha256": protected["provenance"]["original_training_order_sha256"],
        "dev49_question_ids": protected["provenance"]["dev49_question_ids"],
    })


def copy_adapters(project, destination, outputs):
    from safetensors.torch import load_file
    from compaction_dpo.modeling import tensor_digest

    matched = read(outputs / MATCHED / "results.json")
    judges = read(outputs / JUDGES / "results.json")
    taco = read(outputs / TACO.name / "results.json")
    expected = {
        "nll1250": matched["policies"]["nll1250"],
        "nll1750": taco["policy"],
        **{key: value["policy"] for key, value in judges["judges"].items()},
    }
    manifest = {}
    for name, epoch in CHECKPOINTS.items():
        checkpoint = project / RUNS / epoch / "checkpoint/peft/judge"
        exported = destination / name
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            copy_file(checkpoint / filename, exported / filename)
        weights = exported / "adapter_model.safetensors"
        tensors = load_file(str(weights))
        if tensor_digest(tensors) != expected[name]:
            raise ValueError(f"{name} does not match the evaluated policy")
        manifest[name] = {
            "policy_sha256": expected[name], "file_sha256": sha(weights),
            "parameters": sum(x.numel() for x in tensors.values()),
        }
    write_json(destination / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    destination = args.destination.resolve()
    sys.path.insert(0, str(project / SNAPSHOT))
    copy_code(project, destination / "code")
    copy_outputs(project, destination / "outputs")
    copy_adapters(project, destination / "adapters", destination / "outputs")


if __name__ == "__main__":
    main()
