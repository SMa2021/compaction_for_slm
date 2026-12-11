"""Recompute the main evaluation tables from saved outputs without a GPU."""

import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
MATCHED = OUTPUTS / "musique-final-matched-20261208"
JUDGES = OUTPUTS / "musique-final-judges-20261209"
TACO = OUTPUTS / "taco-transfer-20261206"
BOOTSTRAP_SEED = 20261208

sys.path.insert(0, str(ROOT / "code"))
from clean_test_baselines.inference import summary
from clean_test_baselines.report import paired
from compaction_dpo.data import paragraph_groups
from slm_baselines.common import answer_scores


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check(actual, expected, label):
    if isinstance(actual, dict) and isinstance(expected, dict) and actual.keys() == expected.keys():
        for key in actual:
            check(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected):
        for index, (a, b) in enumerate(zip(actual, expected)):
            check(a, b, f"{label}[{index}]")
    elif isinstance(actual, float) and isinstance(expected, (float, int)):
        if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{label}: {actual} != {expected}")
    elif actual != expected:
        raise ValueError(f"Mismatch in {label}")


def verify_files():
    for completion in sorted(OUTPUTS.rglob("COMPLETE.json")):
        result = completion.with_name("results.json")
        check(sha(result), read(completion)["results_sha256"], str(result))
    for name, entry in read(ROOT / "adapters/manifest.json").items():
        weights = ROOT / "adapters" / name / "adapter_model.safetensors"
        check(sha(weights), entry["file_sha256"], str(weights))


def load_cases(name, records, conditions):
    groups = {condition: {} for condition in conditions}
    path = OUTPUTS / "musique-cases" / (name + ".jsonl.gz")
    data_sha = sha(MATCHED / "data.json")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            sid, condition = row["id"], row["condition"]
            label = f"{name}/{condition}/{sid}"
            if sid in groups[condition]:
                raise ValueError(f"Duplicate result for {label}")
            check(row["data_sha256"], data_sha, label)
            target = records[sid]["qas"][0]
            answer = row["answer"]
            check(answer["canonical"], answer_scores(answer["prediction"], target["answers"]), label)
            check(answer["aliases"], answer_scores(answer["prediction"], target["aliases"]), label)
            groups[condition][sid] = row
    for condition, rows in groups.items():
        check(set(rows), set(records), f"{name}/{condition} coverage")
    return groups


def verify_summaries(name, cases, expected):
    for condition, mapping in cases.items():
        rows = list(mapping.values())
        stats = {
            "all": summary(rows),
            "by_hop": {
                str(hop): summary([row for row in rows if row["hops"] == hop])
                for hop in (2, 3, 4)
            },
        }
        check(stats, expected[condition], f"{name}/{condition}")
        scores = stats["all"]
        print(f"{name}/{condition:29s}  F1 {scores['f1']:5.2f}  "
              f"PPL {scores['final_answer_ppl']:5.2f}  "
              f"reduction {scores['aggregate_evidence_reduction']:6.1%}")


def verify_musique():
    records = {row["id"]: row for row in read(MATCHED / "data.json")["records"]}
    clusters = [[row["id"] for row in group] for group in paragraph_groups(list(records.values()))]
    recorded = read(MATCHED / "results.json")
    manifest = read(MATCHED / "manifest.json")
    cases = load_cases("matched", records, manifest["conditions"])
    verify_summaries("matched", cases, recorded["summaries"])
    for left, rights in manifest["comparison_pairs"].items():
        for right in rights:
            name = f"{left}_minus_{right}"
            check(paired(cases[left], cases[right], clusters, BOOTSTRAP_SEED),
                  recorded["paired"][name], name)

    controls = ("full_context", "rag512", "rag1024", "prompted_memory_rag512", "nll1250_memory_rag512")
    r512 = [cases[condition] for condition in controls[-2:]]
    judges = read(JUDGES / "results.json")["judges"]
    for name, saved in judges.items():
        check(saved, read(JUDGES / name / "results.json"), name)
        judge_cases = load_cases(name, records, saved["summaries"])
        verify_summaries(name, judge_cases, saved["summaries"])
        comparisons = {condition: cases[condition] for condition in controls}
        comparisons["matched_rag"] = judge_cases["matched_rag"]
        for condition, comparison in comparisons.items():
            check(paired(judge_cases["memory_rag512"], comparison, clusters, BOOTSTRAP_SEED),
                  saved["paired"][condition], f"{name}/{condition}")
        r512.append(judge_cases["memory_rag512"])
    for sid in records:
        for rows in r512:
            check(rows[sid]["retrieved_evidence"], cases["rag512"][sid]["retrieved_evidence"], sid)
    print(f"MuSiQue verified on {len(records)} questions across {len(clusters)} passage groups.")


def verify_taco():
    saved = read(TACO / "results.json")
    for condition, expected in saved["summaries"].items():
        rows = [row for row in saved["rows"] if row["condition"] == condition]
        stats = {
            "passed": sum(row["score"]["passed"] for row in rows),
            "questions": len(rows),
            "pass_at_1": mean(row["score"]["passed"] for row in rows),
            "evidence_reduction": 1 - sum(row["evidence_tokens"] for row in rows)
            / sum(row["source_tokens"] for row in rows),
            "mean_total_model_tokens": mean(
                row["writer_tokens"] + row["generation"]["input_tokens"] + row["generation"]["output_tokens"]
                for row in rows
            ),
            "memory_failures": sum(row["memory_failed"] for row in rows),
            "generation_limit_hits": sum(row["generation"]["hit_limit"] for row in rows),
        }
        check(stats, expected, f"TACO/{condition}")
        print(f"TACO/{condition:24s} {stats['passed']}/{stats['questions']} passed")


if __name__ == "__main__":
    verify_files()
    verify_musique()
    verify_taco()
    print("Result and adapter checksums, scores, and paired intervals verified.")
