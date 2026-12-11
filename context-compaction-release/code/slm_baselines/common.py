"""Dataset validation, public model inputs, scoring, and experiment identity."""

import collections
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import string
import subprocess


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def load_examples(path):
    examples = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not examples:
        raise ValueError(f"Empty dataset: {path}")
    seen = set()
    for example in examples:
        if example["id"] in seen:
            raise ValueError(f"Duplicate question ID: {example['id']}")
        seen.add(example["id"])
        if example.get("answerable") is not True or not isinstance(example.get("answer"), str):
            raise ValueError("Use the labeled MuSiQue-Answerable train/dev data, not Full/test.")
        if not example["paragraphs"]:
            raise ValueError("Missing paragraphs")
        if not any(p["is_supporting"] for p in example["paragraphs"]):
            raise ValueError("Missing supporting-paragraph annotations")
        indices = [p["idx"] for p in example["paragraphs"]]
        if len(set(indices)) != len(indices):
            raise ValueError("Duplicate paragraph indices")
    return examples


def select_examples(examples, limit, seed):
    # Independent of dataset order; pilot IDs are a prefix of the full run.
    ordered = sorted(examples, key=lambda e: fingerprint([seed, e["id"]]))
    return ordered if limit == 0 else ordered[:limit]


def public_input(example):
    # Keep labels and gold decomposition out of every model/compactor input.
    return {
        "id": example["id"],
        "question": example["question"],
        "paragraphs": [
            {key: p[key] for key in ("idx", "title", "paragraph_text")}
            for p in example["paragraphs"]
        ],
    }


def paragraph_text(paragraph):
    return f"[{paragraph['idx']}] {paragraph['title']}\n{paragraph['paragraph_text']}"


def render_context(paragraphs):
    return "\n\n".join(paragraph_text(p) for p in paragraphs)


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(?:a|an|the)\b", " ", text).split())


def answer_scores(prediction, answers):
    """MuSiQue/SQuAD normalization and best score over answer aliases."""
    pred = normalize(prediction).split()
    em, f1 = 0.0, 0.0
    for answer in answers:
        gold = normalize(answer).split()
        em = max(em, float(pred == gold))
        if not gold or not pred:
            score = float(pred == gold)
        else:
            overlap = sum((collections.Counter(pred) & collections.Counter(gold)).values())
            score = 2 * overlap / (len(pred) + len(gold))
        f1 = max(f1, score)
    return {"answer_em": em, "answer_f1": f1}


def extract_answer(text):
    # Never score an unfinished thinking trace as an answer.
    if "<think>" in text and "</think>" not in text:
        return ""
    text = text.rsplit("</think>", 1)[-1].strip()
    text = re.sub(r"^(?:final answer|answer)\s*:\s*", "", text, flags=re.I)
    return text.strip()


def lexical_terms(text):
    return re.findall(r"\w+", text.lower())


def bm25_order(question, paragraphs):
    documents = [lexical_terms(p["title"] + " " + p["paragraph_text"]) for p in paragraphs]
    frequencies = [collections.Counter(doc) for doc in documents]
    average_length = sum(map(len, documents)) / max(len(documents), 1)
    scores = [0.0] * len(documents)
    for term in set(lexical_terms(question)):
        df = sum(term in freq for freq in frequencies)
        idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
        for i, (doc, freq) in enumerate(zip(documents, frequencies)):
            count = freq[term]
            if count:
                denominator = count + 1.5 * (0.25 + 0.75 * len(doc) / average_length)
                scores[i] += idf * count * 2.5 / denominator
    return sorted(range(len(paragraphs)), key=lambda i: (-scores[i], i))


def retained_support_fraction(example, context):
    supporting = [p["paragraph_text"] for p in example["paragraphs"] if p["is_supporting"]]
    return sum(text in context for text in supporting) / len(supporting)


def environment():
    versions = {}
    for name in ("torch", "transformers", "accelerate", "bitsandbytes", "peft", "gdown",
                 "flash-linear-attention", "fla-core", "causal-conv1d", "triton", "tokenizers",
                 "huggingface-hub", "safetensors", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"packages": versions, "git_commit": commit, "git_dirty": dirty}
