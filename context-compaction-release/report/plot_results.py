"""Build both report figures from the saved MuSiQue results."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ARMS = {
    "gpt": ("GPT judge", "#b54b17"),
    "qwen": ("Qwen judge", "#176ca8"),
    "nll": ("Answer NLL", "#00805e"),
}
RETRIEVAL = "#555555"
PROMPTED = "#8054a2"
METRICS = (("ppl", "Final-answer PPL ↓"), ("f1", "Answer F1 ↑"))


def read_json(path):
    return json.loads(path.read_text())


def point(summary):
    return {
        "reduction_pct": 100 * summary["aggregate_evidence_reduction"],
        "ppl": summary["final_answer_ppl"],
        "f1": summary["f1"],
    }


def setup_figure():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.24, top=.96, wspace=.29)
    for ax, (_, label) in zip(axes, METRICS):
        ax.set_xlabel("Evidence reduction (%)")
        ax.set_ylabel(label)
        ax.set_xlim(-4, 87)
        ax.axvline(50, color="#aaaaaa", linestyle="--", linewidth=1, zorder=0)
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes


def draw(ax, points, metric, color, marker, connected=False):
    ax.plot(
        [p["reduction_pct"] for p in points],
        [p[metric] for p in points],
        color=color,
        marker=marker,
        markersize=5,
        linestyle="-" if connected else "none",
        linewidth=1.3,
    )


def finish(fig, output, matched=False):
    handles = [
        Line2D([], [], color=RETRIEVAL, marker="o", label="Full / retrieval"),
        Line2D([], [], color=PROMPTED, marker="^", linestyle="none", label="Prompted"),
    ]
    handles.extend(
        Line2D([], [], color=color, marker="D", linestyle="none", label=label)
        for label, color in ARMS.values()
    )
    if matched:
        handles.append(Line2D([], [], color=RETRIEVAL, marker="x", linestyle="none",
                              label="Matched retrieval"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, fontsize=9, columnspacing=1.3)
    fig.savefig(output)
    plt.close(fig)


def development(root, out):
    with (root / "nll-1250-20261205/frontier/frontier-data.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("reduction_pct", "ppl", "f1"):
            row[key] = float(row[key])
        row["training_sources"] = int(row["training_sources"])
    later = read_json(root / "nll-1750-20261206/results.json")
    for row in later["evaluations"]:
        rows.append({"method": "nll", "training_sources": row["sources"],
                     **point(row["dev49"]["memory_rag512"]["all"])})
    by_method = {p["method"]: p for p in rows}
    controls = [by_method[k] for k in ("full_context", "rag2048", "rag1536",
                                     "rag1024", "rag512")]
    fig, axes = setup_figure()
    for ax, (metric, _) in zip(axes, METRICS):
        draw(ax, controls, metric, RETRIEVAL, "o", connected=True)
        draw(ax, [by_method["untrained"]], metric, PROMPTED, "^")
        for arm, (_, color) in ARMS.items():
            path = sorted((p for p in rows if p["method"] == arm),
                          key=lambda p: p["training_sources"])
            draw(ax, path, metric, color, "D", connected=True)
            last = path[-1]
            ax.annotate(str(last["training_sources"]),
                        (last["reduction_pct"], last[metric]),
                        xytext=(6, -12 if arm == "nll" else 5),
                        textcoords="offset points", color=color, fontsize=8)
    finish(fig, out / "dev49-frontier.pdf")


def final_panel(root, out):
    base = read_json(root / "musique-final-matched-20261208/results.json")
    judges = read_json(root / "musique-final-judges-20261209/results.json")
    if base["data_sha256"] != judges["data_sha256"]:
        raise ValueError("Final runs use different questions")
    s = base["summaries"]
    controls = [point(s[k]["all"]) for k in ("full_context", "rag1024", "rag512")]
    pairs = {
        "prompted": (s["prompted_memory_rag512"], s["rag_matched_prompted"]),
        "nll": (s["nll1250_memory_rag512"], s["rag_matched_nll1250"]),
    }
    for arm, label in (("gpt", "gpt1000"), ("qwen", "qwen1500")):
        saved = judges["judges"][label]["summaries"]
        pairs[arm] = (saved["memory_rag512"], saved["matched_rag"])
    fig, axes = setup_figure()
    for ax, (metric, _) in zip(axes, METRICS):
        draw(ax, controls, metric, RETRIEVAL, "o", connected=True)
        for name, (x, y) in zip(("Full", "R1024", "R512"),
                                ((p["reduction_pct"], p[metric]) for p in controls)):
            ax.annotate(name, (x, y), xytext=(4, 5), textcoords="offset points",
                        fontsize=8, color=RETRIEVAL)
        for arm, (memory, retrieval) in pairs.items():
            m, r = point(memory["all"]), point(retrieval["all"])
            color = PROMPTED if arm == "prompted" else ARMS[arm][1]
            ax.plot([m["reduction_pct"], r["reduction_pct"]], [m[metric], r[metric]],
                    color=color, alpha=.55, linewidth=1)
            draw(ax, [r], metric, color, "x")
            draw(ax, [m], metric, color, "^" if arm == "prompted" else "D")
    finish(fig, out / "final146-frontier.pdf", matched=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("figure_dir", type=Path)
    args = parser.parse_args()
    development(args.results_root, args.figure_dir)
    final_panel(args.results_root, args.figure_dir)
