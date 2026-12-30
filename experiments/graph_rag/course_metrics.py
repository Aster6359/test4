"""Compute the course-required metric table for the graph-RAG methods."""
from __future__ import annotations

import ast
import csv
from collections import defaultdict

import numpy as np

from common import OUT, ROOT, load, save


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def max_path_length(selected, parents):
    selected = set(selected)
    if not selected:
        return 0
    memo = {}

    def depth(i):
        if i in memo:
            return memo[i]
        p = parents[i]
        memo[i] = 1 + (depth(p) if p in selected else 0)
        return memo[i]

    return max(depth(i) for i in selected)


def main():
    report = read_csv(ROOT / "experiments/reasoning_mi/holdout500/per_question.csv")
    report = [r for r in report if r["k"] == "4" and r["budget"] == "192"]
    specs = [
        ("Report_BM25", report, "BM25", None),
        ("Report_Joint", report, "Joint", None),
        ("Graph_SetCE_BM25", read_csv(OUT / "m1_m2_setce_per_question.csv"), "M1", OUT / "holdout500_setce_graph_channels.json"),
        ("Graph_SetCE_Forest", read_csv(OUT / "m1_m2_setce_per_question.csv"), "M2", OUT / "holdout500_setce_graph_channels.json"),
        ("Graph_Hybrid_BM25", read_csv(OUT / "m1_m2_per_question.csv"), "M1", OUT / "holdout500_hybrid16_channels.json"),
        ("Graph_Hybrid_Independent", read_csv(OUT / "m1_m2_independent_per_question.csv"), "M2", OUT / "holdout500_hybrid16_independent_channels.json"),
        ("Graph_Hybrid_Forest", read_csv(OUT / "m1_m2_per_question.csv"), "M2", OUT / "holdout500_hybrid16_channels.json"),
    ]
    out = []
    for name, rows, method, channel_path in specs:
        rows = [r for r in rows if r["method"] == method]
        ch = {r["id"]: r for r in load(channel_path)} if channel_path else None
        f1s = []
        lengths = []
        for r in rows:
            p, rec = float(r["precision"]), float(r["recall"])
            f1s.append(2 * p * rec / (p + rec) if p + rec else 0.0)
            if ch is not None and "Independent" not in name:
                lengths.append(max_path_length(ast.literal_eval(r["indices"]), ch[r["id"]]["parents"]))
        out.append({
            "method": name,
            "n": len(rows),
            "support_recall": float(np.mean([float(r["recall"]) for r in rows])),
            "support_precision": float(np.mean([float(r["precision"]) for r in rows])),
            "support_f1": float(np.mean(f1s)),
            "answer_em": float(np.mean([float(r["em"]) for r in rows])),
            "answer_f1": float(np.mean([float(r["f1"]) for r in rows])),
            "path_len": float(np.mean(lengths)) if lengths else None,
            "tokens": float(np.mean([float(r["tokens"]) for r in rows])),
            "redundancy_rate": float(np.mean([float(r["near_duplicate"]) for r in rows])),
            "nodes": float(np.mean([float(r["nodes"]) for r in rows])),
        })
    save(OUT / "course_metrics.json", out)
    with (OUT / "course_metrics.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(out)


if __name__ == "__main__":
    main()
