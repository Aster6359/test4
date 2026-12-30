"""M0: candidate-pool recall for report candidates, graph retrieval, and hybrid."""
from __future__ import annotations

import json
import sys

from transformers import AutoTokenizer

from common import HOLDOUT_CHANNELS, MODEL, OUT, dev_channels, holdout_channels, load, raw_by_id, save
from graph_core import retrieve

MODES = ("report", "graph", "hybrid")
SIZES = (12, 16, 20)


def recall_for(rs, raw, tok, mode, size):
    total = hits = perfect = 0
    for r in rs:
        g = raw[r["id"]]
        gold = set(map(tuple, g["supporting_facts"]))
        if mode == "report":
            cand = {(n[0], n[1]) for n in r["nodes"]}
        else:
            out = retrieve(
                r["q"], g["context"], tok,
                report_nodes=r["nodes"] if mode == "hybrid" else None,
                max_nodes=size, mode=mode,
            )
            cand = {(n[0], n[1]) for n in out["nodes"]}
        hit = gold & cand
        hits += len(hit)
        total += len(gold)
        perfect += int(gold <= cand)
    return {
        "mode": mode,
        "max_nodes": size,
        "questions": len(rs),
        "gold_facts": total,
        "recall": hits / total if total else 0.0,
        "perfect": perfect / len(rs) if rs else 0.0,
        "perfect_count": perfect,
    }


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    raw = raw_by_id()
    sets = {
        "dev400": dev_channels(),
        "holdout500": holdout_channels(),
    }
    rows = []
    for split, rs in sets.items():
        for mode in MODES:
            sizes = (0,) if mode == "report" else SIZES
            for size in sizes:
                row = recall_for(rs, raw, tok, mode, size)
                row["split"] = split
                rows.append(row)
                print(split, row, flush=True)
    save(OUT / "m0_candidate_recall.json", rows)
    with (OUT / "m0_candidate_recall.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        import csv
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
