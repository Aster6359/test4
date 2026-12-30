"""Compare the report baselines with the graph-RAG M1/M2 variants."""
from __future__ import annotations

import csv

import numpy as np

from common import OUT, ROOT, load, save

REPORT = ROOT / "experiments/reasoning_mi/holdout500/per_question.csv"


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def report_rows():
    rows = read_csv(REPORT)
    return {
        (r["method"], r["id"]): r
        for r in rows
        if r["k"] == "4" and r["budget"] == "192"
    }


def graph_rows(prefix):
    rows = read_csv(OUT / f"{prefix}_per_question.csv")
    return {(r["method"], r["id"]): r for r in rows}


def means(rows, method):
    vals = [r for r in rows.values() if r["method"] == method]
    if not vals:
        vals = [r for r in rows.values()]
    out = {}
    for k in ["recall", "perfect", "precision", "chain", "em", "f1", "tokens", "nodes"]:
        use = [v for v in vals if k != "chain" or int(float(v.get("available", 0)))]
        out[k] = float(np.mean([float(v[k]) for v in use]))
    return out


def paired(a_rows, a_method, b_rows, b_method, metrics=("recall", "perfect", "chain", "f1")):
    ids = sorted(set(q for m, q in a_rows if m == a_method) & set(q for m, q in b_rows if m == b_method))
    out = []
    rng = np.random.default_rng(42)
    for key in metrics:
        use_ids = [
            q for q in ids
            if key != "chain"
            or (int(float(a_rows[(a_method, q)].get("available", 0)))
                and int(float(b_rows[(b_method, q)].get("available", 0))))
        ]
        d = np.array([
            float(b_rows[(b_method, q)][key]) - float(a_rows[(a_method, q)][key])
            for q in use_ids
        ])
        ix = rng.integers(len(d), size=(5000, len(d)))
        means_ = d[ix].mean(1)
        out.append({
            "metric": key, "n": len(d), "difference": float(d.mean()),
            "low": float(np.quantile(means_, 0.025)),
            "high": float(np.quantile(means_, 0.975)),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
        })
    return out


def main():
    rep = report_rows()
    hyb = graph_rows("m1_m2")
    setce = graph_rows("m1_m2_setce")
    ind = graph_rows("m1_m2_independent")

    table = []
    for name, rows, method in [
        ("Report_BM25", rep, "BM25"),
        ("Report_Joint", rep, "Joint"),
        ("Graph_SetCE_M1", setce, "M1"),
        ("Graph_SetCE_M2", setce, "M2"),
        ("Graph_Hybrid_M1", hyb, "M1"),
        ("Graph_Hybrid_M2", hyb, "M2"),
        ("Graph_Hybrid_Independent", ind, "M2"),
    ]:
        means_ = means(rows, method)
        means_["method"] = name
        table.append(means_)
    save(OUT / "final_summary.json", table)
    with (OUT / "final_summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    paired_rows = []
    for label, a, am, b, bm in [
        ("Graph_SetCE_M2 - Report_Joint", rep, "Joint", setce, "M2"),
        ("Graph_Hybrid_M2 - Report_Joint", rep, "Joint", hyb, "M2"),
        ("Graph_SetCE_M2 - Graph_SetCE_M1", setce, "M1", setce, "M2"),
        ("Graph_Hybrid_M2 - Graph_Hybrid_M1", hyb, "M1", hyb, "M2"),
        ("Graph_Hybrid_M2 - Graph_Hybrid_Independent", ind, "M2", hyb, "M2"),
        ("Graph_Hybrid_Independent - Report_Joint", rep, "Joint", ind, "M2"),
    ]:
        for row in paired(a, am, b, bm):
            row["contrast"] = label
            paired_rows.append(row)
    save(OUT / "final_paired.json", paired_rows)
    with (OUT / "final_paired.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(paired_rows[0]))
        w.writeheader()
        w.writerows(paired_rows)
    print(table)
    print(paired_rows)


if __name__ == "__main__":
    main()
