"""Export two path cases for the course report."""
from __future__ import annotations

import csv
from pathlib import Path

from common import OUT, load, raw_by_id, save

CASE_SPECS = [
    ("5a8bd9c95542997f31a41de2", 2, "supporting_path"),
    ("5ac4a94a5542996feb3fe92b", 2, "correct_answer_but_path_not_supporting"),
]


def main():
    base = Path(OUT)
    channels = {r["id"]: r for r in load(base / "holdout500_hybrid16_channels.json")}
    raw = raw_by_id()
    per_q = {r["id"]: r for r in load(base / "edge_analysis_per_question.json")}
    paths = load(base / "edge_analysis_paths.json")
    hops = load(base / "edge_analysis_hop.json")
    edges = load(base / "edge_analysis_edges.json")
    rows = {
        r["id"]: r
        for r in csv.DictReader(open(base / "m1_m2_per_question.csv", encoding="utf-8-sig"))
        if r["method"] == "M2"
    }
    out = []
    for qid, path_id, note in CASE_SPECS:
        p = next(x for x in paths if x["id"] == qid and x["path_id"] == path_id)
        r = channels[qid]
        g = raw[qid]
        qrow = per_q[qid]
        out.append({
            "id": qid,
            "note": note,
            "question": g["question"],
            "gold_answer": g["answer"],
            "answer_type": g["type"],
            "supporting_facts": g["supporting_facts"],
            "selected_forest": qrow["selected"],
            "selected_forest_reader_h": qrow["reader_h_forest"],
            "question_only_reader_h": qrow["reader_h_question_only"],
            "reader_answer": rows[qid]["answer"],
            "answer_em": int(rows[qid]["em"]),
            "path_id": path_id,
            "path": p["path"],
            "path_nodes": [
                {"index": i, "title": r["nodes"][i][0], "sent_idx": r["nodes"][i][1],
                 "text": r["nodes"][i][2]}
                for i in p["path"]
            ],
            "path_support_hits": p["support_hits"],
            "path_reader_h": p["reader_h_full"],
            "path_reader_gain": p["reader_gain_total"],
            "path_proxy_fz": p["proxy_fz_full"],
            "hop_rows": [h for h in hops if h["id"] == qid and h["path_id"] == path_id],
            "path_edge_rows": [
                e for e in edges
                if e["id"] == qid and e["scope"] == "path" and e["path_id"] == path_id
            ],
            "all_paths": qrow["paths"],
        })
    save(base / "case_studies.json", out)
    with (base / "case_studies.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "note", "question", "gold_answer", "path", "path_reader_h",
                                           "path_reader_gain", "path_support_hits", "answer_em"])
        w.writeheader()
        for x in out:
            w.writerow({k: x[k] for k in w.fieldnames})
    print("cases", [x["id"] for x in out])


if __name__ == "__main__":
    main()
