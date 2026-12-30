"""Sanity checks for the graph-RAG M0-M2 outputs."""
from __future__ import annotations

import csv
from collections import Counter

from common import OUT, load


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def check(prefix, channel_file):
    rows = read_csv(OUT / f"{prefix}_per_question.csv")
    channels = {r["id"]: r for r in load(OUT / channel_file)}
    assert len(rows) == 1000, len(rows)
    assert Counter(r["method"] for r in rows) == {"M1": 500, "M2": 500}
    by_key = {(r["method"], r["id"]): r for r in rows}
    assert len(by_key) == 1000
    for r in rows:
        assert int(r["nodes"]) <= 4
        assert float(r["tokens"]) <= 192
        assert r["answer"] is not None and r["answer"] != ""
        ch = channels[r["id"]]
        parents = ch["parents"]
        selected = set(eval(r["indices"]))
        for i in selected:
            p = parents[i]
            assert p < 0 or p in selected, (r["id"], r["method"], r["indices"], i, p)
    # Each method has the same 500 ids.
    ids = {m: {r["id"] for r in rows if r["method"] == m} for m in ("M1", "M2")}
    assert ids["M1"] == ids["M2"] and len(ids["M1"]) == 500
    print(prefix, "ok", len(rows), "rows; answer nonempty; tokens<=192; nodes<=4; ancestor-closed")


def main():
    check("m1_m2", "holdout500_hybrid16_channels.json")
    check("m1_m2_setce", "holdout500_setce_graph_channels.json")
    check("m1_m2_independent", "holdout500_hybrid16_independent_channels.json")
    m0 = read_csv(OUT / "m0_candidate_recall.csv")
    assert len(m0) == 14, len(m0)
    final = read_csv(OUT / "final_summary.csv")
    assert len(final) == 7
    analysis = load(OUT / "edge_analysis_summary.json")
    assert analysis["questions"] == 500
    assert analysis["forest_edge"]["n"] == 346
    cases = load(OUT / "case_studies.json")
    assert len(cases) == 2
    for case in cases:
        assert case["path_reader_h"] is not None
        assert case["path_edge_rows"]
    assert len(read_csv(OUT / "course_metrics.csv")) == 7
    for figure in ["fig_metrics.png", "fig_edge_deletion.png", "fig_hop_gain.png", "fig_proxy_reader_scatter.png"]:
        assert (OUT / "figures" / figure).exists(), figure
    print("m0", len(m0), "rows; final", [r["method"] for r in final])
    print("edge analysis ok; cases", [c["id"] for c in cases])


if __name__ == "__main__":
    main()
