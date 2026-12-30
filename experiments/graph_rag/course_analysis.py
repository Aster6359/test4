"""Summaries used in the course report's personal analysis."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from common import OUT, load, save


def main():
    paths = load(OUT / "edge_analysis_paths.json")
    hops = load(OUT / "edge_analysis_hop.json")
    edges = load(OUT / "edge_analysis_edges.json")
    qs = load(OUT / "edge_analysis_per_question.json")
    forest = [e for e in edges if e["scope"] == "forest"]

    def pearson(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    out = {
        "n_paths": len(paths), "n_hops": len(hops), "n_forest_edges": len(forest),
        "n_path_edges": len([e for e in edges if e["scope"] == "path"]),
        "pearson_proxy_reader_path": pearson(
            [p["proxy_fz_full"] for p in paths], [p["reader_gain_total"] for p in paths]
        ),
        "pearson_proxy_reader_hop": pearson(
            [h["proxy_gain"] for h in hops], [h["reader_gain"] for h in hops]
        ),
        "mean_reader_h_question_only": float(np.mean([q["reader_h_question_only"] for q in qs])),
        "mean_reader_h_forest": float(np.mean([q["reader_h_forest"] for q in qs])),
        "mean_reader_h_reduction": float(np.mean([q["reader_h_question_only"] - q["reader_h_forest"] for q in qs])),
        "gold_in_hypotheses_rate": float(np.mean([q["gold_in_hypotheses"] for q in qs])),
        "forest_edges_answer_changed": int(sum(e["answer_changed"] for e in forest)),
        "forest_edges_em_drop": int(sum(e["em_after"] < e["em_before"] for e in forest)),
        "forest_edges_key_and_answer_changed": int(sum(e["delta_h"] > 0.01 and e["answer_changed"] for e in forest)),
        "forest_edges_key_but_answer_same": int(sum(e["delta_h"] > 0.01 and not e["answer_changed"] for e in forest)),
        "forest_edges_answer_changed_not_key": int(sum(e["delta_h"] <= 0.01 and e["answer_changed"] for e in forest)),
        "forest_edges_neither": int(sum(e["delta_h"] <= 0.01 and not e["answer_changed"] for e in forest)),
        "path_edges_answer_changed": int(sum(e["answer_changed"] for e in edges if e["scope"] == "path")),
        "path_edges_em_drop": int(sum(e["em_after"] < e["em_before"] for e in edges if e["scope"] == "path")),
        "by_answer_correct": {},
        "by_hop_support": {},
        "by_hop_index": {},
        "forest_edge_support": {},
    }
    for em in (0, 1):
        group = [p for p in paths if p["answer_em"] == em]
        out["by_answer_correct"][str(em)] = {
            "n": len(group),
            "mean_reader_h": float(np.mean([p["reader_h_full"] for p in group])),
            "mean_reader_gain": float(np.mean([p["reader_gain_total"] for p in group])),
            "mean_proxy_fz": float(np.mean([p["proxy_fz_full"] for p in group])),
            "mean_support_hits": float(np.mean([p["support_hits"] for p in group])),
        }
    for sup in (0, 1):
        group = [h for h in hops if h["support"] == sup]
        out["by_hop_support"][str(sup)] = {
            "n": len(group),
            "mean_reader_gain": float(np.mean([h["reader_gain"] for h in group])),
            "mean_proxy_gain": float(np.mean([h["proxy_gain"] for h in group])),
        }
    for h in range(1, max(x["hop"] for x in hops) + 1):
        group = [x for x in hops if x["hop"] == h]
        out["by_hop_index"][str(h)] = {
            "n": len(group),
            "mean_reader_gain": float(np.mean([x["reader_gain"] for x in group])),
            "mean_proxy_gain": float(np.mean([x["proxy_gain"] for x in group])),
        }
    for sup in (0, 1):
        group = [e for e in forest if e["child_support"] == sup]
        out["forest_edge_support"][str(sup)] = {
            "n": len(group),
            "mean_delta_h": float(np.mean([e["delta_h"] for e in group])),
            "key": int(sum(e["delta_h"] > 0.01 for e in group)),
            "redundant": int(sum(abs(e["delta_h"]) <= 0.01 for e in group)),
            "deletion_lowers_h": int(sum(e["delta_h"] < -0.01 for e in group)),
        }
    save(OUT / "course_analysis.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
