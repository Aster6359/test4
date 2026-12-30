"""Add query-time graph metadata to the report's original SetCE candidate sets.

This is the controlled M2 ablation: same candidate sentences, same T5 target,
same T hypotheses as the report; only the parent structure and graph features
change from the report's matching DAG to the query-time evidence forest.
"""
from __future__ import annotations

import argparse

from transformers import AutoTokenizer

from common import HOLDOUT_CHANNELS, MODEL, OUT, dev_channels, holdout_channels, load, raw_by_id, save
from graph_core import retrieve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev400", "holdout500", "both"], default="both")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    raw = raw_by_id()
    sources = {"dev400": dev_channels(), "holdout500": holdout_channels()}
    if args.split != "both":
        sources = {args.split: sources[args.split]}
    for name, rs in sources.items():
        out = []
        for r in rs:
            g = raw[r["id"]]
            got = retrieve(
                r["q"], g["context"], tok,
                report_nodes=r["nodes"], max_nodes=len(r["nodes"]), mode="hybrid",
            )
            # The construction must reproduce the report's candidate list.
            assert [list(x) for x in got["nodes"]] == [list(x) for x in r["nodes"]], r["id"]
            out.append({
                "id": r["id"], "q": r["q"], "nodes": got["nodes"],
                "bm": r["bm"], "base": r["base"], "costs": r["costs"],
                "parents": got["parents"], "hop": got["hop"], "seed": got["seed"],
                "seeds": got["seeds"], "hypotheses": r["hypotheses"], "logp": r["logp"],
                "prior": r["prior"], "prob": r["prob"],
                "report": [1] * len(got["nodes"]),
                "report_rank": list(range(len(got["nodes"]))),
            })
        save(OUT / f"{name}_setce_graph_channels.json", out)
        print(name, len(out), flush=True)


if __name__ == "__main__":
    main()
