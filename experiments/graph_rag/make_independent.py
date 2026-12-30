"""Create an independent-node baseline from the hybrid candidate sets.

The candidate sentences, T5 features, T hypotheses and graph retrieval features
are kept.  Only the dependency forest is removed: every candidate node becomes a
root.  This matches the report's "support-state model (conditionally
independent)" baseline while keeping the graph-RAG candidate pool.
"""
from __future__ import annotations

from common import OUT, load, save


def main():
    for name in ["dev400_hybrid16_channels.json", "holdout500_hybrid16_channels.json"]:
        recs = load(OUT / name)
        out = []
        for r in recs:
            x = dict(r)
            x["parents"] = [-1] * len(r["nodes"])
            out.append(x)
        target = name.replace("_hybrid16_channels.json", "_hybrid16_independent_channels.json")
        save(OUT / target, out)
        print(target, len(out))


if __name__ == "__main__":
    main()
