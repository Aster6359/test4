"""Train the graph-RAG joint mutual-information model on the 400 dev questions."""
from __future__ import annotations

import argparse

import numpy as np

from common import OUT, load, raw_by_id, save
from graph_features import features, fit_count_and_weights, fold_assignment, target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", default="dev400_hybrid16_channels.json")
    parser.add_argument("--out", default="m2_models.json")
    args = parser.parse_args()
    recs = load(OUT / args.channels)
    raw = raw_by_id()
    fs = [features(r) for r in recs]
    ys = [target(r, f, raw[r["id"]]) for r, f in zip(recs, fs)]
    folds = fold_assignment([r["id"] for r in recs])
    models = []
    for k in range(5):
        train = [i for i, r in enumerate(recs) if folds[r["id"]] != k]
        counts, w = fit_count_and_weights(fs, ys, train)
        models.append({"counts": counts.tolist(), "w": w.tolist()})
        print("fold", k, "train", len(train), "w", w.shape, flush=True)
    save(OUT / args.out, models)
    save(OUT / "m2_feature_meta.json", {
        "feature_dim": len(models[0]["w"]),
        "max_m": 7,
        "max_t": 9,
        "train_questions": len(recs),
    })


if __name__ == "__main__":
    main()
