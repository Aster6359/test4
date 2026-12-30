"""M1/M2: graph retrieval + dependency forest + BM25 or joint mutual information."""
from __future__ import annotations

import argparse
import csv
import itertools
import time
from collections import Counter
from statistics import mean

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import MODEL, OUT, holdout_channels, load, prompt, raw_by_id, save, words
from graph_features import features, fold_assignment, model_outputs, subset_score, target
from graph_features import norm as eval_norm


def ans_metrics(p, g):
    p, g = eval_norm(p), eval_norm(g)
    em = int(p == g)
    a, b = p.split(), g.split()
    if not em and {p, g} & {"yes", "no", "noanswer"}:
        return em, 0.0
    hits = sum((Counter(a) & Counter(b)).values())
    return em, 2 * hits / (len(a) + len(b)) if hits else 0.0


def overlap(nodes):
    tokens = [set(words(n[2])) for n in nodes]
    vals = []
    dups = set()
    for j, b in enumerate(tokens):
        for a in tokens[:j]:
            v = len(a & b) / max(1, len(a | b))
            vals.append(v)
            if v >= 0.8:
                dups.add(j)
    return (mean(vals) if vals else 0.0), len(dups) / max(1, len(nodes))


def closed_subsets(parents, k):
    n = len(parents)
    out = [()]
    for size in range(1, k + 1):
        for c in itertools.combinations(range(n), size):
            if all(parents[i] < 0 or parents[i] in c for i in c):
                out.append(c)
    return out


def select_one(r, f, y, model, tok, k, budget):
    parents = f["parents"]
    subsets = closed_subsets(parents, k)
    prompts = [prompt(r["q"], [r["nodes"][i] for i in s]) for s in subsets]
    lengths = [len(x) for x in tok(prompts, truncation=False, verbose=False).input_ids]
    feasible = [(s, n) for s, n in zip(subsets, lengths) if n <= budget]

    bm25_values = {s: sum(r["bm"][i] for i in s) for s, _ in feasible}
    best_bm25 = max(feasible, key=lambda x: (round(bm25_values[x[0]], 12), -x[1], -len(x[0]), tuple(-i for i in x[0])))

    counts = np.asarray(model["counts"])
    w = np.asarray(model["w"])
    p1, prior = model_outputs(f, counts, w)
    bits = {}
    for s, _ in feasible:
        bits[s] = subset_score(f, p1, prior, s)
    best_joint = max(feasible, key=lambda x: (round(bits[x[0]], 12), -x[1], -len(x[0]), tuple(-i for i in x[0])))
    return {
        "feasible": len(feasible) - 1,
        "M1": (list(best_bm25[0]), best_bm25[1], bm25_values[best_bm25[0]]),
        "M2": (list(best_joint[0]), best_joint[1], bits[best_joint[0]]),
    }


def generate_answers(tok, model, texts, batch=20):
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            inp = tok(chunk, padding=True, truncation=False, return_tensors="pt").to("cuda")
            assert inp.input_ids.size(1) <= 512
            y = model.generate(**inp, max_new_tokens=32, num_beams=1, do_sample=False)
            out.extend(tok.batch_decode(y, skip_special_tokens=True))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--budget", type=int, default=192)
    parser.add_argument("--channels", default="holdout500_hybrid16_channels.json")
    parser.add_argument("--models", default="m2_models.json")
    parser.add_argument("--prefix", default="m1_m2")
    args = parser.parse_args()

    recs = load(OUT / args.channels)
    if args.limit:
        recs = recs[:args.limit]
    raw = raw_by_id()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    reader = AutoModelForSeq2SeqLM.from_pretrained(MODEL, local_files_only=True).to("cuda").eval()
    models = load(OUT / args.models)
    folds = fold_assignment([r["id"] for r in recs])

    rows = []
    t0 = time.time()
    for ri, r in enumerate(recs):
        g = raw[r["id"]]
        f = features(r)
        m, t, y, n, bridge, kind = target(r, f, g)
        sel = select_one(r, f, y, models[folds[r["id"]]], tok, args.k, args.budget)
        for method in ("M1", "M2"):
            indices, tokens, bits = sel[method]
            nodes = [r["nodes"][i] for i in indices]
            hit = sum(int(y[i]) for i in indices)
            link = bool(m and any(y[i] and f["refs"][bridge][i] for i in indices))
            chain = link and any(y[i] and r["nodes"][i][0] == bridge for i in indices)
            jac, dup = overlap(nodes)
            rows.append({
                "id": r["id"], "fold": folds[r["id"]], "k": args.k, "budget": args.budget,
                "method": method, "feasible": sel["feasible"], "indices": indices,
                "tokens": tokens, "nodes": len(indices), "bits": bits,
                "kind": kind, "available": int(bool(m)),
                "recall": hit / n if n else 0.0, "perfect": int(hit == n),
                "precision": hit / max(1, len(indices)),
                "jaccard": jac, "near_duplicate": dup, "chain": int(chain),
                "evidence_tokens": tokens - r["base"],
                "answer": None, "em": None, "f1": None,
            })
        if ri % 50 == 49:
            print("selected", ri + 1, time.time() - t0, flush=True)

    # One T5 generation per distinct selected prompt.
    by_prompt = {}
    for row in rows:
        r = next(x for x in recs if x["id"] == row["id"])
        text = prompt(r["q"], [r["nodes"][i] for i in row["indices"]])
        by_prompt.setdefault(text, []).append(row)
    texts = list(by_prompt)
    print("reader inputs", len(texts), flush=True)
    answers = generate_answers(tok, reader, texts)
    for text, ans in zip(texts, answers):
        for row in by_prompt[text]:
            row["answer"] = ans
    for row in rows:
        r = next(x for x in recs if x["id"] == row["id"])
        g = raw[r["id"]]
        row["em"], row["f1"] = ans_metrics(row["answer"], g["answer"])

    with (OUT / f"{args.prefix}_per_question.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save(OUT / f"{args.prefix}_per_question.json", rows)

    summary = []
    for method in ("M1", "M2"):
        sub = [x for x in rows if x["method"] == method]
        item = {"method": method, "questions": len(sub)}
        for key in ("recall", "perfect", "precision", "chain", "em", "f1", "tokens", "nodes", "jaccard", "near_duplicate", "feasible"):
            vals = [x[key] for x in sub if key != "chain" or x["available"]]
            item[key] = float(np.mean(vals))
        summary.append(item)
    save(OUT / f"{args.prefix}_summary.json", summary)
    with (OUT / f"{args.prefix}_summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # Paired bootstrap M2 - M1 (5000 resamples, seed 42).
    paired = []
    a = {x["id"]: x for x in rows if x["method"] == "M1"}
    b = {x["id"]: x for x in rows if x["method"] == "M2"}
    for key in ("recall", "perfect", "precision", "chain", "em", "f1"):
        use_ids = list(a)
        if key == "chain":
            use_ids = [q for q in use_ids if a[q]["available"] and b[q]["available"]]
        d = np.array([b[q][key] - a[q][key] for q in use_ids])
        rng = np.random.default_rng(42)
        idx = rng.integers(len(d), size=(5000, len(d)))
        means = d[idx].mean(1)
        paired.append({"metric": key, "n": len(d), "difference": float(d.mean()),
                       "low": float(np.quantile(means, 0.025)), "high": float(np.quantile(means, 0.975)),
                       "wins": int((d > 0).sum()), "losses": int((d < 0).sum())})
    save(OUT / f"{args.prefix}_paired.json", paired)
    print(summary, paired, flush=True)


if __name__ == "__main__":
    main()
