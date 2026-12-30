"""Reader-based conditional entropy and per-edge deletion analysis.

For every selected Graph Hybrid M2 path we compute
    H(A | Q, P) = -sum_a p(a | Q, P) log2 p(a | Q, P)
over the report's fixed candidate answer hypotheses, using the same frozen T5
reader.  Deleting an edge of a path removes the child evidence sentence from
the reader context; the entropy increase measures how much that evidence
reduces answer uncertainty.  The model-based F_z prefix gain is computed on the
same path prefixes as a separate proxy signal.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
from collections import Counter, defaultdict

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from build_channels import score_texts
from common import MODEL, OUT, holdout_channels, load, prompt, raw_by_id, save
from graph_features import features, fold_assignment, model_outputs, norm, subset_score, target


def softmax(v):
    v = np.asarray(v, dtype=float)
    a = np.exp(v - np.max(v))
    return a / a.sum()


def entropy_of_logps(logps):
    p = softmax(logps)
    return float(-np.sum(p * np.log2(np.clip(p, 1e-30, 1.0))))


def ans_metrics(pred, gold):
    pred, gold = norm(pred), norm(gold)
    em = int(pred == gold)
    a, b = pred.split(), gold.split()
    if not em and {pred, gold} & {"yes", "no", "noanswer"}:
        return em, 0.0
    hits = sum((Counter(a) & Counter(b)).values())
    return em, 2 * hits / (len(a) + len(b)) if hits else 0.0


def generate_answers(tok, model, texts, batch=20):
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(texts), batch):
            chunk = texts[start:start + batch]
            inp = tok(chunk, padding=True, truncation=False, return_tensors="pt").to("cuda")
            assert inp.input_ids.size(1) <= 192
            y = model.generate(**inp, max_new_tokens=32, num_beams=1, do_sample=False)
            out.extend(tok.batch_decode(y, skip_special_tokens=True))
    return out


def path_list(selected, parents):
    selected = set(selected)
    children = defaultdict(list)
    roots = []
    for i in selected:
        p = parents[i]
        if p in selected:
            children[p].append(i)
        else:
            roots.append(i)
    paths = []

    def dfs(node, cur):
        cur.append(node)
        if not children[node]:
            paths.append(tuple(cur))
        else:
            for c in sorted(children[node]):
                dfs(c, cur[:])
        cur.pop()

    for r in sorted(roots):
        dfs(r, [])
    return paths


def question_entropies(question, nodes, hypotheses, label_list, tok, model, subsets):
    subsets = list(dict.fromkeys(tuple(sorted(s)) for s in subsets))
    texts = [prompt(question, [nodes[i] for i in subset]) for subset in subsets]
    labels = [label_list for _ in subsets]
    vals = score_texts(tok, model, texts, labels)
    out = {}
    for subset, v in zip(subsets, vals):
        out[subset] = entropy_of_logps(v)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    channels = {r["id"]: r for r in load(OUT / "holdout500_hybrid16_channels.json")}
    if args.limit:
        channels = dict(list(channels.items())[:args.limit])
    raw = raw_by_id()
    rows = [r for r in csv.DictReader(open(OUT / "m1_m2_per_question.csv", encoding="utf-8-sig")) if r["method"] == "M2"]
    by_id = {r["id"]: r for r in rows}
    models = load(OUT / "m2_models.json")
    folds = fold_assignment(list(by_id))
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    reader = AutoModelForSeq2SeqLM.from_pretrained(MODEL, local_files_only=True).to("cuda").eval()

    per_question = []
    hop_rows = []
    edge_rows = []
    path_rows = []
    for qi, qid in enumerate(channels):
        r = channels[qid]
        row = by_id[qid]
        g = raw[qid]
        sel = ast.literal_eval(row["indices"])
        parents = r["parents"]
        nodes = r["nodes"]
        f = features(r)
        m, t, y, nfacts, bridge, kind = target(r, f, g)
        counts = np.asarray(models[folds[qid]]["counts"])
        w = np.asarray(models[folds[qid]]["w"])
        p1, prior = model_outputs(f, counts, w)
        paths = path_list(sel, parents)
        hyps = r["hypotheses"]
        label_list = tok(text_target=hyps, truncation=True, max_length=33).input_ids

        # Reader inputs needed for forest full, forest edge deletions, path
        # prefixes and path edge deletions.
        subsets = [tuple(sel), ()]
        for i in sel:
            if parents[i] >= 0:
                subsets.append(tuple(j for j in sel if j != i))
        for path in paths:
            for tpos in range(1, len(path) + 1):
                subsets.append(path[:tpos])
            for tpos in range(2, len(path) + 1):
                subsets.append(tuple(j for j in path if j != path[tpos - 1]))
        H = question_entropies(r["q"], nodes, hyps, label_list, tok, reader, subsets)
        H_forest = H[tuple(sorted(sel))]
        gold_in_hyps = int(norm(g["answer"]) in {norm(h) for h in hyps})

        # Answer-level counterfactual inputs: full forest, forest-minus-child,
        # full path, and path-minus-child.  These are deliberately separate
        # from the entropy-only prefix inputs.
        answer_subsets = {tuple(sorted(sel))}
        for i in sel:
            if parents[i] >= 0:
                answer_subsets.add(tuple(sorted(j for j in sel if j != i)))
        for path in paths:
            answer_subsets.add(tuple(sorted(path)))
            for tpos in range(2, len(path) + 1):
                answer_subsets.add(tuple(sorted(j for j in path if j != path[tpos - 1])))
        answer_subsets = sorted(answer_subsets)
        answer_texts = [prompt(r["q"], [nodes[i] for i in subset]) for subset in answer_subsets]
        answer_values = generate_answers(tok, reader, answer_texts)
        A = dict(zip(answer_subsets, answer_values))
        gold_answer = g["answer"]
        full_answer = A[tuple(sorted(sel))]
        full_em, full_f1 = ans_metrics(full_answer, gold_answer)

        # Per-question metrics.
        recall = float(row["recall"])
        precision = float(row["precision"])
        support_f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
        per_question.append({
            "id": qid, "fold": folds[qid], "selected": sel, "n_selected": len(sel),
            "paths": [list(p) for p in paths], "n_paths": len(paths),
            "max_path_len": max((len(p) for p in paths), default=0),
            "mean_path_len": float(np.mean([len(p) for p in paths])) if paths else 0.0,
            "support_f1": support_f1, "near_duplicate": float(row["near_duplicate"]),
            "tokens": int(row["tokens"]), "answer_em": int(row["em"]), "answer_f1": float(row["f1"]),
            "reader_h_forest": H_forest, "reader_h_question_only": H[()],
            "gold_in_hypotheses": gold_in_hyps, "kind": kind,
            "m": m, "bridge": bridge, "available": int(bool(m)),
        })

        # Proxy prefix F_z.
        fz_cache = {(): 0.0}
        for path in paths:
            for tpos in range(1, len(path) + 1):
                prefix = tuple(sorted(path[:tpos]))
                fz_cache.setdefault(prefix, subset_score(f, p1, prior, prefix))

        # Path and hop rows.
        for pid, path in enumerate(paths):
            L = len(path)
            h_prefix = [H[()]]
            for tpos in range(1, L + 1):
                h_prefix.append(H[tuple(sorted(path[:tpos]))])
            fz_prefix = [fz_cache[()]]
            for tpos in range(1, L + 1):
                fz_prefix.append(fz_cache[tuple(sorted(path[:tpos]))])
            reader_gains = [h_prefix[i - 1] - h_prefix[i] for i in range(1, L + 1)]
            proxy_gains = [fz_prefix[i] - fz_prefix[i - 1] for i in range(1, L + 1)]
            path_answer = A[tuple(sorted(path))]
            path_em, path_f1 = ans_metrics(path_answer, gold_answer)
            for tpos, node in enumerate(path, start=1):
                hop_rows.append({
                    "id": qid, "path_id": pid, "hop": tpos, "node": node,
                    "title": nodes[node][0], "sent_idx": nodes[node][1],
                    "support": int(y[node]), "hop_count": L,
                    "reader_h_before": h_prefix[tpos - 1],
                    "reader_h_after": h_prefix[tpos],
                    "reader_gain": reader_gains[tpos - 1],
                    "proxy_fz_before": fz_prefix[tpos - 1],
                    "proxy_fz_after": fz_prefix[tpos],
                    "proxy_gain": proxy_gains[tpos - 1],
                    "answer_em": int(row["em"]),
                })
            # Path-level edge deletion: remove the child evidence sentence.
            for tpos in range(2, L + 1):
                child = path[tpos - 1]
                subset = tuple(sorted(j for j in path if j != child))
                h_after = H[subset]
                after_answer = A[subset]
                after_em, after_f1 = ans_metrics(after_answer, gold_answer)
                edge_rows.append({
                    "scope": "path", "id": qid, "path_id": pid, "hop": tpos - 1,
                    "parent": path[tpos - 2], "child": child,
                    "parent_title": nodes[path[tpos - 2]][0],
                    "child_title": nodes[child][0], "child_sent_idx": nodes[child][1],
                    "child_support": int(y[child]), "path_len": L,
                    "reader_h_before": h_prefix[-1],
                    "reader_h_after": h_after,
                    "delta_h": h_after - h_prefix[-1],
                    "answer_before": path_answer,
                    "answer_after": after_answer,
                    "em_before": path_em, "em_after": after_em,
                    "f1_before": path_f1, "f1_after": after_f1,
                    "answer_changed": int(after_answer != path_answer),
                    "delta_em": after_em - path_em,
                    "delta_f1": after_f1 - path_f1,
                    "answer_em": int(row["em"]),
                })
            path_rows.append({
                "id": qid, "path_id": pid, "path": list(path), "length": L,
                "reader_h_full": h_prefix[-1], "reader_gain_total": h_prefix[0] - h_prefix[-1],
                "proxy_fz_full": fz_prefix[-1], "proxy_gain_total": fz_prefix[-1],
                "support_hits": int(sum(int(y[i]) for i in path)),
                "answer": path_answer, "answer_em_path": path_em, "answer_f1_path": path_f1,
                "answer_em": int(row["em"]), "answer_f1": float(row["f1"]),
                "question_length": len(sel),
            })

        # Forest-level edge deletion: remove the child evidence from the full
        # selected forest context.
        for i in sel:
            if parents[i] < 0:
                continue
            subset = tuple(sorted(j for j in sel if j != i))
            h_after = H[subset]
            after_answer = A[subset]
            after_em, after_f1 = ans_metrics(after_answer, gold_answer)
            edge_rows.append({
                "scope": "forest", "id": qid, "path_id": -1, "hop": -1,
                "parent": parents[i], "child": i,
                "parent_title": nodes[parents[i]][0], "child_title": nodes[i][0],
                "child_sent_idx": nodes[i][1], "child_support": int(y[i]),
                "path_len": -1,
                "reader_h_before": H_forest, "reader_h_after": h_after,
                "delta_h": h_after - H_forest,
                "answer_before": full_answer, "answer_after": after_answer,
                "em_before": full_em, "em_after": after_em,
                "f1_before": full_f1, "f1_after": after_f1,
                "answer_changed": int(after_answer != full_answer),
                "delta_em": after_em - full_em,
                "delta_f1": after_f1 - full_f1,
                "answer_em": int(row["em"]),
            })

        if qi % 50 == 49:
            print("analysis", qi + 1, flush=True)

    save(OUT / "edge_analysis_per_question.json", per_question)
    save(OUT / "edge_analysis_hop.json", hop_rows)
    save(OUT / "edge_analysis_edges.json", edge_rows)
    save(OUT / "edge_analysis_paths.json", path_rows)

    # Summary statistics.
    forest_edges = [e for e in edge_rows if e["scope"] == "forest"]
    path_edges = [e for e in edge_rows if e["scope"] == "path"]
    def stats(rows, key):
        vals = [float(x[key]) for x in rows]
        return {"n": len(vals), "mean": float(np.mean(vals)) if vals else 0.0,
                "median": float(np.median(vals)) if vals else 0.0,
                "std": float(np.std(vals)) if vals else 0.0}
    summary = {
        "questions": len(per_question),
        "mean_reader_h_forest": float(np.mean([x["reader_h_forest"] for x in per_question])),
        "mean_reader_h_question_only": float(np.mean([x["reader_h_question_only"] for x in per_question])),
        "mean_reader_entropy_reduction_forest": float(np.mean([x["reader_h_question_only"] - x["reader_h_forest"] for x in per_question])),
        "mean_support_f1": float(np.mean([x["support_f1"] for x in per_question])),
        "mean_path_len": float(np.mean([x["max_path_len"] for x in per_question])),
        "mean_near_duplicate": float(np.mean([x["near_duplicate"] for x in per_question])),
        "gold_in_hypotheses_rate": float(np.mean([x["gold_in_hypotheses"] for x in per_question])),
        "forest_edge": stats(forest_edges, "delta_h"),
        "path_edge": stats(path_edges, "delta_h"),
        "hop_reader_gain": stats(hop_rows, "reader_gain"),
        "hop_proxy_gain": stats(hop_rows, "proxy_gain"),
        "forest_edges_support_mean_delta": float(np.mean([e["delta_h"] for e in forest_edges if e["child_support"]])) if any(e["child_support"] for e in forest_edges) else 0.0,
        "forest_edges_nonsupport_mean_delta": float(np.mean([e["delta_h"] for e in forest_edges if not e["child_support"]])) if any(not e["child_support"] for e in forest_edges) else 0.0,
        "forest_edges_key": int(sum(e["delta_h"] > 0.01 for e in forest_edges)),
        "forest_edges_redundant": int(sum(abs(e["delta_h"]) <= 0.01 for e in forest_edges)),
        "forest_edges_harmful": int(sum(e["delta_h"] < -0.01 for e in forest_edges)),
        "forest_edges_answer_changed": int(sum(e["answer_changed"] for e in forest_edges)),
        "forest_edges_em_drop": int(sum(e["em_after"] < e["em_before"] for e in forest_edges)),
        "forest_edges_key_but_answer_same": int(sum(e["delta_h"] > 0.01 and not e["answer_changed"] for e in forest_edges)),
        "path_edges_answer_changed": int(sum(e["answer_changed"] for e in path_edges)),
        "path_edges_em_drop": int(sum(e["em_after"] < e["em_before"] for e in path_edges)),
    }
    summary["info_redundancy_rate"] = summary["forest_edges_redundant"] / max(1, len(forest_edges))
    save(OUT / "edge_analysis_summary.json", summary)

    with (OUT / "edge_analysis_edges.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(edge_rows[0]))
        w.writeheader(); w.writerows(edge_rows)
    with (OUT / "edge_analysis_hop.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hop_rows[0]))
        w.writeheader(); w.writerows(hop_rows)
    with (OUT / "edge_analysis_per_question.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_question[0]))
        w.writeheader(); w.writerows(per_question)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
