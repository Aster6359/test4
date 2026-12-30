"""Build hybrid graph-RAG channels for the 400 dev and 500 holdout questions.

For each question we keep the report's T5 answer hypotheses and the T5 log
likelihoods of the report candidate sentences, then append graph-retrieved
candidate sentences and score those sentences against the same hypotheses.
This keeps the answer target T fixed across the report and graph methods.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

from common import HOLDOUT_CHANNELS, MODEL, OUT, dev_channels, holdout_channels, load, prompt, raw_by_id, save
from graph_core import retrieve

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def softmax(v):
    a = np.exp(v - np.max(v))
    return a / a.sum()


def channel(logp):
    a = np.asarray(logp, dtype=np.float64)
    assert np.isfinite(a).all()
    prior = 0.5 * softmax(a[0]) + 0.5 / a.shape[1]
    change = a[1:] - a[0]
    change -= np.sum(change * prior, axis=1, keepdims=True)
    prob = 1 / (1 + np.exp(-np.clip(change, -6, 6)))
    return prior, prob


def score_texts(tok, model, texts, labels, batch=10):
    """Return one list of per-hypothesis log likelihoods per input text."""
    values = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(texts), batch):
            chunk = texts[start:start + batch]
            chunk_labels = labels[start:start + batch]
            inp = tok(chunk, padding=True, truncation=False, return_tensors="pt").to("cuda")
            assert inp.input_ids.size(1) <= 256
            ids = [j for j, ls in enumerate(chunk_labels) for _ in ls]
            flat = [a for ls in chunk_labels for a in ls]
            width = max(map(len, flat))
            y = torch.tensor([a + [-100] * (width - len(a)) for a in flat], device="cuda")
            z = torch.tensor(ids, device="cuda")
            h = model.get_encoder()(**inp).last_hidden_state
            dec = model._shift_right(y)
            logits = model(
                encoder_outputs=BaseModelOutput(last_hidden_state=h[z]),
                attention_mask=inp.attention_mask[z],
                decoder_input_ids=dec,
                use_cache=False,
            ).logits
            ll = -torch.nn.functional.cross_entropy(
                logits.float().transpose(1, 2), y, reduction="none", ignore_index=-100
            ).sum(1) / (y != -100).sum(1)
            flat_vals = ll.cpu().tolist()
            offset = 0
            for ls in chunk_labels:
                values.append(flat_vals[offset:offset + len(ls)])
                offset += len(ls)
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev400", "holdout500", "both"], default="both")
    parser.add_argument("--max-nodes", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, local_files_only=True).to("cuda").eval()
    raw = raw_by_id()
    splits = {
        "dev400": dev_channels(),
        "holdout500": holdout_channels(),
    }
    if args.split != "both":
        splits = {args.split: splits[args.split]}
    for name, rs in splits.items():
        if args.limit:
            rs = rs[:args.limit]
        t0 = time.time()
        records = []
        tasks = []  # (record_index, node_index, text, labels)
        for ri, r in enumerate(rs):
            g = raw[r["id"]]
            out = retrieve(
                r["q"], g["context"], tok,
                report_nodes=r["nodes"],
                max_nodes=args.max_nodes, mode="hybrid",
            )
            # Map report nodes to their T5 likelihood rows.
            report_map = {(n[0], n[1]): r["logp"][i + 1] for i, n in enumerate(r["nodes"])}
            report_rank = {(n[0], n[1]): i for i, n in enumerate(r["nodes"])}
            logp = [r["logp"][0]]  # question-only row is unchanged
            row_tasks = []
            report_flag = []
            report_rank_values = []
            for ni, n in enumerate(out["nodes"]):
                key = (n[0], n[1])
                if key in report_map:
                    logp.append(report_map[key])
                    report_flag.append(1)
                    report_rank_values.append(report_rank[key])
                else:
                    labels = tok(text_target=r["hypotheses"], truncation=True, max_length=33).input_ids
                    row_tasks.append((ri, ni, prompt(r["q"], [n]), labels))
                    logp.append(None)
                    report_flag.append(0)
                    report_rank_values.append(-1)
            tasks.extend(row_tasks)
            records.append({
                "id": r["id"],
                "q": r["q"],
                "nodes": out["nodes"],
                "bm": out["bm"],
                "base": out["base"],
                "costs": out["costs"],
                "parents": out["parents"],
                "hop": out["hop"],
                "seed": out["seed"],
                "seeds": out["seeds"],
                "report": report_flag,
                "report_rank": report_rank_values,
                "hypotheses": r["hypotheses"],
                "logp": logp,
            })
        print(name, "records", len(records), "new nodes", len(tasks), flush=True)
        # Score all new nodes in batches.
        texts = [t[2] for t in tasks]
        labels = [t[3] for t in tasks]
        vals = score_texts(tok, model, texts, labels)
        for (ri, ni, _, _), row in zip(tasks, vals):
            records[ri]["logp"][ni + 1] = row
        for r in records:
            assert all(x is not None for x in r["logp"])
            prior, prob = channel(r["logp"])
            r["prior"] = prior.tolist()
            r["prob"] = prob.tolist()
        save(OUT / f"{name}_hybrid{args.max_nodes}_channels.json", records)
        save(OUT / f"{name}_hybrid{args.max_nodes}_splits.json", {"id": name, "max_nodes": args.max_nodes, "ids": [r["id"] for r in records]})
        print(name, "done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
