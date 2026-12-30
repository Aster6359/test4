"""Per-question entity-claim graph construction and hybrid graph retrieval.

The graph is built from the ten HotpotQA distractor paragraphs only.  Gold
supporting facts are never used for graph construction or candidate selection.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from common import bm25, mentions, prompt, words


def _jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def build_graph(question, context, jaccard_threshold=0.3, seed_top=2):
    titles = [t for t, _ in context]
    nodes = []
    for t, sents in context:
        for i, s in enumerate(sents):
            nodes.append([t, i, s])
    scores = bm25(question, nodes)
    title_nodes = defaultdict(list)
    title_score = {}
    for j, (t, i, s) in enumerate(nodes):
        title_nodes[t].append(j)
        title_score[t] = max(title_score.get(t, -1e9), scores[j])

    adj = defaultdict(set)
    mention_bridge = {}

    # Cross-paragraph title mentions: the report's bridge evidence signal.
    for j, (t, i, s) in enumerate(nodes):
        for other in titles:
            if other == t or not mentions(other, s):
                continue
            adj[t].add(other)
            adj[other].add(t)
            if (t, other) not in mention_bridge or scores[j] > scores[mention_bridge[(t, other)]]:
                mention_bridge[(t, other)] = j

    # Lexical similarity edges as a fallback for paragraphs not joined by a
    # title mention.  This is the Jaccard component of the report's pairing
    # rule, now represented as graph edges.
    sets = [set(words(s)) for t, i, s in nodes]
    for a in range(len(nodes)):
        if not sets[a]:
            continue
        ta = nodes[a][0]
        for b in range(a + 1, len(nodes)):
            tb = nodes[b][0]
            if ta == tb or not sets[b]:
                continue
            if _jaccard(sets[a], sets[b]) >= jaccard_threshold:
                adj[ta].add(tb)
                adj[tb].add(ta)

    # Seeds: exact title mentions in the question, plus top BM25 paragraph
    # titles as a robust fallback for questions that only mention an alias.
    seeds = {t for t in titles if mentions(t, question)}
    if not seeds:
        seeds.add(max(titles, key=lambda t: title_score[t]))
    for t in sorted(titles, key=lambda t: -title_score[t])[:seed_top]:
        seeds.add(t)

    dist = {t: 0 for t in seeds}
    pred = {t: None for t in seeds}
    queue = list(seeds)
    for t in queue:
        for other in sorted(adj[t]):
            if other in dist:
                continue
            dist[other] = dist[t] + 1
            queue.append(other)
            bridge = mention_bridge.get((t, other))
            if bridge is None:
                # Jaccard or reverse-mention edge: use the best sentence in
                # the predecessor's paragraph as the propagation point.
                bridge = max(title_nodes[t], key=lambda j: scores[j]) if title_nodes[t] else None
            pred[other] = (t, bridge)

    return {
        "q": question,
        "nodes": nodes,
        "titles": titles,
        "scores": scores,
        "title_nodes": title_nodes,
        "title_score": title_score,
        "adj": adj,
        "mention_bridge": mention_bridge,
        "seeds": seeds,
        "dist": dist,
        "pred": pred,
    }


def _node_score(info, j):
    t, i, s = info["nodes"][j]
    return info["scores"][j] - 2.0 * min(info["dist"].get(t, 3), 3) + (0.5 if i == 0 else 0.0)


def _rank_graph_candidates(info, max_tokens, max_nodes):
    q = info["q"]
    base = info["_base"]
    costs = info["_costs"]
    valid = [j for j in range(len(info["nodes"])) if base + costs[j] <= max_tokens]
    cand = [j for j in valid if info["dist"].get(info["nodes"][j][0], 99) <= 2]
    chosen = []
    by_title = defaultdict(list)
    for j in cand:
        by_title[info["nodes"][j][0]].append(j)
    # One lead per reached paragraph first, mirroring the report's candidate
    # construction, then fill by relevance.
    for title in sorted(by_title, key=lambda t: -max(_node_score(info, j) for j in by_title[t])):
        best = max(by_title[title], key=lambda j: _node_score(info, j))
        if len(chosen) < max_nodes:
            chosen.append(best)
    for j in sorted(cand, key=lambda j: _node_score(info, j), reverse=True):
        if j not in chosen and len(chosen) < max_nodes:
            chosen.append(j)
    return chosen


def retrieve(question, context, tokenizer, report_nodes=None, max_nodes=16,
             max_tokens=256, seed_top=2, mode="hybrid", jaccard_threshold=0.3):
    """Return a candidate set and graph metadata.

    mode: "graph" uses graph expansion only; "hybrid" starts from the report's
    SetCE sentence candidates and fills remaining slots by graph expansion.
    """
    info = build_graph(question, context, jaccard_threshold=jaccard_threshold, seed_top=seed_top)
    base = len(tokenizer(prompt(question, [])).input_ids)
    costs = [
        len(tokenizer(prompt(question, [n])).input_ids) - base
        for n in info["nodes"]
    ]
    info["_base"] = base
    info["_costs"] = costs

    graph_ranked = _rank_graph_candidates(info, max_tokens=max_tokens, max_nodes=max_nodes)

    report_full = []
    if mode == "hybrid" and report_nodes is not None:
        lookup = {(n[0], n[1]): j for j, n in enumerate(info["nodes"])}
        for title, sent_idx, _ in report_nodes:
            j = lookup.get((title, sent_idx))
            if j is not None and base + costs[j] <= max_tokens:
                if j not in report_full:
                    report_full.append(j)
    chosen = []
    if mode == "hybrid":
        chosen.extend(report_full[:max_nodes])
    for j in graph_ranked:
        if j not in chosen and len(chosen) < max_nodes:
            chosen.append(j)
    if not chosen:
        # Defensive fallback: the best valid sentence, even beyond two hops.
        valid = [j for j in range(len(info["nodes"])) if base + costs[j] <= max_tokens]
        chosen = [max(valid, key=lambda j: _node_score(info, j))]

    chosen_index = {j: k for k, j in enumerate(chosen)}
    parents = []
    for j in chosen:
        t = info["nodes"][j][0]
        p = -1
        if info["dist"].get(t, 99) > 0 and t in info["pred"] and info["pred"][t] is not None:
            prev, bridge = info["pred"][t]
            if bridge in chosen_index:
                p = chosen_index[bridge]
            else:
                # Prefer a selected sentence from the predecessor title that
                # mentions this title; if none, leave the node as a root.
                alts = [
                    k for k, jj in enumerate(chosen)
                    if info["nodes"][jj][0] == prev and mentions(t, info["nodes"][jj][2])
                ]
                if alts:
                    p = max(alts, key=lambda k: info["scores"][chosen[k]])
        parents.append(p)

    return {
        "nodes": [info["nodes"][j] for j in chosen],
        "full_indices": chosen,
        "base": base,
        "costs": [costs[j] for j in chosen],
        "bm": [info["scores"][j] for j in chosen],
        "parents": parents,
        "hop": [min(info["dist"].get(info["nodes"][j][0], 3), 3) for j in chosen],
        "seed": [int(info["nodes"][j][0] in info["seeds"]) for j in chosen],
        "seeds": sorted(info["seeds"]),
        "dist": info["dist"],
        "mode": mode,
    }
