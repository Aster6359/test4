"""Graph-aware adaptation of the report's joint mutual-information model.

The report's model used a disjoint pair matching over candidate sentences.  Here
the parent map comes from the query-time evidence forest built in
``graph_core.retrieve``.  A node may have one parent and multiple children;
ancestor-closed selected sets are scored exactly by summing over M, T and the
selected support states.
"""
from __future__ import annotations

import hashlib
import math
import re
import string

import numpy as np

from common import mentions, words


def norm(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def _jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def _edge(nodes, sets, i, j):
    a, b = nodes[i][0], nodes[j][0]
    bridge = a != b and (a.lower() in nodes[j][2].lower() or b.lower() in nodes[i][2].lower())
    sim = _jaccard(sets[i], sets[j])
    return (int(bridge), sim, int(a == b))


def encode(r):
    """Same base features as the report, with graph parents instead of pairs."""
    ns = r["nodes"]
    n = len(ns)
    labels = list(dict.fromkeys(norm(h) for h in r["hypotheses"])) + [None]
    ix = [next(j for j, h in enumerate(r["hypotheses"]) if norm(h) == t) for t in labels[:-1]]
    log = np.array(r["logp"])[:, ix]
    bm = np.array(r["bm"], dtype=float)
    bm = bm / max(bm.max(), 1e-9)
    sets = [set(words(s)) for _, _, s in ns]
    parent = list(r["parents"])

    def edge(i, j):
        return _edge(ns, sets, i, j)

    features = []
    for k, t in enumerate(labels):
        other = t is None
        ll = np.zeros(n + 1) if other else log[:, k]
        gain = np.clip(ll[1:] - ll[0], -6, 6)
        match = [
            int(bool(t) and (" " + t + " ") in (" " + norm(a + " " + s) + " "))
            for a, _, s in ns
        ]
        feat = []
        for j in range(n):
            i = parent[j]
            x = [
                1,
                bm[j],
                ns[j][1] == 0,
                r["costs"][j] / 50,
                other,
                match[j],
                gain[j],
                np.clip(ll[j + 1], -8, 0),
                bm[j] * match[j],
                k == 0,
            ]
            if i < 0:
                feat.append([x + [0.0] * 14] * 2)
            else:
                e = [1.0, *edge(i, j), match[i], gain[i], bm[i]]
                feat.append([x + e + [0.0] * 7, x + e + e])
        features.append(feat)
    return {
        "labels": labels,
        "parents": parent,
        "F": np.asarray(features, dtype=float),
        "nt": len(labels),
    }


def features(r):
    f = encode(r)
    ns = r["nodes"]
    titles = sorted(set(n[0] for n in ns))
    refs = {a: [int(t != a and mentions(a, s)) for t, _, s in ns] for a in titles}
    candidates = sorted(
        [a for a in titles if any(refs[a])],
        key=lambda a: (mentions(a, r["q"]), -sum(refs[a]), a),
    )[:6]
    ms = [None] + candidates
    hops = np.asarray(r.get("hop", [3] * len(ns)), dtype=float)
    seeds = np.asarray(r.get("seed", [1] * len(ns)), dtype=float)
    has_parent = np.asarray([int(p >= 0) for p in r["parents"]], dtype=float)
    report_flag = np.asarray(r.get("report", [0] * len(ns)), dtype=float)
    report_rank = np.asarray(r.get("report_rank", [-1] * len(ns)), dtype=float)
    graph_extra = np.stack(
        [
            np.minimum(hops, 3) / 3.0,
            seeds,
            has_parent,
            report_flag,
            np.where(report_rank >= 0, (report_rank + 1.0) / 12.0, 0.0),
        ],
        axis=1,
    )
    F = []
    for a in ms:
        extra = np.array(
            [
                [
                    a is not None,
                    t == a,
                    refs[a][j] if a else 0,
                    any(refs[b][j] for b in candidates),
                    t == a and i == 0,
                ]
                for j, (t, i, s) in enumerate(ns)
            ],
            dtype=float,
        )
        extra = np.concatenate([extra, graph_extra], axis=1)[:, None, :]
        v = f["F"]
        F.append(
            np.concatenate(
                [v, np.broadcast_to(extra, (*v.shape[:-1], extra.shape[-1]))], axis=-1
            )
        )
    f.update(ms=ms, refs=refs, F=np.concatenate(F), nt=len(f["labels"]), nodes=ns)
    return f


def target(r, f, g):
    """Gold answer class T and support labels X.  Used for training/eval only."""
    facts = set(map(tuple, g["supporting_facts"]))
    y = np.array([int((t, i) in facts) for t, i, _ in r["nodes"]])
    labels = f["labels"]
    a = norm(g["answer"])
    t = labels.index(a) if a in labels else len(labels) - 1
    ctx = dict(g["context"])
    dest = {
        a
        for a, _ in facts
        for b, j in facts
        if a != b and 0 <= j < len(ctx.get(b, [])) and mentions(a, ctx[b][j])
    }
    bridge = (
        next(iter(dest))
        if all(0 <= j < len(ctx.get(b, [])) for b, j in facts)
        and len(dest) == 1
        and g["type"] == "bridge"
        else None
    )
    m = f["ms"].index(bridge) if bridge in f["ms"] else 0
    return m, t, y, len(facts), bridge, g["type"]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_count_and_weights(fs, ys, idx, max_m=7, max_t=9):
    counts = np.ones((max_m, max_t))
    X, Y = [], []
    for i in idx:
        f, (m, t, y, n, bridge, kind) = fs[i], ys[i]
        tcol = max_t - 1 if t == f["nt"] - 1 else t
        counts[m, tcol] += 1
        F = f["F"][m * f["nt"]:(m + 1) * f["nt"]]
        for j, v in enumerate(y):
            p = f["parents"][j]
            ps = int(y[p]) if p >= 0 else 0
            X.append(F[t, j, ps])
            Y.append(v)
    X = np.asarray(X)
    Y = np.asarray(Y)
    w = np.zeros(X.shape[1])
    reg = 4 * np.eye(len(w))
    for _ in range(50):
        pr = sigmoid(X @ w)
        step = np.linalg.solve(
            X.T @ ((pr * (1 - pr))[:, None] * X) + reg,
            X.T @ (pr - Y) + reg @ w,
        )
        w -= step
        if max(abs(step)) < 1e-8:
            break
    return counts, w


def fold_assignment(ids):
    order = sorted(ids, key=lambda q: hashlib.sha256(q.encode()).digest())
    return {q: i % 5 for i, q in enumerate(order)}


def model_outputs(f, counts, w, max_t=9):
    """Return p(X=1 | m,t,parent state) and the per-question prior p(m,t)."""
    m = len(f["ms"])
    nt = f["nt"]
    p1 = sigmoid(f["F"] @ w).reshape(m, nt, len(f["nodes"]), 2)
    cols = list(range(nt - 1)) + [max_t - 1]
    prior = counts[:m][:, cols]
    prior = prior / prior.sum()
    return p1, prior


def subset_score(f, p1, prior, subset):
    """I((T,M); X_subset) for an ancestor-closed subset of evidence nodes."""
    if not subset:
        return 0.0
    m, nt, n, _ = p1.shape
    subset = list(subset)
    pos = {node: j for j, node in enumerate(subset)}
    k = len(subset)
    bits = ((np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1).astype(bool)
    joint = np.broadcast_to(prior[:, :, None], (m, nt, 1 << k)).copy()
    for j, node in enumerate(subset):
        pidx = f["parents"][node]
        if pidx >= 0:
            if pidx not in pos:
                raise ValueError("subset is not ancestor closed")
            ps = bits[:, pos[pidx]]
            p0 = p1[:, :, node, 0][:, :, None]
            p1v = p1[:, :, node, 1][:, :, None]
            prob1 = np.where(ps[None, None, :], p1v, p0)
        else:
            prob1 = np.broadcast_to(p1[:, :, node, 0][:, :, None], (m, nt, 1 << k))
        xi = bits[:, j]
        joint *= np.where(xi[None, None, :], prob1, 1.0 - prob1)
    p_xs = joint.sum(axis=(0, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(joint > 0, joint * np.log2(joint / (prior[:, :, None] * p_xs[None, None, :])), 0.0)
    return float(terms.sum())
