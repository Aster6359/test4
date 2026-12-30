"""Generate the key figures for the course report."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import OUT, load, save

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)


def metrics_figure():
    rows = {r["method"]: r for r in load(OUT / "course_metrics.json")}
    names = ["Report_BM25", "Report_Joint", "Graph_SetCE_Forest", "Graph_Hybrid_Independent", "Graph_Hybrid_Forest"]
    labels = ["Report\nBM25", "Report\nJoint", "Graph SetCE\nForest", "Graph Hybrid\nIndependent", "Graph Hybrid\nForest"]
    metrics = [("support_recall", "Support recall"), ("support_f1", "Support F1"), ("answer_f1", "Answer F1")]
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, (key, label) in enumerate(metrics):
        ax.bar(x + (i - 1) * width, [rows[n][key] for n in names], width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Report baselines vs graph-RAG variants (HotpotQA dev holdout 500)")
    ax.legend(ncol=3, frameon=False)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_metrics.png", dpi=200)
    plt.close(fig)


def deletion_figure():
    rows = [e for e in load(OUT / "edge_analysis_edges.json") if e["scope"] == "forest"]
    sup = [e["delta_h"] for e in rows if e["child_support"]]
    non = [e["delta_h"] for e in rows if not e["child_support"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.linspace(-2.5, 2.5, 41)
    axes[0].hist(sup, bins=bins, alpha=.6, label=f"support (n={len(sup)})", color="#4477aa")
    axes[0].hist(non, bins=bins, alpha=.6, label=f"non-support (n={len(non)})", color="#cc6677")
    axes[0].axvline(0, color="black", linewidth=.8)
    axes[0].set_xlabel(r"$\Delta H$ after deleting the child evidence (bits)")
    axes[0].set_ylabel("Number of forest edges")
    axes[0].set_title("Edge deletion: reader entropy change")
    axes[0].legend(frameon=False)
    # key / redundant / harmful counts
    cats = ["support", "non-support"]
    keys = ["key", "redundant", "deletion lowers H"]
    counts = []
    for name, group in zip(cats, [sup, non]):
        counts.append([
            sum(v > 0.01 for v in group),
            sum(abs(v) <= 0.01 for v in group),
            sum(v < -0.01 for v in group),
        ])
    counts = np.asarray(counts)
    bottom = np.zeros(2)
    for j, key in enumerate(keys):
        axes[1].bar(cats, counts[:, j], bottom=bottom, label=key)
        bottom += counts[:, j]
    axes[1].set_ylabel("Number of edges")
    axes[1].set_title("Deletion outcome (threshold 0.01 bit)")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_edge_deletion.png", dpi=200)
    plt.close(fig)


def hop_figure():
    rows = load(OUT / "edge_analysis_hop.json")
    max_hop = max(r["hop"] for r in rows)
    reader = []
    proxy = []
    for h in range(1, max_hop + 1):
        group = [r for r in rows if r["hop"] == h]
        reader.append(np.mean([r["reader_gain"] for r in group]))
        proxy.append(np.mean([r["proxy_gain"] for r in group]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(range(1, max_hop + 1), reader, marker="o")
    axes[0].axhline(0, color="black", linewidth=.8)
    axes[0].set_xlabel("Hop index along selected path")
    axes[0].set_ylabel("Mean reader entropy reduction (bits)")
    axes[0].set_title("Reader-based per-hop gain")
    axes[1].plot(range(1, max_hop + 1), proxy, marker="o", color="#cc6677")
    axes[1].set_xlabel("Hop index along selected path")
    axes[1].set_ylabel("Mean proxy $F_z$ gain (bits)")
    axes[1].set_title("Support-state proxy per-hop gain")
    for ax in axes:
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_hop_gain.png", dpi=200)
    plt.close(fig)


def scatter_figure():
    rows = load(OUT / "edge_analysis_paths.json")
    x = np.array([r["proxy_fz_full"] for r in rows])
    y = np.array([r["reader_gain_total"] for r in rows])
    corr = np.corrcoef(x, y)[0, 1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(x, y, s=10, alpha=.35)
    ax.set_xlabel("Proxy $F_z$ of path (bits)")
    ax.set_ylabel("Reader entropy reduction H(Q) - H(Q,path) (bits)")
    ax.set_title(f"Proxy score vs reader gain (Pearson r={corr:.2f})")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_proxy_reader_scatter.png", dpi=200)
    plt.close(fig)


def main():
    metrics_figure()
    deletion_figure()
    hop_figure()
    scatter_figure()
    print("figures written", list(FIG.glob("*.png")))


if __name__ == "__main__":
    main()
