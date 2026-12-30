"""Common paths and text utilities for the Graph-RAG experiments."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/hotpotqa/hotpot_dev_distractor_v1.json"
DEV_CHANNELS = ROOT / "experiments/setce_cmi/channels.json"
HOLDOUT_DIR = ROOT / "experiments/reasoning_mi/holdout500"
HOLDOUT_CHANNELS = HOLDOUT_DIR / "channels.json"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--valhalla--t5-base-qa-qg-hl/snapshots/"
    "0286be61d8d9de5650fdd21ed8923a7bc226e704"
)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1),
        encoding="utf-8",
    )


def key(s: str) -> str:
    return " ".join(re.findall(r"\w+", s.casefold()))


def mentions(title: str, text: str) -> bool:
    """Title/alias mention test used by the original report."""
    name = key(re.sub(r"\s*\([^()]+\)$", "", title))
    return len(name) >= 3 and " " + name + " " in " " + key(text) + " "


def words(s: str):
    return re.findall(r"[a-z0-9]+", s.lower())


def bm25(q: str, nodes):
    """The same simple BM25 used by the original experiments."""
    docs = [Counter(words(t + " " + s)) for t, i, s in nodes]
    df = Counter(w for d in docs for w in d)
    avg = sum(d.total() for d in docs) / (len(docs) or 1)
    return [
        sum(
            math.log((len(docs) + 1) / (df[w] + 0.5))
            * d[w]
            * 2.5
            / (d[w] + 1.5 * (0.25 + 0.75 * d.total() / avg))
            for w in sorted(set(words(q)))
            if w in d
        )
        for d in docs
    ]


def prompt(q: str, nodes) -> str:
    return "question: " + q + " context: " + " ".join(
        t + ": " + s.strip() for t, i, s in sorted(nodes)
    )


def raw_by_id():
    return {g["_id"]: g for g in load(DATA)}


def dev_channels():
    return load(DEV_CHANNELS)


def holdout_channels():
    return load(HOLDOUT_CHANNELS)
