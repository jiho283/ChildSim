"""Core child vocabulary for the talk tables (imported by the scripts under scripts/paper/).

child_core: the CORE_N most frequent word forms in TRAIN-side child speech (data/processed_v3/train, corpus-disjoint
from the TEST slots), per bin. norm_tok: the word-form normalisation both sides of a comparison go through.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BINS = ["4", "5-6", "7-8", "9-10"]
CORE_N = 100


def norm_tok(t: str) -> str:
    t = t.lower().replace("’", "'").strip(".,!?;:\"()[]")
    return t if t and any(ch.isalpha() for ch in t) else ""


def child_core(bins: list[str] = BINS) -> dict[str, list[str]]:
    """The CORE_N most frequent word forms in TRAIN-side child speech, per bin (all words, not only content)."""
    core = {}
    for b in bins:
        c = Counter()
        for line in (ROOT / f"data/processed_v3/train/eng/{b}.jsonl").open(encoding="utf-8"):
            c.update(w for w in map(norm_tok, json.loads(line)["tokens"]) if w and w not in ("xxx", "yyy", "www"))
        core[b] = [w for w, _ in c.most_common(CORE_N)]
    return core
