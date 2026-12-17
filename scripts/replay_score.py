#!/usr/bin/env python3
"""Replay slot identity (imported by scripts/paper/review_replay_stats.py; the talk tables group rows with it)."""
from __future__ import annotations


def slot_key(r: dict) -> str:
    """Identity of a replay slot. `slot_id` alone is NOT unique: it is `<file stem>:<speaker>:<line>`,
    and a few corpora reuse a file name in two folders (Wells Neil/020225 vs Jack/020225, Gleason
    Father/olivia vs Mother/olivia -- 3 of 500 slots at 2-3 in replay_contexts_v2test.json). Grouping
    on it merged two slots into one turn. The gold turn disambiguates; seeds and generated rows both carry it."""
    return f"{r['slot_id']}|{r.get('gold', '')}"
