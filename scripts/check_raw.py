#!/usr/bin/env python3
"""Check a CHILDES download against the paper's corpora, before and after the data step.

  python scripts/check_raw.py            # after unpacking: are the 38 corpora (+ TalkMoves) in data/raw?
  python scripts/check_raw.py --built    # after run/01_data.sh: do the rebuilt files match the paper's?

Each corpus must sit where the paper had it: Gleason, HSLLD, OCSC and Sachs in data/raw/eng/<Corpus>/,
everything else (TalkMoves included) in data/raw/train/eng/<Corpus>/. The folder name must be the corpus
name below. The split goes by corpus name, but the SFT sample does not: build_sft_corpus.py takes slots in
file order, walking data/raw/train before data/raw, and draws its seeded per-child caps and dev children in
that order, so a corpus in the other root changes which training turns are kept. MIN_FILES is the number
of transcripts of each corpus that contributed turns to the paper's data, so a download with fewer .cha
files is incomplete. Folders of other corpora are reported; the split drops them with --paper.

--built checks the training side: every CHILDES row of data/steer/kl/subset.json (the 30,000 turns all
training runs use) must be in the rebuilt SFT corpus. The test side is checked by rebuild_slots.py (SHA-1 per
replay opening).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOTS = ("data/raw/eng", "data/raw/train/eng")
IN_RAW_ENG = {"Gleason", "HSLLD", "OCSC", "Sachs"}   # the paper's placement; all others in data/raw/train/eng
TEST = ["Bliss", "Evans", "Fletcher", "Garvey", "Gleason", "HSLLD", "Warren", "Wells"]
MIN_FILES = {"Bates": 72, "Belfast": 89, "Bliss": 7, "Bloom": 17, "Bohannon": 27, "Braunwald": 129, "Brown": 199,
             "Clark": 47, "Demetras1": 26, "Demetras2": 34, "Evans": 22, "Fletcher": 72, "Forrester": 19,
             "Garvey": 45, "Gleason": 70, "HSLLD": 580, "Higginson": 5, "Howe": 16, "Kuczaj": 198, "Lara": 105,
             "MPI-EVA-Manchester": 339, "MacWhinney": 264, "Manchester": 369, "Morisset": 196, "Nelson": 20,
             "OCSC": 303, "Peters": 11, "Post": 18, "Sachs": 56, "Suppes": 49, "Thomas": 309, "Tommerdahl": 40,
             "Valian": 38, "VanHouten": 103, "VanKleeck": 40, "Warren": 17, "Weist": 182, "Wells": 223,
             "TalkMoves": 131}


def check_raw() -> int:
    bad = 0
    for c in sorted(MIN_FILES, key=str.lower):
        dirs = [Path(r) / c for r in ROOTS if (Path(r) / c).is_dir()]
        n = sum(len(list(d.rglob("*.cha"))) for d in dirs)
        side = "test" if c in TEST else "train"
        want = ROOTS[0] if c in IN_RAW_ENG else ROOTS[1]
        if not dirs:
            state = "MISSING" + ("  (run scripts/ingest_talkmoves.py)" if c == "TalkMoves" else ""); bad += 1
        elif len(dirs) > 1:
            state = f"IN BOTH ROOTS ({n} .cha): keep one copy, in {want}"; bad += 1
        elif str(dirs[0].parent) != want:
            state = f"WRONG ROOT: in {dirs[0].parent}, the paper had it in {want} (move it)"; bad += 1
        elif n < MIN_FILES[c]:
            state = f"INCOMPLETE: {n} .cha, the paper used {MIN_FILES[c]}"; bad += 1
        else:
            state = f"ok ({n} .cha, {MIN_FILES[c]} used) in {dirs[0].parent}"
        print(f"  {c:20s} {side:5s} {state}")
    extra = sorted({p.name for r in ROOTS if Path(r).is_dir() for p in Path(r).iterdir() if p.is_dir()} - set(MIN_FILES))
    if extra:
        print(f"other corpora found (not used; split_corpora.py --paper drops them): {', '.join(extra)}")
    print("all 38 corpora + TalkMoves present" if not bad else f"{bad} problem(s)")
    return bad


def check_built() -> int:
    ids = set()
    for f in glob.glob("data/train_sft/sft/eng/*.jsonl"):
        ids |= {json.loads(l)["slot_id"] for l in open(f, encoding="utf-8") if l.strip()}
    if not ids:
        print("no SFT corpus at data/train_sft/sft/eng (run run/01_data.sh first)"); return 1
    want = json.load(open("data/steer/kl/subset.json"))
    miss = [i for i in want if i not in ids]
    print(f"training subset: {len(want) - len(miss):,} / {len(want):,} turns found in the rebuilt SFT corpus")
    for i in miss[:10]:
        print(f"  missing {i}")
    seeds = Path("data/seeds/replay_contexts_v2test.json")
    print(f"replay openings: {'rebuilt' if seeds.exists() else 'NOT rebuilt (scripts/rebuild_slots.py)'}")
    return len(miss) + (not seeds.exists())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--built", action="store_true", help="check the outputs of run/01_data.sh instead of data/raw")
    sys.exit(1 if (check_built() if ap.parse_args().built else check_raw()) else 0)


if __name__ == "__main__":
    main()
