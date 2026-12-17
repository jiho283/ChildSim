#!/usr/bin/env python3
"""Rebuild replay slots (CHILDES conversation prefix + the real child's next turn) from slot pointers.

The released pointer files hold no CHILDES text: each slot keeps every metadata field (id, .cha path
relative to the repo root, corpus, age, activity, prompt role, ...) and a SHA-1 of its text (the
context turns' roles and words, the child's turn). This script re-reads the raw transcripts
(downloaded by hand or with download_childes.py), rebuilds each slot with the same code that harvested it
(harvest_replay.file_turns + slots_from_turns), checks the hash and restores the text fields.

Usage
  python scripts/rebuild_slots.py --pointers data/seeds/replay_contexts_v2test.pointers.json \
      --out data/seeds/replay_contexts_v2test.json
  python scripts/rebuild_slots.py --make-pointers data/seeds/replay_contexts_v2test.json \
      --out data/seeds/replay_contexts_v2test.pointers.json        # (how the pointer file was made)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harvest_replay import file_turns, slots_from_turns  # noqa: E402

TEXT = ("context", "gold", "gold_utts")
RAW_ROOTS = ("data/raw/eng", "data/raw/train/eng")


def locate(rel: str, corpus: str, roots: tuple[str, ...], index: dict) -> Path | None:
    """The transcript at its recorded path; else the same path under another raw root; else the one file of
    that name inside the corpus folder (a zip unpacked one level deeper or shallower). The hash check decides
    whether the file found is the right one."""
    path = Path(rel)
    if path.exists():
        return path
    parts = path.parts
    tail = Path(*parts[parts.index(corpus):]) if corpus in parts else None
    for r in roots:
        if tail is not None and (Path(r) / tail).exists():
            return Path(r) / tail
    if corpus not in index:
        index[corpus] = {}
        for r in roots:
            for f in (Path(r) / corpus).rglob("*.cha") if (Path(r) / corpus).is_dir() else []:
                index[corpus].setdefault(f.name, []).append(f)
    hits = index[corpus].get(path.name, [])
    return hits[0] if len(hits) == 1 else None


def digest(slot: dict) -> str:
    text = {"context": [[t["role"], t["text"]] for t in slot["context"]],
            "gold": slot["gold"], "gold_utts": slot["gold_utts"]}
    return hashlib.sha1(json.dumps(text, ensure_ascii=False).encode()).hexdigest()


def make_pointers(src: dict) -> dict:
    out = {}
    for lang, bins in src.items():
        if lang.startswith("_"):
            continue
        out[lang] = {b: [{**{k: v for k, v in s.items() if k not in TEXT}, "sha1": digest(s)} for s in slots]
                     for b, slots in bins.items()}
    return out


def rebuild(ptr: dict, context_turns: int, min_context: int,
            roots: tuple[str, ...] = RAW_ROOTS) -> tuple[dict, int, int]:
    cache: dict = {}
    index: dict = {}
    out, ok, bad = {}, 0, 0
    for lang, bins in ptr.items():
        out[lang] = {}
        for b, items in bins.items():
            rows = []
            for p in items:
                key = (p["file"], p["target_speaker"], p["corpus"])
                if key not in cache:
                    path = locate(p["file"], p["corpus"], roots, index)
                    got = file_turns(path, path.parent, p["target_speaker"], p["corpus"]) if path else None
                    cache[key] = {s["slot_id"]: s for s in slots_from_turns(*got, lang, context_turns, min_context)} if got else {}
                s = cache[key].get(p["slot_id"])
                if s is None:
                    print(f"missing: {p['slot_id']} ({p['file']})", file=sys.stderr); bad += 1; continue
                if digest(s) != p["sha1"]:
                    print(f"text differs: {p['slot_id']} ({p['file']})", file=sys.stderr); bad += 1; continue
                ok += 1
                rows.append({**{k: v for k, v in p.items() if k != "sha1"}, **{k: s[k] for k in TEXT}})
            out[lang][b] = rows
    return out, ok, bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pointers")
    ap.add_argument("--make-pointers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--context-turns", type=int, default=8)
    ap.add_argument("--min-context", type=int, default=2)
    ap.add_argument("--raw-roots", nargs="+", default=list(RAW_ROOTS),
                    help="folders holding <Corpus>/... transcripts, searched when a file is not at its recorded path")
    a = ap.parse_args()
    if a.make_pointers:
        json.dump(make_pointers(json.load(open(a.make_pointers))), open(a.out, "w"), indent=1)
        return
    out, ok, bad = rebuild(json.load(open(a.pointers)), a.context_turns, a.min_context, tuple(a.raw_roots))
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"{ok} slots rebuilt and hash-matched, {bad} missing or different -> {a.out}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
