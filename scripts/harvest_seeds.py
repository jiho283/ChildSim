#!/usr/bin/env python3
"""Real adult turns for the adult simulator of the free conversations (scripts/steer/free_chat.py).

From the test corpora's own conversation files (the same file filters as extract_childes, restricted to the corpora of
data/processed_v3/test and to child_identity.is_band_register), take every adult utterance that immediately precedes a
turn of the target child and looks like an elicitation: a question (? terminator) or a wh-/"tell me"-style opener, 3-18
words. Per age, keep the 200 most frequent (questions first, then by count, then shorter).

The output quotes CHILDES, so it is not released. The released pointer file data/seeds/dialogue_seeds.pointers.json holds
no text: per age and rank, the count, question flag, corpora and a SHA-1 of the text. The harvest checks every kept text
against it and exits 1 if any differs.

  python scripts/harvest_seeds.py                     # -> data/seeds/dialogue_seeds.json, checked against the pointers
  python scripts/harvest_seeds.py --make-pointers data/seeds/dialogue_seeds.json   # (how the pointer file was made)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import child_identity  # noqa: E402
from child_identity import is_band_register, is_clinical_atypical, is_conversational, is_excluded_path  # noqa: E402
from chat_io import age_bin, corpus_for, _token_word  # noqa: E402

BINS = ["4", "5-6", "7-8", "9-10"]
# adult / interviewer tiers; anything else (CHI, siblings, other children) is never an adult prompt
ADULT_ROLES = {
    "MOT", "FAT", "INV", "EXP", "GRA", "GRM", "GRF", "TEA", "ADU", "PAR",
    "AUN", "UNC", "NAN", "OPA", "OMA", "CAR", "MAG", "RES", "OBS", "WOM", "MAN",
}
# elicitation openers (first word); questions are detected by the '?' terminator
CUES = {
    "what", "where", "who", "why", "how", "when", "which", "whose", "tell",
    "can", "could", "do", "did", "does", "are", "is", "would", "will", "have",
    "show", "say",
}
MIN_TOK, MAX_TOK = 3, 18


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def clean_seed(utt) -> tuple[str, bool] | None:
    """(surface text, is_question) for a usable prompt, else None."""
    is_question = "?" in [w for w in (getattr(t, "word", None) for t in utt.tokens) if w]
    words = [w for w in (_token_word(t) for t in utt.tokens) if w]
    if not (MIN_TOK <= len(words) <= MAX_TOK) or not any(any(c.isalpha() for c in w) for w in words):
        return None
    return re.sub(r"\s+", " ", " ".join(words)).strip(), is_question


def harvest_file(path: Path, lang_root: Path) -> list[tuple[str, str, bool, str]]:
    """(age, text, is_question, corpus) for each adult elicitation that immediately precedes a child turn."""
    import pylangacq
    try:
        reader = pylangacq.read_chat(str(path))
    except Exception as e:  # noqa: BLE001
        print(f"[skip] {path}: {e}")
        return []
    ages = reader.ages()
    b = age_bin(int(ages[0].in_months())) if ages and ages[0] is not None else None
    if b is None:
        return []
    corpus = corpus_for(path, lang_root)
    utts = list(reader.utterances())
    out = []
    for i, u in enumerate(utts):
        if u.participant not in ADULT_ROLES or i + 1 >= len(utts) or utts[i + 1].participant != "CHI":
            continue
        cleaned = clean_seed(u)
        if cleaned is None:
            continue
        text, is_q = cleaned
        if is_q or (text.lower().split() or [""])[0] in CUES:
            out.append((b, text, is_q, corpus))
    return out


def band_corpora(split_dir: Path) -> set[str]:
    """The corpora of the test split (derived from its own files)."""
    out: set[str] = set()
    for f in sorted(split_dir.glob("*.jsonl")):
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                out.add(json.loads(line)["corpus"])
    return out


def harvest(roots: list[Path], corpora: set[str], per_bin: int) -> dict[str, list[dict]]:
    files, seen, dropped = [], set(), Counter()
    for root in roots:
        if not root.is_dir():
            continue
        for f in sorted(root.rglob("*.cha")):
            corp = corpus_for(f, root)
            key = f"{corp}/{f.relative_to(root)}"
            if key in seen:
                continue
            seen.add(key)
            if corp in child_identity.UNUSABLE_CORPORA:
                dropped["unusable_corpus"] += 1
            elif is_excluded_path(corp, str(f)):
                dropped["excluded_path"] += 1
            elif is_clinical_atypical(corp, str(f)):
                dropped["clinical"] += 1
            elif not is_conversational(corp, str(f)):
                dropped["non_conversational"] += 1
            elif corp not in corpora:
                dropped["not_a_test_corpus"] += 1
            elif not is_band_register(corp, str(f)):
                dropped["not_band_register"] += 1
            else:
                files.append((f, root))
    print(f"{len(files)} of {len(seen)} .cha files pass the filters (dropped: "
          + ", ".join(f"{k} {v}" for k, v in sorted(dropped.items())) + ")")
    pool: dict[str, dict[str, dict]] = defaultdict(dict)       # age -> text -> {n, question, corpora}
    for f, root in files:
        for b, text, is_q, corpus in harvest_file(f, root):
            rec = pool[b].setdefault(text, {"n": 0, "question": False, "corpora": Counter()})
            rec["n"] += 1
            rec["question"] = rec["question"] or is_q
            rec["corpora"][corpus] += 1
    out = {}
    for b in BINS:
        ranked = sorted(pool[b].items(), key=lambda kv: (not kv[1]["question"], -kv[1]["n"], len(kv[0])))
        out[b] = [{"text": t, "n": r["n"], "question": r["question"], "corpora": dict(r["corpora"].most_common(5))}
                  for t, r in ranked[:per_bin]]
    return out


def make_pointers(seeds: dict) -> dict:
    return {"_meta": {"what": "adult turns of free_chat's adult simulator: per age and rank, count, question flag, corpora "
                              "and the SHA-1 of the text (no text); rebuild with scripts/harvest_seeds.py"},
            "eng": {b: [{"id": f"{b}_{i:03d}", "n": s["n"], "question": s["question"], "corpora": s["corpora"],
                         "sha1": sha1(s["text"])} for i, s in enumerate(seeds["eng"][b])] for b in BINS}}


def check(seeds: dict, ptr: dict) -> int:
    bad = 0
    for b in BINS:
        got, want = seeds[b], ptr["eng"][b]
        if len(got) != len(want):
            print(f"{b}: {len(got)} turns kept, pointer file has {len(want)}", file=sys.stderr)
        for i, p in enumerate(want):
            if i >= len(got) or sha1(got[i]["text"]) != p["sha1"]:
                bad += 1
                if bad <= 10:
                    print(f"text differs: {p['id']} (n {p['n']}, corpora {p['corpora']})", file=sys.stderr)
        bad += max(0, len(got) - len(want))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", nargs="+", default=["data/raw/eng", "data/raw/train/eng"],
                    help="raw CHAT roots (the test corpora sit in both)")
    ap.add_argument("--split-dir", default="data/processed_v3/test/eng", help="the test split; its corpora define the pool")
    ap.add_argument("--per-bin", type=int, default=200)
    ap.add_argument("--out", default="data/seeds/dialogue_seeds.json")
    ap.add_argument("--pointers", default="data/seeds/dialogue_seeds.pointers.json")
    ap.add_argument("--make-pointers", metavar="SEEDS_JSON", help="write --pointers from an existing seeds file and stop")
    a = ap.parse_args()
    if a.make_pointers:
        Path(a.pointers).write_text(json.dumps(make_pointers(json.loads(Path(a.make_pointers).read_text())), indent=1) + "\n")
        print(f"-> {a.pointers}")
        return
    corpora = band_corpora(Path(a.split_dir))
    if not corpora:
        sys.exit(f"no test split under {a.split_dir}: run run/01_data.sh first")
    print(f"test corpora ({len(corpora)}): {' '.join(sorted(corpora))}")
    seeds = harvest([Path(d) for d in a.raw_dir], corpora, a.per_bin)
    meta = {"source": "CHILDES adult tiers immediately preceding a target-child turn; questions or wh-/tell-openers, "
                      f"{MIN_TOK}-{MAX_TOK} words; test corpora, band-register conversation files",
            "builder": "scripts/harvest_seeds.py", "per_bin": a.per_bin}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"_meta": meta, "eng": seeds}, ensure_ascii=False, indent=2), encoding="utf-8")
    bad = check(seeds, json.loads(Path(a.pointers).read_text()))
    print(f"{sum(len(v) for v in seeds.values())} adult turns -> {a.out}; {bad} differ from {a.pointers}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
