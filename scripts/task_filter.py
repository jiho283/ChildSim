#!/usr/bin/env python3
"""Drop TASK-SOLVING and MONOLOGUE turns from replay / SFT slots.

Why
---
CHILDES conversation is not uniformly usable as (context -> next child turn) data. Some
of it is a test being administered, and the answer lives in a stimulus the model cannot
see. `OCSC` is the extreme case and also the load-bearing one: its metadata says "tasks at
the science museum" (Wagner 2024), its only register declaration is `@Types: cross,
interview, TD` -- which is why `is_conversational` passed it wholesale -- and 96.8% of its
child utterances sit after a `%com: start tasks` marker. The battery includes
`task 1, alphabet`, `task 2, numbers`, arithmetic, `task 5, reading` (aloud, from
standardized passages) and `task 7, descriptive pictures`, plus a Berko-style nonword
plural elicitation:

    [adult] this is called a brib ... if there's one brib now
    [GOLD]  two brill
    [adult] so look so this is called a skack can you say skack
    [GOLD]  skack

Those golds are not the child's own language, they are answers to a hidden stimulus, and no
amount of context lets a model produce them. Training on them teaches noise; evaluating on
them charges the model for not seeing a picture.

What this does NOT remove
-------------------------
Ordinary grounded conversation. Most child talk is physically grounded -- toy play, meals,
"what's that?" / "a truck" -- and that is what child conversation *is*. Groundedness is not
the problem; a **hidden stimulus with a correct answer** is. Deleting grounded play would
delete the corpus.

It also does not remove the whole OCSC battery. Measured: only ~5% of OCSC utterances are
genuinely stimulus-bound (mean length 6.04 against 3.48 for the rest, i.e. the length
inflation is 0.11 words), while dropping OCSC entirely takes school-age SFT to 2,416 / 589 /
0 slots at 5-6 / 7-8 / 9-10. So the filter targets the turns, not the corpus.

The four rules, each independently reported
-------------------------------------------
1. `stimulus_echo`   -- a gold utterance that repeats VERBATIM across >= `min_files`
   distinct transcripts **of a single corpus**. Standardized stimulus text repeats by
   definition ("nineteen minus one equals eighteen" x72 files, "he's tying his shoes" x48,
   "tess was sitting around the house one sunny afternoon" x7). The single-corpus guard is
   what separates a stimulus from a common phrase: "i don't know what that is" also repeats
   across 30 files but spans 4 corpora, and "one two three four five" spans 14, so both
   survive this rule (counting is caught by rule 2 instead, on its own merits).
2. `recitation`      -- counting runs, alphabet runs, arithmetic. Present in Belfast and
   Brown as well as OCSC, so it is not an OCSC-specific rule.
3. `elicitation_frame` -- the prompting turn is a naming/repetition elicitation
   ("this is called a X", "can you say X", "repeat after me", "how do you spell", "what
   comes after"). The child's answer is then a task response by construction.
4. `monologue`       -- the child holds the floor for > `max_utts` utterances or
   > `max_tokens` tokens. Thresholds are FIXED, not age-scaled: an age-scaled threshold
   would bake the register confound we are removing back into the rule.

Usage
-----
  python scripts/task_filter.py --audit                  # what each rule removes, by corpus
  python scripts/task_filter.py --build-lexicon          # refresh the echo lexicon
  python scripts/task_filter.py --self-test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REASONS = ("stimulus_echo", "recitation", "elicitation_frame", "monologue")

LEXICON_PATH = Path("data/lexicon/stimulus_echo.eng.json")
DEFAULT_SRC = [Path("data/processed_v2/train/eng"), Path("data/processed_v2/test/eng")]

MAX_UTTS = 5
MAX_TOKENS = 40
MIN_FILES = 3

_NUMWORD = (r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
            r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
            r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)")

# 4+ number words in a row, or 4+ bare digits in a row: counting, not talking.
_COUNTING = re.compile(rf"\b{_NUMWORD}(?:\s+{_NUMWORD}){{3,}}\b", re.I)
_DIGIT_RUN = re.compile(r"\b\d+(?:\s+\d+){3,}\b")
# 3+ single letters in a row: alphabet recitation. `a` and `i` are excluded because they
# are English words, which costs short runs that start with them ("a b c" matches only
# "b c") but avoids firing on every "a" in ordinary speech.
_ALPHABET = re.compile(r"(?:\b[b-hj-z]\b\s+){2,}\b[b-hj-z]\b", re.I)


def _is_alphabet_run(text: str) -> bool:
    """A run of single letters is recitation only if the letters DIFFER. Requiring 3+
    distinct letters keeps a stuttered or emphasised repetition ("b b b", "x x x x") out
    of the rule -- that is disfluency, not alphabet."""
    m = _ALPHABET.search(text)
    if not m:
        return False
    letters = re.findall(r"\b([b-hj-z])\b", m.group(0), re.I)
    return len(set(l.lower() for l in letters)) >= 3
# arithmetic read off a card
_ARITH = re.compile(r"\b(plus|minus|times|divided\s+by|equals)\b", re.I)

_ELICIT = re.compile(
    r"\b("
    r"(?:this|that|it) is called (?:a|an|the)?\b"
    r"|these are called\b|we(?:'re| are) gonna call (?:this|it|them|these)\b"
    r"|we call (?:this|it|them|these)\b"
    r"|can you say\b|say (?:it|that|this) (?:again|after me)\b|repeat after me\b"
    r"|(?:how do you |can you )?spell\b"
    r"|what (?:letter|number|sound) (?:is|comes)\b|what comes (?:after|next|before)\b"
    r"|read (?:it|this|that|the (?:next )?(?:page|passage|sentence|word|story|list))\b"
    r"|count (?:to|them|the|these|these ones)\b"
    r")", re.I)


# --------------------------------------------------------------------------- #
# stimulus-echo lexicon
# --------------------------------------------------------------------------- #
def norm(s: str) -> str:
    return " ".join(s.lower().split())


def build_echo_lexicon(src_dirs: list[Path] = None, min_files: int = MIN_FILES,
                       min_tokens: int = 4) -> dict:
    """Utterances that repeat verbatim across >= min_files transcripts of ONE corpus.

    Built over every processed bin on BOTH split sides: which strings are standardized
    stimulus text is a property of the corpora, not of a split, and computing it once over
    everything is what makes the filter byte-identical on the train and eval sides. It fits
    nothing predictive, so it carries no leakage."""
    src_dirs = src_dirs or DEFAULT_SRC
    files: dict[str, set] = defaultdict(set)
    corpora: dict[str, set] = defaultdict(set)
    n_rows = 0
    for d in src_dirs:
        for f in sorted(Path(d).glob("*.jsonl")):
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    n_rows += 1
                    if r["n_tokens"] < min_tokens:
                        continue
                    u = norm(r["utterance"])
                    files[u].add(r["file"])
                    corpora[u].add(r["corpus"])
    echo = {u: {"files": len(files[u]), "corpus": next(iter(corpora[u]))}
            for u in files
            if len(files[u]) >= min_files and len(corpora[u]) == 1}
    return {"_meta": {"src": [str(d) for d in src_dirs], "rows_scanned": n_rows,
                      "min_files": min_files, "min_tokens": min_tokens,
                      "rule": "verbatim in >=min_files transcripts of exactly ONE corpus",
                      "n_strings": len(echo)},
            "strings": echo}


def load_echo_lexicon(path: Path = LEXICON_PATH, rebuild: bool = False) -> set[str]:
    if rebuild or not path.exists():
        lex = build_echo_lexicon()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(lex, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[task_filter] built echo lexicon: {lex['_meta']['n_strings']} strings "
              f"-> {path}")
        return set(lex["strings"])
    return set(json.loads(path.read_text(encoding="utf-8"))["strings"])


# --------------------------------------------------------------------------- #
# classification
# --------------------------------------------------------------------------- #
def is_recitation(text: str) -> bool:
    t = norm(text)
    if _COUNTING.search(t) or _DIGIT_RUN.search(t) or _is_alphabet_run(t):
        return True
    return bool(_ARITH.search(t) and re.search(_NUMWORD + r"|\d", t, re.I))


def classify(slot: dict, echo: set[str], max_utts: int = MAX_UTTS,
             max_tokens: int = MAX_TOKENS) -> str | None:
    """Return the rule that disqualifies this slot, or None to keep it.

    Order matters only for reporting: the rules overlap (a read-aloud passage is often both
    an echo and a monologue) and the first match is the one attributed."""
    utts = slot.get("gold_utts") or [slot["gold"]]
    if any(norm(u) in echo for u in utts):
        return "stimulus_echo"
    if any(is_recitation(u) for u in utts):
        return "recitation"
    ctx = slot.get("context") or []
    prompt = ctx[-1]["text"] if ctx else ""
    if _ELICIT.search(prompt):
        return "elicitation_frame"
    if slot.get("gold_n_utts", 1) > max_utts or slot["gold_n_tokens"] > max_tokens:
        return "monologue"
    return None


def filter_slots(slots: list[dict], echo: set[str], max_utts: int = MAX_UTTS,
                 max_tokens: int = MAX_TOKENS) -> tuple[list[dict], Counter, dict]:
    """(kept, reason counter, per-corpus per-reason breakdown)."""
    kept: list[dict] = []
    why: Counter = Counter()
    by_corpus: dict = defaultdict(Counter)
    for s in slots:
        r = classify(s, echo, max_utts, max_tokens)
        if r is None:
            kept.append(s)
        else:
            why[r] += 1
            by_corpus[s.get("corpus", "?")][r] += 1
            by_corpus[s.get("corpus", "?")]["_total"] += 1
    return kept, why, by_corpus


def print_removal_report(before: int, why: Counter, by_corpus: dict, top: int = 12) -> None:
    removed = sum(why.values())
    print(f"\ntask/monologue filter: removed {removed:,} of {before:,} slots "
          f"({100 * removed / max(1, before):.1f}%)")
    for r in REASONS:
        if why[r]:
            print(f"  {r:<20}{why[r]:>8,}")
    rows = sorted(by_corpus.items(), key=lambda kv: -kv[1]["_total"])[:top]
    if rows:
        head = "".join(f"{r[:14]:>16}" for r in REASONS)
        print(f"\n  {'corpus':<22}{'removed':>9}{head}")
        for c, v in rows:
            cells = "".join(f"{v[r]:>16,}" for r in REASONS)
            print(f"  {c:<22}{v['_total']:>9,}{cells}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _self_test() -> None:
    echo = {"nineteen minus one equals eighteen", "he's tying his shoes"}
    cases = [
        ({"gold": "nineteen minus one equals eighteen", "gold_n_tokens": 5,
          "gold_n_utts": 1, "context": [{"role": "adult", "text": "okay"}]},
         "stimulus_echo"),
        ({"gold": "one two three four five six", "gold_n_tokens": 6, "gold_n_utts": 1,
          "context": [{"role": "adult", "text": "okay"}]}, "recitation"),
        ({"gold": "six times three equals eighteen", "gold_n_tokens": 5, "gold_n_utts": 1,
          "context": [{"role": "adult", "text": "mhm"}]}, "recitation"),
        ({"gold": "a b c d e f", "gold_n_tokens": 6, "gold_n_utts": 1,
          "context": [{"role": "adult", "text": "mhm"}]}, "recitation"),
        ({"gold": "skack", "gold_n_tokens": 1, "gold_n_utts": 1,
          "context": [{"role": "adult", "text": "this is called a skack can you say skack"}]},
         "elicitation_frame"),
        ({"gold": "and then we went " * 12, "gold_n_tokens": 48, "gold_n_utts": 1,
          "context": [{"role": "adult", "text": "and then what"}]}, "monologue"),
        ({"gold": "a b c d e", "gold_n_tokens": 5, "gold_n_utts": 7,
          "context": [{"role": "adult", "text": "and then what"}]}, "recitation"),
        # a stuttered single letter is disfluency, not alphabet recitation
        ({"gold": "x x x x", "gold_n_tokens": 4, "gold_n_utts": 1,
          "context": [{"role": "adult", "text": "what does it say"}]}, None),
        # kept: ordinary grounded conversation, deixis and all
        ({"gold": "a truck", "gold_n_tokens": 2, "gold_n_utts": 1,
          "context": [{"role": "adult", "text": "what's this"}]}, None),
        ({"gold": "i don't know what that is", "gold_n_tokens": 6, "gold_n_utts": 1,
          "context": [{"role": "adult", "text": "what about this one"}]}, None),
        ({"gold": "we played tag and then Sam fell down", "gold_n_tokens": 8,
          "gold_n_utts": 2, "context": [{"role": "adult", "text": "what did you do"}]}, None),
    ]
    bad = 0
    for slot, want in cases:
        got = classify(slot, echo)
        ok = got == want
        bad += not ok
        print(f"  {'ok ' if ok else 'FAIL'} want={str(want):<18} got={str(got):<18} "
              f"gold={slot['gold'][:40]!r}")
    if bad:
        sys.exit(f"self-test FAILED ({bad} cases)")
    print("self-test OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build-lexicon", action="store_true",
                    help="(re)build data/lexicon/stimulus_echo.eng.json and exit")
    ap.add_argument("--audit", action="store_true",
                    help="report what each rule would remove from the built SFT corpus")
    ap.add_argument("--sft-dir", default="data/train_sft/sft/eng")
    ap.add_argument("--max-utts", type=int, default=MAX_UTTS)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return
    if args.build_lexicon:
        lex = build_echo_lexicon()
        LEXICON_PATH.parent.mkdir(parents=True, exist_ok=True)
        LEXICON_PATH.write_text(json.dumps(lex, ensure_ascii=False, indent=1),
                                encoding="utf-8")
        m = lex["_meta"]
        print(f"scanned {m['rows_scanned']:,} utterances -> {m['n_strings']:,} stimulus "
              f"strings ({m['rule']})")
        top = sorted(lex["strings"].items(), key=lambda kv: -kv[1]["files"])[:12]
        for u, v in top:
            print(f"  {v['files']:>3} files  {v['corpus']:<12} {u[:70]}")
        print(f"wrote -> {LEXICON_PATH}")
        return
    if args.audit:
        echo = load_echo_lexicon()
        print(f"echo lexicon: {len(echo):,} strings")
        allslots = []
        for f in sorted(Path(args.sft_dir).glob("*.jsonl")):
            allslots += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()
                         if l.strip()]
        kept, why, by_corpus = filter_slots(allslots, echo, args.max_utts, args.max_tokens)
        print_removal_report(len(allslots), why, by_corpus, top=15)
        print(f"\nkept {len(kept):,} slots")
        return
    ap.error("pick one of --build-lexicon / --audit / --self-test")


if __name__ == "__main__":
    main()
