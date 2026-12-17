#!/usr/bin/env python3
"""CHAT primitives + the ONE turn-merge implementation.

A leaf module: it imports nothing from the rest of the pipeline, so both
`extract_childes` (which builds the band files) and `harvest_replay` (which builds the
replay/SFT slots) can depend on it without a cycle. That matters because the merge rule
"consecutive same-ROLE utterances are one turn" now has to be identical on both paths --
the band files and the replay slots are the same speech divided two ways
(docs/data/mlu.md 1.5), and a second copy of the rule would drift.

`extract_childes` re-exports AGE_BINS / CHILD_SPEAKER / age_bin / corpus_for / _token_word
so every existing `from extract_childes import ...` keeps working.
"""
from __future__ import annotations

from pathlib import Path

import pylangacq

# [lo, hi) in months. 2;0 = 24, 5;0 = 60, 13;0 = 156.
AGE_BINS: list[tuple[str, int, int]] = [
    ("2-3", 24, 48),
    ("4", 48, 60),
    ("5-6", 60, 84),
    ("7-8", 84, 108),
    ("9-10", 108, 132),
    ("11-12", 132, 156),
]

CHILD_SPEAKER = "CHI"


def age_bin(age_months: int | None) -> str | None:
    if age_months is None:
        return None
    for label, lo, hi in AGE_BINS:
        if lo <= age_months < hi:
            return label
    return None


def _token_word(tok) -> str | None:
    """pylangacq Token exposes the surface form as .word in recent versions."""
    word = getattr(tok, "word", None)
    if word is None:
        return None
    word = word.strip()
    if not word:
        return None
    # Drop CHAT placeholders, bare punctuation, and surviving terminator codes.
    # (CHILDES MLU/vocab conventions exclude utterance terminators.)
    if word in {"xxx", "yyy", "www", "0", ".", "?", "!", ",", ";", ":"}:
        return None
    # CHAT terminator/linker codes that pylangacq passes through as tokens:
    # +/.  +//.  +/?  +"/.  +".  +...  +..?  +!?  +^  +<  etc.
    if word.startswith("+") or word.startswith("&"):
        return None
    return word


def corpus_for(path: Path, lang_root: Path) -> str:
    """Corpus = top-level directory under data/raw/{lang}/, even if files are nested
    deeper (HSLLD/HV1/MT/foo.cha -> "HSLLD"). Falls back to the immediate parent."""
    try:
        rel = path.relative_to(lang_root)
        return rel.parts[0] if len(rel.parts) > 1 else path.parent.name
    except ValueError:
        return path.parent.name


def merge_turns(utterances, classify_role, labels=None) -> list[dict]:
    """Group an utterance stream into TURNS: consecutive utterances of the same role are
    one turn.

    `classify_role(participant_code) -> str` decides the role; callers pass either the
    two-valued child/adult split or the three-valued child/peer/adult one
    (`child_identity.classify_speaker`). Merging only across an IDENTICAL role is what
    keeps an adult turn and a peer turn separate when they are adjacent.

    Each turn carries `utts` (the constituent utterance strings, so the utterance grain
    stays recoverable) and `tokens_per_utt` alongside the joined `text`.

    `labels` (optional) is a per-utterance annotation parallel to `utterances` -- currently
    the (activity, source) pair from `activity_tag.utterance_activities`. A turn takes the
    label of its FIRST utterance and records how many of its utterances disagree, so a turn
    that straddles an activity boundary is visible instead of silently mixed. Callers that
    pass nothing get exactly the pre-2026-09-10 turns."""
    turns: list[dict] = []
    for i, utt in enumerate(utterances):
        tokens = [w for w in (_token_word(t) for t in (utt.tokens or [])) if w]
        if not tokens:
            continue
        role = classify_role(utt.participant)
        text = " ".join(tokens)
        lab = labels[i] if labels is not None and i < len(labels) else None
        if turns and turns[-1]["role"] == role:
            turns[-1]["text"] += " " + text
            turns[-1]["n_utts"] += 1
            turns[-1]["utts"].append(text)
            turns[-1]["tokens_per_utt"].append(tokens)
            turns[-1]["speakers"].add(utt.participant)
            if lab is not None and lab[0] != turns[-1].get("activity"):
                turns[-1]["activity_mixed"] = turns[-1].get("activity_mixed", 0) + 1
        else:
            t = {"role": role, "text": text, "n_utts": 1, "utts": [text],
                 "tokens_per_utt": [tokens], "speakers": {utt.participant}}
            if lab is not None:
                t["activity"], t["activity_source"] = lab
            turns.append(t)
    return turns


def read_chat(path: Path):
    """pylangacq reader, or None with a printed reason (a handful of CHAT files carry
    form-marker codes pylangacq refuses)."""
    try:
        return pylangacq.read_chat(str(path))
    except Exception as e:  # noqa: BLE001
        print(f"[skip] {path}: {e}")
        return None
