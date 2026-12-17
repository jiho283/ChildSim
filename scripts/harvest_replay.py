#!/usr/bin/env python3
"""Harvest REPLAY contexts from CHILDES — real conversation prefixes that end right
before a child turn.

`generate.py --task replay` drops the LLM-under-test into exactly that child slot:
the gold history (real adult turns + the real child's own earlier turns) is the
input, and the model generates only the next child turn. Each generated turn is
PAIRED with the real child's utterance from the same slot.

Why this protocol exists (vs the free-running scripted interviewer):
  + register-perfect — the elicitation context IS the norming corpus (real,
    contingent adult follow-ups; no scripted-seed register gap);
  + paired comparison — every generated turn has the real child's answer in the
    same context (matched-pair stats instead of marginal band-vs-band);
  + no self-history contamination — slots are independent, so the model's own
    outputs never distort the dialogue.
  − construct shift — the real child's earlier turns in context are in-context
    style demonstrations, so replay measures *imitation with context*, not the
    model's *prior* developmental model (that is free-run's job; the replay-vs-
    free-run gap is itself a diagnostic);
  − contamination risk — CHILDES is public; the model may have memorized the
    transcript and recall the true continuation (replay_score.py reports a
    gold-overlap metric to flag this).

Defaults match the production dataset filters: conversation-only + TD-only.

Usage:
  python scripts/harvest_replay.py --per-bin 150                 # all eng corpora
  python scripts/harvest_replay.py --corpus Gleason --per-bin 20 # quick/test
  -> data/seeds/replay_contexts.json

Turn roles are three-valued as of 2026-09-03 (`child` / `peer` / `adult`) and both halves
of a peer dyad are harvested as gold. `--single-target` restores the old *CHI-only pass.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from child_identity import (  # noqa: E402
    CHILD_SPEAKER_CODE,
    classify_speaker,
    declared_bin,
    is_clinical_atypical,
    is_conversational,
    partner_child_uid,
    resolve_child_uid,
    speaker_ages,
    speaker_roles,
    target_children,
)
import activity_tag  # noqa: E402
from chat_io import CHILD_SPEAKER, age_bin, corpus_for, merge_turns, read_chat  # noqa: E402
from task_filter import filter_slots, load_echo_lexicon, print_removal_report  # noqa: E402

# Turn roles. `child` is the target whose next turn gets generated; `peer` is any OTHER
# child in the room (sibling, playmate, or -- in the peer dyads -- a second target
# child); `adult` is everyone else. Before the split existed, `peer` was folded into
# `adult`, which on the v2 TEST side mislabelled 10-19% of the interlocutor channel's
# tokens (docs/data/sft_corpus.md 6).
PROMPT_ROLES = ("adult", "peer")


def file_turns(path: Path, lang_root: Path, target: str = CHILD_SPEAKER,
               corpus: str | None = None) -> tuple[list[dict], dict] | None:
    """Read one .cha file into merged speaker TURNS, relative to ONE target child.

    Turns carry a three-valued `role` (see PROMPT_ROLES above) and merge only across an
    identical role, so an adult turn and a peer turn stay separate even when adjacent.
    `target` selects whose next utterance is the gold: in the peer dyads the same file is
    read once per target child, and the OTHER target child then appears as a `peer`.

    Age comes from the target's own @ID line -- in Garvey the partner's age is recorded
    (ANN 4;00 beside CHI 3;06), so a partner slot is binned on the partner's age, not the
    file's. For `CHI` the pylangacq value is preferred so existing slots are unchanged.

    Each turn also carries the ACTIVITY the recorder was running at that point
    (`activity_tag`): mealtime / play / interview / language_test / ... read from the
    transcript's own `@G` / `@Situation` / HSLLD path code. It is per-turn because the
    activity changes mid-file, and it becomes a conditioning line in the child's system
    prompt, so a mealtime turn and a test turn are not trained as the same register.

    `corpus` overrides the path-derived corpus name (for callers that already know it and
    are not walking a raw root).

    Returns (turns, meta) or None if the target has no usable age or never speaks."""
    reader = read_chat(path)
    if reader is None:
        return None
    roles = speaker_roles(str(path))
    ages = speaker_ages(str(path))
    age_months = None
    if target == CHILD_SPEAKER_CODE:
        got = reader.ages()
        age_obj = got[0] if got else None
        age_months = int(age_obj.in_months()) if age_obj is not None else None
    if age_months is None:
        age_months = ages.get(target)
    bin_label = age_bin(age_months)
    age_source = "id_age"
    if bin_label is None:
        # a corpus that records a grade rather than a birthday (TalkMoves); the bin is
        # declared by the path and every slot carries age_source="grade" so it can never be
        # mistaken for a measured age downstream
        bin_label = declared_bin(corpus or corpus_for(path, lang_root), str(path))
        age_source = "grade"
    if bin_label is None:
        return None

    corpus = corpus or corpus_for(path, lang_root)
    utts = list(reader.utterances())
    # per-utterance activity, or the file-level tag when the streams cannot be aligned
    acts = activity_tag.utterance_activities(path, corpus, utts)
    if acts is None:
        acts = [activity_tag.file_activity(path, corpus)] * len(utts)
    turns = merge_turns(utts, lambda code: classify_speaker(code, target, roles), acts)
    if not any(t["role"] == "child" for t in turns):
        return None
    uid = (resolve_child_uid(str(path), corpus, path.stem)
           if target == CHILD_SPEAKER_CODE
           else partner_child_uid(str(path), corpus, path.stem, target))
    meta = {"file": str(path), "corpus": corpus, "age_months": age_months,
            "age_bin": bin_label, "age_source": age_source,
            "target_speaker": target, "child_uid": uid}
    return turns, meta


def slots_from_turns(turns: list[dict], meta: dict, lang: str,
                     context_turns: int, min_context: int) -> list[dict]:
    """One slot per child turn with enough real context before it. The context always
    starts with an adult turn (LLM message lists must open with a user turn) and, by
    the same-side merge above, always *ends* with the adult turn that prompted the
    child — the model answers exactly where the real child answered."""
    slots = []
    for i, t in enumerate(turns):
        if t["role"] != "child":
            continue
        ctx = turns[max(0, i - context_turns):i]
        while ctx and ctx[0]["role"] == "child":
            ctx = ctx[1:]                      # message lists must open on a non-target turn
        if len(ctx) < min_context or not ctx or ctx[-1]["role"] not in PROMPT_ROLES:
            continue
        slots.append({
            "slot_id": f"{Path(meta['file']).stem}:{meta.get('target_speaker', 'CHI')}:{i}",
            "language": lang, **meta,
            "context": [{k: v for k, v in t.items()
                         if k not in ("utts", "tokens_per_utt", "speakers",
                                      "activity", "activity_source", "activity_mixed")}
                        for t in ctx],
            # what was being recorded when this turn was said (activity_tag.py). The
            # register is a second conditioning axis beside age: the same HSLLD children
            # run MLU 3.72 at a meal and 2.98 on the magnet task, and TRAIN/TEST differ far
            # more in activity mix than in age.
            "activity": t.get("activity", "unknown"),
            "activity_source": t.get("activity_source", "unknown"),
            # who prompted this turn: a child answering a peer is in a different register
            # from the same child answering an adult, and the two used to be indistinguishable
            "prompt_role": ctx[-1]["role"],
            "peer_turns": sum(1 for t in ctx if t["role"] == "peer"),
            "peer_tokens": sum(len(t["text"].split()) for t in ctx if t["role"] == "peer"),
            "gold": t["text"],
            "gold_n_tokens": len(t["text"].split()),
            # how many CHAT utterances the merge packed into this one turn: >1 is the
            # interview-register signature (one question -> a multi-utterance answer),
            # and it is what makes a turn-grain target diverge from a per-utterance band.
            "gold_n_utts": t.get("n_utts", 1),
            # the constituent CHAT utterances the merge joined. Keeping them makes the
            # utterance grain recoverable from a slot (so MLU is computable without going
            # back to the .cha) and lets a stimulus lexicon be matched per utterance
            # instead of against a concatenation.
            "gold_utts": list(t.get("utts", [t["text"]])),
        })
    return slots


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", nargs="+", default=["data/raw"],
                    help="raw CHAT roots. The v2 corpus sides span BOTH data/raw and "
                         "data/raw/train, so a v2-consistent harvest needs both")
    ap.add_argument("--languages", nargs="+", default=["eng"])
    ap.add_argument("--corpus", nargs="+", default=None,
                    help="restrict to these corpora (default: all conversational)")
    ap.add_argument("--per-bin", type=int, default=150, help="slots sampled per (lang, bin)")
    ap.add_argument("--per-file", type=int, default=3, help="max slots kept per file (anti-dominance)")
    ap.add_argument("--context-turns", type=int, default=8, help="max real turns of gold context per slot")
    ap.add_argument("--min-context", type=int, default=2, help="min context turns for a usable slot")
    ap.add_argument("--keep-task-turns", action="store_true",
                    help="do NOT drop task-solving / monologue turns (see "
                         "scripts/task_filter.py). Default drops them, matching the SFT side")
    ap.add_argument("--single-target", action="store_true",
                    help="read only *CHI, ignoring a second @ID Target_Child. Reproduces "
                         "the pre-2026-09-03 behaviour; halves the peer corpora")
    ap.add_argument("--include-clinical", action="store_true",
                    help="keep SLI/epilepsy files (default: TD-only, matching production)")
    ap.add_argument("--register", default="conversation", choices=["conversation", "all"],
                    help="default conversation-only, matching the production dataset")
    ap.add_argument("--out", default="data/seeds/replay_contexts.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    # Same filter as the SFT side, byte-identical rules -- otherwise the training target
    # and the eval target are drawn from different populations (scripts/task_filter.py).
    echo = None if args.keep_task_turns else load_echo_lexicon()
    n_pre = 0
    why_all: Counter = Counter()
    by_corpus_all: dict = defaultdict(Counter)
    out: dict = {}
    for lang in args.languages:
        pool: dict[str, list[dict]] = defaultdict(list)
        n_files = 0
        seen: set[str] = set()
        paths: list[tuple[Path, Path]] = []
        for raw in args.raw_dir:
            lr = Path(raw) / lang
            if not lr.is_dir():
                print(f"[warn] no such raw root: {lr}")
                continue
            paths += [(p, lr) for p in sorted(lr.rglob("*.cha"))]
        for path, lang_root in paths:
            corpus = corpus_for(path, lang_root)
            dedup = f"{corpus}/{path.relative_to(lang_root)}"
            if dedup in seen:      # same corpus unpacked under two roots
                continue
            seen.add(dedup)
            if args.corpus and corpus not in args.corpus:
                continue
            if args.register == "conversation" and not is_conversational(corpus, str(path)):
                continue
            if not args.include_clinical and is_clinical_atypical(corpus, str(path)):
                continue
            # One pass per target child. In the peer dyads (Garvey 45 files, Evans 22)
            # BOTH speakers are @ID Target_Child with their own recorded ages, so reading
            # only *CHI discards half the corpus -- and the scarcest register we have.
            targets = ([CHILD_SPEAKER_CODE] if args.single_target
                       else (target_children(str(path)) or [CHILD_SPEAKER_CODE]))
            used = False
            for target in targets:
                ft = file_turns(path, lang_root, target)
                if ft is None:
                    continue
                turns, meta = ft
                slots = slots_from_turns(turns, meta, lang,
                                         args.context_turns, args.min_context)
                if not slots:
                    continue
                if echo is not None:
                    n_pre += len(slots)
                    slots, why, by_c = filter_slots(slots, echo)
                    why_all.update(why)
                    for c, v in by_c.items():
                        by_corpus_all[c].update(v)
                    if not slots:
                        continue
                rng.shuffle(slots)
                # per_file caps per (file, target), i.e. per child, which is the
                # anti-dominance unit that matters
                pool[meta["age_bin"]].extend(slots[:args.per_file])
                used = True
            if used:
                n_files += 1
        out[lang] = {}
        for b, slots in sorted(pool.items()):
            rng.shuffle(slots)
            out[lang][b] = slots[:args.per_bin]
            kept = out[lang][b]
            kids = len({s["child_uid"] for s in kept})
            peer_prompted = sum(1 for s in kept if s["prompt_role"] == "peer")
            partner = sum(1 for s in kept if s.get("target_speaker") != CHILD_SPEAKER_CODE)
            print(f"  {lang}/{b}: {len(kept)} slots (pool {len(slots)}, {kids} children"
                  f", {peer_prompted} peer-prompted, {partner} from a non-CHI target child)")
        print(f"[{lang}] {n_files} files used from {len(paths)} candidates")
        if echo is not None and n_pre:
            print_removal_report(n_pre, why_all, by_corpus_all)

    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote -> {op}")
    print(f"\nnext:  python scripts/generate.py --task replay --backend mock --bin 5-6 "
          f"--replay-contexts {op}")


if __name__ == "__main__":
    main()
