#!/usr/bin/env python3
"""Harvest the conversation openings: real CHILDES conversation that ends right before a child turn.

Each slot holds up to --context-turns real turns (adults, other children and the child's own earlier
turns) and the real child's next turn as `gold`; the model under test generates only that turn, and
every generated turn is paired with the real child's turn from the same slot. Turns have three roles
(`child` / `peer` / `adult`), both children of a peer dyad are harvested as targets, each turn carries
its activity tag (activity_tag.py), and task / monologue turns are dropped (task_filter.py), as on the
training side. Files are kept only if they are conversation by typically developing children.

The released openings (data/seeds/replay_contexts_v2test.pointers.json) were harvested from the eight
test corpora with

  python scripts/harvest_replay.py --raw-dir data/raw data/raw/train \
      --corpus Bliss Evans Fletcher Garvey Gleason HSLLD Warren Wells --per-bin 500 --per-file 3 \
      --out data/seeds/replay_contexts_v2test.json

and turned into text-free pointers with rebuild_slots.py --make-pointers. The sample is seeded and
taken in file order, walking --raw-dir in the order given, so it depends on which root each corpus
sits in (check_raw.py).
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
# child); `adult` is everyone else.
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
    ap.add_argument("--raw-dir", nargs="+", default=["data/raw", "data/raw/train"],
                    help="raw CHAT roots (holding <lang>/<Corpus>/...), walked in this order")
    ap.add_argument("--corpus", nargs="+", default=None,
                    help="restrict to these corpora (default: all conversational)")
    ap.add_argument("--per-bin", type=int, default=500, help="slots sampled per (lang, bin)")
    ap.add_argument("--per-file", type=int, default=3, help="max slots kept per file and target child")
    ap.add_argument("--context-turns", type=int, default=8, help="max real turns of gold context per slot")
    ap.add_argument("--min-context", type=int, default=2, help="min context turns for a usable slot")
    ap.add_argument("--out", default="data/seeds/replay_contexts_v2test.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    # the same task / monologue filter as the training side (scripts/task_filter.py)
    echo = load_echo_lexicon()
    n_pre = 0
    why_all: Counter = Counter()
    by_corpus_all: dict = defaultdict(Counter)
    out: dict = {}
    for lang in ["eng"]:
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
            if not is_conversational(corpus, str(path)):
                continue
            if is_clinical_atypical(corpus, str(path)):
                continue
            # One pass per target child: in the peer dyads (Garvey, Evans) both speakers are
            # @ID Target_Child with their own recorded ages.
            targets = target_children(str(path)) or [CHILD_SPEAKER_CODE]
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
        if n_pre:
            print_removal_report(n_pre, why_all, by_corpus_all)

    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote -> {op}")


if __name__ == "__main__":
    main()
