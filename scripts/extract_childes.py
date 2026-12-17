"""Extract child utterances from CHILDES CHAT files, binned by age.

Reads .cha transcripts from data/raw/{lang}/, filters to the target child's
own utterances (the *CHI: tier), reads age (in months) from each file's
header, and writes one JSONL per (language, age_bin) plus an aggregate
stats.json for quick distributional sanity checks.

This is intentionally a thin pipeline. Morpheme-level MLU, CHAT-code
cleanup beyond pylangacq defaults, and corpus-specific quirks are out of
scope for v1.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import pylangacq

import child_identity
from child_identity import resolve_child_uid, is_clinical_atypical, is_conversational, is_excluded_path  # real-child grouping + TD-only + register filter
from task_filter import MAX_TOKENS, MAX_UTTS, classify, load_echo_lexicon


# CHAT primitives and the turn merge live in chat_io (a leaf module) so that this file
# and harvest_replay.py share ONE implementation. Re-exported here because much of the
# repo does `from extract_childes import age_bin, corpus_for, _token_word, CHILD_SPEAKER`.
from chat_io import (  # noqa: E402,F401
    AGE_BINS,
    CHILD_SPEAKER,
    _token_word,
    age_bin,
    corpus_for,
    merge_turns,
    read_chat,
)


def extract_file(path: Path, language: str, lang_root: Path,
                 task_filter: tuple | None = None) -> tuple[list[dict], Counter]:
    """One .cha file -> the target child's utterance rows.

    Rows stay at the UTTERANCE grain (one `*CHI:` line = one row) because that is the
    grain the published MLU norms use and the grain Mode A/B score against
    (docs/data/mlu.md 1.5). But the task/monologue rules need turn context -- three of the
    four look at the prompting turn or at the merge -- so when `task_filter` is given the
    file is first grouped into TURNS, each child turn is classified, and only the
    constituent utterances of SURVIVING turns are emitted. Same rules, same lexicon and
    the same code path as the replay/SFT side, applied one grain up.
    """
    reader = read_chat(path)
    if reader is None:
        return [], Counter()

    # CHAT.ages() returns a list of Age objects, one per loaded file.
    ages = reader.ages()
    age_obj = ages[0] if ages else None
    age_months = int(age_obj.in_months()) if age_obj is not None else None
    bin_label = age_bin(age_months)
    if bin_label is None:
        return [], Counter()

    corpus = corpus_for(path, lang_root)
    child_id = path.stem
    # Real-child id: same child spans many files in longitudinal corpora, so the
    # filename stem over-counts children. child_uid groups by the real child where
    # the CHAT header allows it (archive/docs_exp1-6/eval_modes_and_results.md §0.2.1). child_id is
    # kept for provenance.
    child_uid = resolve_child_uid(str(path), corpus, child_id)
    meta = {"age_months": age_months, "age_bin": bin_label, "language": language,
            "corpus": corpus, "file": str(path), "child_id": child_id,
            "child_uid": child_uid}

    turns = merge_turns(reader.utterances(),
                        lambda code: "child" if code == CHILD_SPEAKER else "adult")
    rows: list[dict] = []
    dropped: Counter = Counter()
    for i, t in enumerate(turns):
        if t["role"] != "child":
            continue
        if task_filter is not None:
            classify, echo, max_utts, max_tokens = task_filter
            prev = turns[i - 1] if i else None
            reason = classify(
                {"gold": t["text"], "gold_utts": t["utts"], "gold_n_utts": t["n_utts"],
                 "gold_n_tokens": len(t["text"].split()),
                 # only the immediately preceding non-child turn matters to the rules;
                 # unlike a replay slot this needs no minimum context, so a child turn
                 # that opens a file is still eligible
                 "context": [prev] if prev is not None and prev["role"] != "child" else []},
                echo, max_utts, max_tokens)
            if reason is not None:
                dropped[reason] += 1
                dropped["_utts"] += t["n_utts"]
                continue
        for tokens in t["tokens_per_utt"]:
            rows.append({"utterance": " ".join(tokens), "tokens": tokens,
                         "n_tokens": len(tokens), "speaker": CHILD_SPEAKER, **meta})
    return rows, dropped


def walk_corpus(
    root: Path, language: str, include_clinical: bool = False, register: str = "all",
    task_filter: tuple | None = None
) -> list[dict]:
    skipped_corpora: dict[str, str] = {}
    skipped_paths = defaultdict(int)
    files = sorted(root.rglob("*.cha"))
    # TD-only by default: drop clinical/atypical subgroups (Gillam SLI, POLER epilepsy)
    # so they don't add disorder-driven noise to the developmental norms.
    # register="conversation": additionally drop narrative/expository/literacy files
    # (whole-corpus for Gillam/POLER/Nippold; activity-level for HSLLD) -- see child_identity.
    dropped: dict[str, int] = defaultdict(int)
    dropped_reg: dict[str, int] = defaultdict(int)
    kept: list[Path] = []
    for f in files:
        corp = corpus_for(f, root)
        if corp in child_identity.UNUSABLE_CORPORA and not include_clinical:
            skipped_corpora[corp] = child_identity.UNUSABLE_CORPORA[corp]
            continue
        if is_excluded_path(corp, str(f)):
            skipped_paths[corp] += 1
            continue
        if not include_clinical and is_clinical_atypical(corp, str(f)):
            dropped[corp] += 1
            continue
        if register == "conversation" and not is_conversational(corp, str(f)):
            dropped_reg[corp] += 1
            continue
        kept.append(f)
    if dropped:
        detail = ", ".join(f"{c}:{n}" for c, n in sorted(dropped.items()))
        print(f"[{language}] TD-only filter: dropped {sum(dropped.values())} clinical files ({detail})")
    if dropped_reg:
        detail = ", ".join(f"{c}:{n}" for c, n in sorted(dropped_reg.items()))
        print(f"[{language}] conversation-only filter: dropped {sum(dropped_reg.values())} narrative/literacy files ({detail})")
    print(f"[{language}] {len(kept)} .cha files under {root} (of {len(files)})")
    rows: list[dict] = []
    tf_dropped: Counter = Counter()
    for f in kept:
        got, dropped = extract_file(f, language, root, task_filter)
        rows.extend(got)
        tf_dropped.update(dropped)
    if task_filter is not None:
        n_turns = sum(v for k, v in tf_dropped.items() if not k.startswith("_"))
        print(f"[{language}] task/monologue filter: dropped {n_turns:,} child TURNS "
              f"({tf_dropped['_utts']:,} utterances) -- "
              + ", ".join(f"{k}:{v:,}" for k, v in sorted(tf_dropped.items())
                          if not k.startswith("_")))
    if skipped_corpora or skipped_paths:
        print("  data-quality exclusions (scripts/audit_corpus_layout.py, docs/data/sources.md):")
        for c, why in sorted(skipped_corpora.items()):
            print(f"    [{c}] WHOLE CORPUS skipped -- {why}")
        for c, n in sorted(skipped_paths.items()):
            print(f"    [{c}] {n} files skipped (diary / unchecked-ASR subtree)")
    return rows


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def compute_stats(rows: list[dict]) -> list[dict]:
    by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by[(r["language"], r["age_bin"])].append(r)

    bin_order = {label: i for i, (label, _, _) in enumerate(AGE_BINS)}
    out: list[dict] = []
    for (lang, bin_label), group in sorted(
        by.items(), key=lambda kv: (kv[0][0], bin_order.get(kv[0][1], 99))
    ):
        token_counts = [r["n_tokens"] for r in group]
        all_tokens = [tok.lower() for r in group for tok in r["tokens"]]
        children = {r.get("child_uid", r["child_id"]) for r in group}
        out.append(
            {
                "language": lang,
                "age_bin": bin_label,
                "n_utterances": len(group),
                "n_children": len(children),
                "mean_utterance_length": round(mean(token_counts), 2) if token_counts else 0.0,
                "vocab_size": len(set(all_tokens)),
                "total_tokens": len(all_tokens),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Root with one subdir per language (e.g. data/raw/eng, data/raw/kor).",
    )
    ap.add_argument(
        "--out-dir",
        default="data/processed",
        help="Output directory for JSONL and stats.json.",
    )
    ap.add_argument(
        "--languages",
        nargs="+",
        default=["eng", "kor"],
        help="Subdirectory names under --raw-dir to process.",
    )
    ap.add_argument(
        "--include-clinical",
        action="store_true",
        help="Keep clinical/atypical subgroups (Gillam SLI, POLER epilepsy). "
        "DEFAULT is TD-only: these are excluded so disorder-driven speech does not "
        "bias the developmental norms (see child_identity.is_clinical_atypical).",
    )
    ap.add_argument(
        "--register",
        choices=["all", "conversation"],
        default="conversation",
        help="conversation (DEFAULT): keep only spontaneous conversation, dropping "
        "narrative/expository/literacy (Gillam/POLER/Nippold wholesale; HSLLD by "
        "activity), and drop the 11-12 bin (conversational school-age too sparse to "
        "norm). all: every register (the pre-2026-06-09 behavior; archived norms in "
        "data/processed_allreg). See child_identity.is_conversational.",
    )
    ap.add_argument(
        "--keep-task-turns",
        action="store_true",
        help="Do NOT drop task-solving and monologue child turns. Default (since the "
        "2026-09-08 v3 promotion) is to drop them via scripts/task_filter.py: stimulus "
        "echo / counting-alphabet-arithmetic recitation / naming-elicitation responses / "
        "monologue. Measured, they were 35-39%% of the school-age band utterances and "
        "worth 0.23-0.28 words of band inflation. Pass this to reproduce the frozen "
        "data/processed_v1 extraction. NOTE only `monologue` is language-agnostic -- the "
        "other three rules are English-only, so on Korean this filter is monologue-only. "
        "See docs/data/filtering.md.",
    )
    ap.add_argument("--monologue-max-utts", type=int, default=MAX_UTTS)
    ap.add_argument("--monologue-max-tokens", type=int, default=MAX_TOKENS)
    args = ap.parse_args()

    task_filter = None
    if not args.keep_task_turns:
        # NOTE the lexicon must be built from an UNFILTERED extraction. Rebuilding it
        # from filtered output would shrink it on every pass (the strings it removes are
        # exactly the repeats it was counting), so `--build-lexicon` is a one-time step
        # against data/processed_v2 and the committed file is the reference.
        task_filter = (classify, load_echo_lexicon(),
                       args.monologue_max_utts, args.monologue_max_tokens)

    # Conversation-only school-age (11-12) collapses to ~320 utts -> not normable; drop it.
    drop_bins = {"11-12"} if args.register == "conversation" else set()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    all_rows: list[dict] = []
    for lang in args.languages:
        lang_dir = raw_dir / lang
        if not lang_dir.exists():
            print(f"[warn] {lang_dir} does not exist, skipping")
            continue
        rows = walk_corpus(
            lang_dir, lang, include_clinical=args.include_clinical,
            register=args.register, task_filter=task_filter
        )
        if drop_bins:
            rows = [r for r in rows if r["age_bin"] not in drop_bins]
        all_rows.extend(rows)

        by_bin: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_bin[r["age_bin"]].append(r)
        for label, _, _ in AGE_BINS:
            if label in drop_bins:
                continue
            bin_rows = by_bin.get(label, [])
            if not bin_rows:
                continue
            out_path = out_dir / lang / f"{label}.jsonl"
            write_jsonl(bin_rows, out_path)
            print(f"[{lang}/{label}] {len(bin_rows):>7} utterances -> {out_path}")

    stats = compute_stats(all_rows)
    stats_path = out_dir / "stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\nStats -> {stats_path}")
    for s in stats:
        print(
            f"  {s['language']}/{s['age_bin']:>5}: "
            f"{s['n_utterances']:>7} utts | "
            f"{s['n_children']:>4} kids | "
            f"MLU(words)={s['mean_utterance_length']:>5} | "
            f"vocab={s['vocab_size']:>6}"
        )


if __name__ == "__main__":
    main()
