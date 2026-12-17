"""Extract the target child's utterances from CHILDES CHAT files, binned by age.

Reads the .cha transcripts under <raw-dir>/eng/, keeps the *CHI: tier, reads the age (months) from
each file's header and writes one JSONL per age bin plus stats.json (utterances, children, mean
length and vocabulary per bin). Files are kept only if they are conversation by typically
developing children outside the diary / unchecked-ASR subtrees (child_identity); ages 11-12 are
dropped. Child turns that are a task or a monologue (task_filter.py) are dropped unless
--keep-task-turns is given; that unfiltered extraction is what the stimulus-echo lexicon is built
from.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import child_identity
from chat_io import AGE_BINS, CHILD_SPEAKER, age_bin, corpus_for, merge_turns, read_chat
from child_identity import resolve_child_uid, is_clinical_atypical, is_conversational, is_excluded_path
from task_filter import MAX_TOKENS, MAX_UTTS, classify, load_echo_lexicon

LANG = "eng"
DROP_BINS = {"11-12"}  # too little conversation left at 11-12


def extract_file(path: Path, language: str, lang_root: Path,
                 task_filter: tuple | None = None) -> tuple[list[dict], Counter]:
    """One .cha file -> the target child's utterance rows (one `*CHI:` line = one row).

    The task/monologue rules need turn context, so when `task_filter` is given the file is
    first grouped into turns, each child turn is classified, and only the utterances of the
    turns that survive are emitted (the same rules and lexicon as the slot side).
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
    # child_uid groups the files of one real child (longitudinal corpora); child_id is the stem.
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


def walk_corpus(root: Path, language: str, task_filter: tuple | None = None) -> list[dict]:
    skipped_corpora: dict[str, str] = {}
    skipped_paths = defaultdict(int)
    files = sorted(root.rglob("*.cha"))
    # Typically developing children only (clinical subgroups dropped), and conversation only:
    # narrative/expository corpora and HSLLD's non-conversational activities are dropped
    # (child_identity).
    dropped: dict[str, int] = defaultdict(int)
    dropped_reg: dict[str, int] = defaultdict(int)
    kept: list[Path] = []
    for f in files:
        corp = corpus_for(f, root)
        if corp in child_identity.UNUSABLE_CORPORA:
            skipped_corpora[corp] = child_identity.UNUSABLE_CORPORA[corp]
            continue
        if is_excluded_path(corp, str(f)):
            skipped_paths[corp] += 1
            continue
        if is_clinical_atypical(corp, str(f)):
            dropped[corp] += 1
            continue
        if not is_conversational(corp, str(f)):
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
        print("  data-quality exclusions (child_identity):")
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
    ap.add_argument("--raw-dir", default="data/raw", help="root holding eng/<Corpus>/...")
    ap.add_argument("--out-dir", default="data/processed", help="output directory for JSONL and stats.json")
    ap.add_argument("--keep-task-turns", action="store_true",
                    help="do not drop task and monologue child turns (scripts/task_filter.py); used for "
                         "the unfiltered extraction the stimulus-echo lexicon is built from")
    ap.add_argument("--monologue-max-utts", type=int, default=MAX_UTTS)
    ap.add_argument("--monologue-max-tokens", type=int, default=MAX_TOKENS)
    args = ap.parse_args()

    task_filter = None
    if not args.keep_task_turns:
        # the lexicon is built once from the UNFILTERED extraction (task_filter.py --build-lexicon)
        task_filter = (classify, load_echo_lexicon(),
                       args.monologue_max_utts, args.monologue_max_tokens)

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    lang_dir = raw_dir / LANG
    rows: list[dict] = []
    if lang_dir.exists():
        rows = walk_corpus(lang_dir, LANG, task_filter=task_filter)
        rows = [r for r in rows if r["age_bin"] not in DROP_BINS]
    else:
        print(f"[warn] {lang_dir} does not exist, skipping")

    by_bin: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_bin[r["age_bin"]].append(r)
    for label, _, _ in AGE_BINS:
        bin_rows = by_bin.get(label, [])
        if not bin_rows:
            continue
        out_path = out_dir / LANG / f"{label}.jsonl"
        write_jsonl(bin_rows, out_path)
        print(f"[{LANG}/{label}] {len(bin_rows):>7} utterances -> {out_path}")

    stats = compute_stats(rows)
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
