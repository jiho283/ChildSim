#!/usr/bin/env python3
"""Build the SFT corpus: conversation context in, the real child's next turn out.

The band files written by extract_childes.py keep only the child tier, so this script goes back to
the raw CHAT files of the training corpora and rebuilds each (context -> child turn) pair with the
same code that builds the test openings (harvest_replay.file_turns / slots_from_turns):

    {"context": [{"role": "adult", ...}, {"role": "child", ...}, ...],
     "gold": "<the real child's next turn>"}

Corpora: the training and test sides are read from the split written by split_corpora.py
(--split-dir), and the script stops if they overlap. --extra-train-corpus adds a corpus that is not
in the split (TalkMoves, scripts/ingest_talkmoves.py).

Filters: conversation only, typically developing children only, no diary or unchecked-ASR subtrees
(child_identity), golds of at most --max-gold-utts CHAT utterances, and the task / monologue rules
of task_filter.py. Then at most --per-child-cap pairs per child and age (--corpus-cap lifts it for
MacWhinney at 5-6 and 7-8, the only school-age home conversation in training), and about 5% of the
children are held out whole as the dev slice.

Turns merge consecutive utterances of one speaker role, so a gold may span several CHAT utterances
(gold_n_utts): its length is tokens per turn, not per-utterance MLU.

The sample is seeded and slots are taken in file order, walking --raw-dir in the order given, so it
depends on which raw root each corpus sits in: place the corpora as scripts/check_raw.py expects.

  python scripts/build_sft_corpus.py --extra-train-corpus TalkMoves            # -> data/train_sft/
  python scripts/build_sft_corpus.py --extra-train-corpus TalkMoves --dry-run  # report, write nothing
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import activity_tag  # noqa: E402
from chat_io import corpus_for  # noqa: E402
from child_identity import (  # noqa: E402
    CHILD_SPEAKER_CODE,
    is_clinical_atypical,
    is_conversational,
    is_excluded_path,
    target_children,
)
from harvest_replay import file_turns, slots_from_turns  # noqa: E402
from paths import SPLIT_DIR  # noqa: E402
from task_filter import filter_slots, load_echo_lexicon, print_removal_report  # noqa: E402

LANG = "eng"
BINS = ["2-3", "4", "5-6", "7-8", "9-10", "11-12"]


def sides_from_split(split_dir: Path, lang: str) -> tuple[set[str], set[str]]:
    """The corpora of each side, read from the split itself (so the two cannot drift apart)."""
    sides = {}
    for side in ("train", "test"):
        corpora: set[str] = set()
        d = split_dir / side / lang
        if not d.is_dir():
            raise SystemExit(f"missing split side: {d} (run scripts/split_corpora.py first)")
        for f in sorted(d.glob("*.jsonl")):
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    corpora.add(json.loads(line)["corpus"])
        sides[side] = corpora
    return sides["train"], sides["test"]


def harvest(raw_dirs: list[Path], lang: str, allow: set[str], deny: set[str],
            context_turns: int, min_context: int,
            max_gold_utts: int) -> tuple[list[dict], Counter, Counter]:
    """Walk every raw root and return all (context -> gold) slots from allowed corpora."""
    slots: list[dict] = []
    files_used: Counter = Counter()
    skipped: Counter = Counter()
    seen_files: set[str] = set()
    for raw_dir in raw_dirs:
        lang_root = raw_dir / lang
        if not lang_root.is_dir():
            print(f"[warn] no such raw root: {lang_root}")
            continue
        for path in sorted(lang_root.rglob("*.cha")):
            corpus = corpus_for(path, lang_root)
            if corpus in deny:
                skipped["test_side_corpus"] += 1
                continue
            if corpus not in allow:
                skipped["not_in_train_split"] += 1
                continue
            # same corpus can be unpacked under more than one raw root; key on the
            # corpus-relative path, since bare filenames legitimately collide across
            # corpora (010101.cha exists in several).
            key = f"{corpus}/{path.relative_to(lang_root)}"
            if key in seen_files:
                skipped["duplicate_across_roots"] += 1
                continue
            if is_excluded_path(corpus, str(path)):
                skipped["excluded_path (diary/ASR)"] += 1
                continue
            if not is_conversational(corpus, str(path)):
                skipped["non_conversational"] += 1
                continue
            if is_clinical_atypical(corpus, str(path)):
                skipped["clinical"] += 1
                continue
            # One pass per @ID Target_Child: a peer-dyad file has two, each at its own age,
            # and the other target child then appears as a peer.
            targets = target_children(str(path)) or [CHILD_SPEAKER_CODE]
            used = False
            for target in targets:
                ft = file_turns(path, lang_root, target)
                if ft is None:
                    skipped["no_age"] += 1
                    continue
                turns, meta = ft
                got = slots_from_turns(turns, meta, lang, context_turns, min_context)
                if not got:
                    skipped["no_usable_slot"] += 1
                    continue
                for s in got:
                    s["n_context_turns"] = len(s["context"])
                if max_gold_utts:
                    got = [s for s in got if s["gold_n_utts"] <= max_gold_utts]
                    if not got:
                        skipped["all_golds_over_max_utts"] += 1
                        continue
                slots.extend(got)
                used = True
            if used:
                seen_files.add(key)
                files_used[corpus] += 1
    return slots, files_used, skipped


def cap_per_child(slots: list[dict], cap: int, rng: random.Random,
                  corpus_caps: dict[str, int] | None = None) -> list[dict]:
    """Keep at most `cap` slots per (child_uid, bin), so that longitudinal single-child corpora
    do not dominate an age. `corpus_caps` ({corpus: (cap, bins or None)}) overrides the cap for
    named corpora."""
    corpus_caps = corpus_caps or {}   # {corpus: (cap, bins-or-None)}
    by_child: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for s in slots:
        by_child[(s["child_uid"], s["age_bin"])].append(s)
    kept: list[dict] = []
    for (uid, b), group in by_child.items():
        c = cap
        ov = corpus_caps.get(group[0]["corpus"])
        if ov and (ov[1] is None or b in ov[1]):
            c = ov[0]
        if len(group) > c:
            rng.shuffle(group)
            group = group[:c]
        kept.extend(group)
    return kept


def pick_dev_children(by_bin: dict[str, list[dict]], frac: float,
                      max_share: float, rng: random.Random) -> set[str]:
    """Hold out whole CHILDREN, globally across bins (a child chosen for dev anywhere is dev
    everywhere). A child holding more than `max_share` of a bin, or the only child of their
    corpus in some bin, is not eligible."""
    sole: set[str] = set()
    for b, slots in by_bin.items():
        kids_by_corpus: dict[str, set] = defaultdict(set)
        for s in slots:
            kids_by_corpus[s["corpus"]].add(s["child_uid"])
        for corp, kids in kids_by_corpus.items():
            if len(kids) == 1:
                sole |= kids
    dev: set[str] = set()
    for b, slots in sorted(by_bin.items()):
        per_child = Counter(s["child_uid"] for s in slots)
        n = len(slots)
        eligible = [c for c, k in per_child.items()
                    if k / n <= max_share and c not in dev and c not in sole]
        rng.shuffle(eligible)
        got = 0
        want = frac * n
        for c in eligible:
            if got >= want:
                break
            dev.add(c)
            got += per_child[c]
    return dev


def stats(slots: list[dict]) -> dict:
    if not slots:
        return {"slots": 0}
    gold_tok = [s["gold_n_tokens"] for s in slots]
    gold_utts = [s["gold_n_utts"] for s in slots]
    peer_prompted = sum(1 for s in slots if s.get("prompt_role") == "peer")
    partner = sum(1 for s in slots if s.get("target_speaker", "CHI") != "CHI")
    peer_tok = sum(s.get("peer_tokens", 0) for s in slots)
    ctx_tok = sum(sum(len(t["text"].split()) for t in s["context"]
                      if t["role"] != "child") for s in slots)
    ctx = [s["n_context_turns"] for s in slots]
    corp = Counter(s["corpus"] for s in slots)
    top, top_n = corp.most_common(1)[0]
    act = Counter(s.get("activity", "unknown") for s in slots)
    src = Counter(s.get("age_source", "id_age") for s in slots)
    return {
        # what was being recorded (scripts/activity_tag.py). The register mix, not the
        # corpus mix, is what the model has to transfer across: TRAIN school-age is task
        # battery + interview, TEST school-age is HSLLD mealtime.
        "activity": dict(act.most_common()),
        "home_talk_pct": round(100 * (act["mealtime"] + act["family_talk"]) / len(slots), 1),
        # "grade" = the bin came from a school grade, not a recorded age (child_identity.
        # declared_bin). Reported per bin so it can never be read as a measured age.
        "age_source": dict(src.most_common()),
        "slots": len(slots),
        "children": len({s["child_uid"] for s in slots}),
        "corpora": len(corp),
        "top_corpus": top,
        "top_share_pct": round(100 * top_n / len(slots)),
        "gold_tokens_mean": round(sum(gold_tok) / len(gold_tok), 2),
        "gold_utts_mean": round(sum(gold_utts) / len(gold_utts), 2),
        "peer_prompted_pct": round(100 * peer_prompted / len(slots), 1),
        "partner_target_slots": partner,
        "peer_token_share_pct": round(100 * peer_tok / max(1, ctx_tok), 1),
        "context_turns_mean": round(sum(ctx) / len(ctx), 2),
        "gold_tokens_total": sum(gold_tok),
    }


def write_jsonl(path: Path, slots: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in slots:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", nargs="+", default=["data/raw/train", "data/raw"],
                    help="raw CHAT roots, walked in this order (holding <lang>/<Corpus>/...)")
    ap.add_argument("--split-dir", default=SPLIT_DIR,
                    help="the corpus split (split_corpora.py), read to find the training and test corpora")
    ap.add_argument("--extra-train-corpus", nargs="+", default=[], metavar="CORPUS",
                    help="corpora to treat as training corpora although they are not in the split "
                         "(TalkMoves); the script stops if one is on the test side")
    ap.add_argument("--out-dir", default="data/train_sft")
    ap.add_argument("--per-child-cap", type=int, default=500, help="max slots per (child, bin)")
    ap.add_argument("--corpus-cap", action="append", default=["MacWhinney=100000@5-6,7-8"],
                    metavar="CORPUS=N[@BIN,BIN]",
                    help="override --per-child-cap for a corpus, optionally only in the listed bins "
                         "(default: lifted for MacWhinney at 5-6 and 7-8)")
    ap.add_argument("--context-turns", type=int, default=8)
    ap.add_argument("--min-context", type=int, default=2)
    ap.add_argument("--dev-frac", type=float, default=0.05)
    ap.add_argument("--dev-max-child-share", type=float, default=0.05,
                    help="a child holding more than this share of a bin cannot go to dev")
    ap.add_argument("--monologue-max-utts", type=int, default=5,
                    help="a gold above this many CHAT utterances is a monologue")
    ap.add_argument("--monologue-max-tokens", type=int, default=40,
                    help="a gold above this many tokens is a monologue")
    ap.add_argument("--max-gold-utts", type=int, default=10, metavar="N",
                    help="drop slots whose gold packs more than N CHAT utterances (0 = no limit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args()

    lang = LANG
    rng = random.Random(args.seed)

    train_corpora, test_corpora = sides_from_split(Path(args.split_dir), lang)
    overlap = train_corpora & test_corpora
    if overlap:
        raise SystemExit(f"ABORT: split sides overlap on {sorted(overlap)}")
    extra = set(args.extra_train_corpus)
    if extra & test_corpora:
        raise SystemExit(f"ABORT: --extra-train-corpus names a TEST corpus: "
                         f"{sorted(extra & test_corpora)}")
    if extra:
        print(f"extra TRAIN corpora (not in the split, named on the CLI): {' '.join(sorted(extra))}")
        train_corpora = train_corpora | extra
    print(f"TRAIN corpora ({len(train_corpora)}): {' '.join(sorted(train_corpora))}")
    print(f"TEST  corpora ({len(test_corpora)}) EXCLUDED: {' '.join(sorted(test_corpora))}\n")

    slots, files_used, skipped = harvest(
        [Path(d) for d in args.raw_dir], lang, train_corpora, test_corpora,
        args.context_turns, args.min_context, args.max_gold_utts)
    print(f"harvested {len(slots)} raw slots from {sum(files_used.values())} files")
    for k, v in skipped.most_common():
        print(f"  skipped {v:6d} files: {k}")

    # Drop task-solving and monologue turns BEFORE the caps, so the per-child budget is
    # spent on usable slots (scripts/task_filter.py).
    echo = load_echo_lexicon()
    n_before = len(slots)
    slots, why, by_corpus = filter_slots(slots, echo, args.monologue_max_utts,
                                         args.monologue_max_tokens)
    print_removal_report(n_before, why, by_corpus)
    filt = {"echo_strings": len(echo), "removed": dict(why),
            "removed_total": n_before - len(slots), "before": n_before,
            "monologue_max_utts": args.monologue_max_utts,
            "monologue_max_tokens": args.monologue_max_tokens,
            "by_corpus": {c: dict(v) for c, v in by_corpus.items()}}

    got_corpora = set(files_used)
    missing = sorted(train_corpora - got_corpora)
    if missing:
        print(f"\n[warn] {len(missing)} TRAIN corpora yielded no slots: {' '.join(missing)}")
    stray = sorted(got_corpora & test_corpora)
    if stray:
        raise SystemExit(f"ABORT: TEST corpora leaked into the harvest: {stray}")

    before = {b: [s for s in slots if s["age_bin"] == b] for b in BINS}
    before = {b: v for b, v in before.items() if v}

    corpus_caps = {}
    for spec in args.corpus_cap:
        name, rest = spec.split("=")
        n, _, bins_s = rest.partition("@")
        corpus_caps[name] = (int(n), set(bins_s.split(",")) if bins_s else None)
    slots = cap_per_child(slots, args.per_child_cap, rng, corpus_caps)
    by_bin = {b: [s for s in slots if s["age_bin"] == b] for b in BINS}
    by_bin = {b: v for b, v in by_bin.items() if v}

    dev_children = pick_dev_children(by_bin, args.dev_frac, args.dev_max_child_share, rng)
    sft_by_bin, dev_by_bin = {}, {}
    for b, v in by_bin.items():
        sft_by_bin[b] = [s for s in v if s["child_uid"] not in dev_children]
        dev = [s for s in v if s["child_uid"] in dev_children]
        if dev:
            dev_by_bin[b] = dev

    print(f"\n{'bin':<7}{'raw':>9}{'capped':>9}{'SFT':>9}{'dev':>7}"
          f"{'kids':>6}{'gold tok':>10}{'utts/turn':>11}{'peer%':>7}{'partner':>9}"
          f"{'top corpus':>20}")
    manifest_bins = {}
    for b in [x for x in BINS if x in by_bin]:
        st = stats(sft_by_bin[b])
        ds = stats(dev_by_bin.get(b, []))
        top = f"{st['top_corpus']} {st['top_share_pct']}%"
        print(f"{b:<7}{len(before[b]):>9}{len(by_bin[b]):>9}{st['slots']:>9}"
              f"{ds['slots']:>7}{st['children']:>6}{st['gold_tokens_mean']:>10.2f}"
              f"{st['gold_utts_mean']:>11.2f}{st['peer_prompted_pct']:>6.1f}%"
              f"{st['partner_target_slots']:>9}{top:>20}")
        manifest_bins[b] = {"raw": len(before[b]), "after_cap": len(by_bin[b]),
                            "sft": st, "dev": ds}
    tot_sft = sum(len(v) for v in sft_by_bin.values())
    tot_dev = sum(len(v) for v in dev_by_bin.values())
    print(f"{'TOTAL':<7}{sum(len(v) for v in before.values()):>9}"
          f"{sum(len(v) for v in by_bin.values()):>9}{tot_sft:>9}{tot_dev:>7}")
    print(f"\ndev held out by CHILD (global across bins): {len(dev_children)} children, "
          f"{tot_dev} slots ({100*tot_dev/max(1,tot_sft+tot_dev):.1f}%)")

    # activity mix of the pairs (the scene tag of the prompt, scripts/activity_tag.py)
    acts = [a for a in activity_tag.ACTIVITIES
            if any(stats(v).get("activity", {}).get(a) for v in sft_by_bin.values() if v)]
    if acts:
        print("\nactivity mix of the SFT pairs")
        print(f"{'bin':<7}" + "".join(f"{a[:11]:>13s}" for a in acts) + f"{'home%':>8}")
        for b in [x for x in BINS if x in sft_by_bin and sft_by_bin[b]]:
            st = stats(sft_by_bin[b])
            print(f"{b:<7}" + "".join(f"{st['activity'].get(a, '') or '':>13}" for a in acts)
                  + f"{st['home_talk_pct']:>7.1f}%"
                  + (f"   age_source: {st['age_source']}" if set(st["age_source"]) - {"id_age"} else ""))

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    out = Path(args.out_dir)
    for b, v in sft_by_bin.items():
        write_jsonl(out / "sft" / lang / f"{b}.jsonl", v)
    for b, v in dev_by_bin.items():
        write_jsonl(out / "dev" / lang / f"{b}.jsonl", v)

    manifest = {
        "built_by": "scripts/build_sft_corpus.py",
        "language": lang,
        "raw_dirs": args.raw_dir,
        "split_dir": args.split_dir,
        "train_corpora": sorted(train_corpora),
        "test_corpora_excluded": sorted(test_corpora),
        "corpora_with_no_slots": missing,
        "filters": {"register": "conversation", "td_only": True,
                    "excluded_paths": "diary/ASR subtrees (is_excluded_path)"},
        "per_child_cap": args.per_child_cap,
        "corpus_caps": {k: {"cap": v[0], "bins": sorted(v[1]) if v[1] else "all"} for k, v in corpus_caps.items()},
        "max_gold_utts": args.max_gold_utts,
        "task_filter": filt,
        "context_turns": args.context_turns,
        "min_context": args.min_context,
        "dev": {"frac_requested": args.dev_frac,
                "max_child_share": args.dev_max_child_share,
                "children": sorted(dev_children), "slots": tot_dev},
        "seed": args.seed,
        "bins": manifest_bins,
        "skipped_files": dict(skipped),
        "files_per_corpus": dict(files_used),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"\nwrote -> {out}/sft/{lang}/*.jsonl  ({tot_sft} pairs)")
    print(f"wrote -> {out}/dev/{lang}/*.jsonl  ({tot_dev} pairs)")
    print(f"wrote -> {out}/manifest.json")


if __name__ == "__main__":
    main()
