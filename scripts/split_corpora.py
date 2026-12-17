#!/usr/bin/env python3
"""Build the v2 TRAIN/TEST split: disjoint by CORPUS, then capped per child.

Two decisions, both measured rather than assumed.

**Why split by corpus.** With age fully controlled, MLU differs between corpora by 2.81 words at
4-5y and 2.69 at 5-6y, while one whole year of age buys +0.06 at 4->5y (see
`scripts/mlu_growth.py` and docs/data/mlu.md). So an MLU *level* comparison across
datasets measures the lab, not the age -- and the metric that survives is the *slope inside one
corpus*, which has already differenced the corpus away. A corpus-disjoint split cannot bias such
a comparison, and it is the only split that keeps "trained on X, evaluated on Y" non-circular:
no corpus, and therefore no lab, register, transcription convention or era, appears on both
sides. The cost is that `9-10` has only two corpora in the whole pool (OCSC, HSLLD), so that bin
is single-corpus on each side no matter what; `11-12` is empty everywhere.

**Why cap per child.** A norm band is `mean +/- SD across children`, so it needs children, not
utterances. Measured on the v1 TEST set: one child's MLU is within 0.16-0.26 words of its
full-data value at 100 utterances and 0.11-0.15 at 200 (band SDs are 0.5-0.87), and the band
mean/SD is within 0.06/0.05 at 60 children and 0.04/0.03 at 100. The v1 TEST set carries
307-492 utterances per child -- three to five times what the band can use. Capping TEST at 200
per child per bin therefore costs almost no precision and hands the budget back to TRAIN.
TRAIN is capped at 500 because its own problem is the opposite: seven children supplied half of
the raw `2-3` bin, and a per-child cap is what removes that skew (see balance_train.py).

Nothing is deleted: v1 (`data/processed_v1/`, `data/processed_v1_train/`) is untouched, and v2 is
written beside it so both can be reported.

  python scripts/split_corpora.py                    # v2 with the manifest below
  python scripts/split_corpora.py --dry-run
  python scripts/split_corpora.py --test-cap 100 --train-cap 500 --out-dir data/processed_v2b
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import statistics

from paths import PROCESSED_DIR, PROCESSED_TRAIN_DIR, SPLIT_DIR  # noqa: E402
from pathlib import Path

BIN_ORDER = ["2-3", "4", "5-6", "7-8", "9-10", "11-12"]
# Stage-1 dirs. Since the 2026-09-08 promotion these hold TASK-FILTERED extractions
# (extract_childes drops task/monologue turns by default), so the default chain
# extract -> split -> compute_norms reproduces the production v3 band set.
SRC_DIRS = [f"{PROCESSED_DIR}/eng", f"{PROCESSED_TRAIN_DIR}/eng"]

# ---------------------------------------------------------------------------- #
# The TEST manifest. Every corpus here is slope-measurable (>=2 age regions with
# >=200 utterances) AND multi-child; the reason each one is on this side is recorded
# because that is what a reader needs to audit the split.
# ---------------------------------------------------------------------------- #
TEST_CORPORA = {
    "HSLLD":    "backbone: widest age span in the pool (7.3y, 6 regions), 110 children, the only "
                "non-OCSC corpus reaching 9-10 -- so it is what makes TEST cover every bin",
    "Fletcher": "normative interviews at 3/5/7, 71 children, verified CROSS-sectional (0 stem "
                "overlap between age folders); carries the 7-8 bin alongside HSLLD",
    "Garvey":   "PEER dyadic dialogue at school, 45 children -- the register v1 TEST had none of",
    "Wells":    "32 Bristol children, 3.0y span; the British-English arm of the test set",
    "Gleason":  "dinner-table + parent-child, 24 children, 3.1y span (kept from v1)",
    "Evans":    "everyday conversation at 5.9-8.1y, 22 children -- one of only three corpora with "
                "school-age spontaneous talk",
    "Warren":   "parent-child, 17 children, 4.2y span across four age regions",
    "Bliss":    "7 children, 3.8y span; small but spans 2;3-6;1 in one corpus",
}
# Everything else -> TRAIN. OCSC is the deliberate move: it is 79% of the pool's 7-8 bin and 66%
# of 9-10, so putting it in TRAIN is what makes school-age TRAINING possible at all (7-8 goes
# from 9,414 to ~52K) and simultaneously breaks v1 TEST's OCSC monoculture (7-8 was 89% OCSC).

# Corpora that cannot yield a slope at all (<2 age regions with >=200 utts) -- listed so nobody
# proposes them for TEST. They stay in TRAIN by construction.
NO_SLOPE = {"Bates", "Bohannon", "Demetras2", "Higginson", "Howe",
            "Nelson", "Peters", "Post", "Valian"}


def load(dirs: list[str]) -> list[dict]:
    rows = []
    for d in dirs:
        p = Path(d)
        if not p.exists():
            print(f"  [warn] {d} missing, skipped")
            continue
        for f in sorted(p.glob("*.jsonl")):
            for line in f.open(encoding="utf-8"):
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def cap_per_child(rows: list[dict], cap: int, seed: int) -> list[dict]:
    """Keep at most `cap` utterances per (child, bin). Deterministic at a fixed seed."""
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["child_uid"], r["age_bin"])].append(r)
    rng = random.Random(seed)
    out = []
    for key in sorted(by):
        v = by[key]
        out.extend(v if len(v) <= cap else rng.sample(v, cap))
    out.sort(key=lambda r: (r["age_bin"], r["corpus"], r["file"]))
    return out


# The 30 training-side corpora of the paper. With --paper every other corpus found in --src is dropped before
# the split: anything extra would join TRAIN and also shift the per-child sampling of the corpora that follow it.
PAPER_TRAIN_CORPORA = [
    "Bates",
    "Belfast",
    "Bloom",
    "Bohannon",
    "Braunwald",
    "Brown",
    "Clark",
    "Demetras1",
    "Demetras2",
    "Forrester",
    "Higginson",
    "Howe",
    "Kuczaj",
    "Lara",
    "MPI-EVA-Manchester",
    "MacWhinney",
    "Manchester",
    "Morisset",
    "Nelson",
    "OCSC",
    "Peters",
    "Post",
    "Sachs",
    "Suppes",
    "Thomas",
    "Tommerdahl",
    "Valian",
    "VanHouten",
    "VanKleeck",
    "Weist",
]


def summarise(rows: list[dict]) -> dict:
    per = collections.defaultdict(list)
    for r in rows:
        per[r["age_bin"]].append(r)
    out = {}
    for b in BIN_ORDER:
        v = per.get(b)
        if not v:
            continue
        cc = collections.Counter(r["corpus"] for r in v)
        kids = {r["child_uid"] for r in v}
        out[b] = {"utts": len(v), "children": len(kids), "corpora": len(cc),
                  "top_corpus": cc.most_common(1)[0][0],
                  "top_share": round(100 * cc.most_common(1)[0][1] / len(v)),
                  "mlu": round(statistics.mean(r["n_tokens"] for r in v), 3),
                  "utts_per_child": round(len(v) / len(kids), 1),
                  "tokens": sum(r["n_tokens"] for r in v)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="*", default=SRC_DIRS)
    ap.add_argument("--out-dir", default=SPLIT_DIR,
                    help="default is the promoted v3 split (scripts/paths.py)")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--test-cap", type=int, default=200,
                    help="max utterances per (child, bin) on the TEST side")
    ap.add_argument("--train-cap", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--paper", action="store_true",
                    help="keep only the paper's 38 corpora (TEST_CORPORA + PAPER_TRAIN_CORPORA); stop if one is missing")
    args = ap.parse_args()

    rows = load(args.src)
    if args.paper:
        keep = set(TEST_CORPORA) | set(PAPER_TRAIN_CORPORA)
        found = {r["corpus"] for r in rows}
        if found - keep:
            print(f"--paper: dropping corpora not used in the paper: {sorted(found - keep)}")
        if keep - found:
            ap.error(f"--paper: corpora missing from {args.src}: {sorted(keep - found)}")
        rows = [r for r in rows if r["corpus"] in keep]
    corpora = sorted({r["corpus"] for r in rows})
    unknown = set(TEST_CORPORA) - set(corpora)
    if unknown:
        ap.error(f"TEST manifest names corpora that are not in the data: {sorted(unknown)}")
    bad = set(TEST_CORPORA) & NO_SLOPE
    if bad:
        ap.error(f"TEST manifest contains slope-unmeasurable corpora: {sorted(bad)}")

    side = {c: ("TEST" if c in TEST_CORPORA else "TRAIN") for c in corpora}
    raw = {"TEST": [r for r in rows if side[r["corpus"]] == "TEST"],
           "TRAIN": [r for r in rows if side[r["corpus"]] == "TRAIN"]}
    caps = {"TEST": args.test_cap, "TRAIN": args.train_cap}
    final = {s: cap_per_child(raw[s], caps[s], args.seed) for s in ("TEST", "TRAIN")}

    print(f"pool: {len(rows):,} utterances, {len(corpora)} corpora")
    print(f"TEST  = {len(TEST_CORPORA)} corpora, cap {args.test_cap}/child/bin")
    print(f"TRAIN = {len(corpora)-len(TEST_CORPORA)} corpora, cap {args.train_cap}/child/bin")
    print(f"corpus overlap: {sorted(set(TEST_CORPORA) & {c for c in corpora if side[c]=='TRAIN'}) or 'NONE'}")

    rep = {}
    for s in ("TEST", "TRAIN"):
        pre, post = summarise(raw[s]), summarise(final[s])
        rep[s] = {"corpora": sorted(c for c in corpora if side[c] == s),
                  "cap": caps[s], "before": pre, "after": post}
        print(f"\n[{s}]  {len(raw[s]):,} -> {len(final[s]):,} utterances")
        print(f"  {'bin':<7}{'utts':>9}{'children':>10}{'corpora':>9}{'top share':>11}"
              f"{'utts/child':>12}{'MLU':>7}")
        for b in BIN_ORDER:
            if b not in post:
                print(f"  {b:<7}{'-':>9}{'-':>10}{'-':>9}{'-':>11}{'-':>12}{'-':>7}   EMPTY")
                continue
            d = post[b]
            share = f"{d['top_share']}%"
            print(f"  {b:<7}{d['utts']:>9,}{d['children']:>10}{d['corpora']:>9}{share:>11}"
                  f"{d['utts_per_child']:>12}{d['mlu']:>7.2f}")
    nte, ntr = len(final["TEST"]), len(final["TRAIN"])
    print(f"\nTEST {nte:,}  |  TRAIN {ntr:,}  =  {ntr/nte:.2f}x")

    if args.dry_run:
        print("\n(dry run -- nothing written)")
        return
    for s, sub in (("TEST", "test"), ("TRAIN", "train")):
        out = Path(args.out_dir) / sub / args.lang
        out.mkdir(parents=True, exist_ok=True)
        by = collections.defaultdict(list)
        for r in final[s]:
            by[r["age_bin"]].append(r)
        for b, v in by.items():
            with (out / f"{b}.jsonl").open("w", encoding="utf-8") as fh:
                for r in v:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote -> {out}/*.jsonl  ({len(by)} bins)")
    meta = Path(args.out_dir) / "split_manifest.json"
    meta.write_text(json.dumps(
        {"seed": args.seed, "src": args.src,
         "test_manifest": TEST_CORPORA, "no_slope_corpora": sorted(NO_SLOPE),
         "sides": rep}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote -> {meta}")


if __name__ == "__main__":
    main()
