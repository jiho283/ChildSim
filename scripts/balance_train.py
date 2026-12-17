#!/usr/bin/env python3
"""Cap over-represented age bins in the TRAIN set, sampling PER CHILD.

Why this exists. The TRAIN extraction is 108x asymmetric across bins (`2-3` alone is 89% of
1,155,851 utterances) and inside `2-3` seven children supply half the data, because the corpora
that make the volume are dense single-child longitudinal studies (Thomas 174K/1 child,
MPI-EVA-Manchester 224K/2, Manchester 210K/12). Training on the natural mixture puts ~89% of the
gradient in one bin and most of that in a handful of children.

How it caps. A flat random subsample fixes the bin ratio but not the child skew (measured:
random 50K keeps the 7-children-are-half structure). Instead each child is capped at C
utterances, with C found by water-filling so that `sum_i min(count_i, C) ~= target`. That keeps
EVERY child, spends the budget on the long tail, and -- measured on `2-3` -- moves the half-mass
from 7/457 children to 157/457 while nudging MLU from 2.66 to 2.70 (TEST band 2.87), i.e. the
diversity fix and the distribution fix point the same way.

Sampling within a child is uniform without replacement at a fixed seed, so runs are reproducible.
Nothing is deleted: the capped set is written to a new directory.

  python scripts/balance_train.py --cap 2-3=50000
  python scripts/balance_train.py --cap 2-3=50000 --cap 4=50000 --out-dir data/processed_train_balanced
  python scripts/balance_train.py --cap 2-3=50000 --dry-run        # report only, write nothing
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
from pathlib import Path

BIN_ORDER = ["2-3", "4", "5-6", "7-8", "9-10", "11-12"]


def water_fill_cap(counts: list[int], target: int) -> int:
    """Smallest per-child cap C with sum(min(count_i, C)) >= target (binary search)."""
    if sum(counts) <= target:
        return max(counts) if counts else 0
    lo, hi = 1, max(counts)
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(min(c, mid) for c in counts) < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def cap_bin(rows: list[dict], target: int, seed: int) -> tuple[list[dict], dict]:
    by_child: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_child[r["child_uid"]].append(r)
    counts = [len(v) for v in by_child.values()]
    cap = water_fill_cap(counts, target)
    rng = random.Random(seed)
    kept: list[dict] = []
    for uid in sorted(by_child):                      # sorted -> deterministic
        v = by_child[uid]
        kept.extend(v if len(v) <= cap else rng.sample(v, cap))
    kept.sort(key=lambda r: (r["corpus"], r["file"], r.get("child_id", "")))
    return kept, {"per_child_cap": cap,
                  "children_at_cap": sum(1 for c in counts if c > cap),
                  "children_total": len(counts)}


def half_mass_children(rows: list[dict]) -> tuple[int, int]:
    """How many children supply half the utterances (concentration measure)."""
    c = collections.Counter(r["child_uid"] for r in rows)
    total, run = len(rows), 0
    for i, (_, n) in enumerate(c.most_common(), 1):
        run += n
        if run >= total / 2:
            return i, len(c)
    return len(c), len(c)


def describe(rows: list[dict]) -> dict:
    if not rows:
        return {}
    k, n_kids = half_mass_children(rows)
    top = collections.Counter(r["corpus"] for r in rows).most_common(3)
    return {"utts": len(rows), "children": n_kids, "half_from": k,
            "mlu": round(statistics.mean(r["n_tokens"] for r in rows), 3),
            "top_corpora": [(c, round(100 * v / len(rows))) for c, v in top]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default="data/processed_train")
    ap.add_argument("--out-dir", default="data/processed_train_balanced")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--cap", action="append", default=[], metavar="BIN=N",
                    help="cap a bin to ~N utterances (repeatable); uncapped bins are copied")
    ap.add_argument("--ref-dir", default="data/processed",
                    help="TEST/NORM set, for the side-by-side MLU column")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    caps = {}
    for spec in args.cap:
        b, _, n = spec.partition("=")
        if b not in BIN_ORDER or not n.isdigit():
            ap.error(f"--cap expects BIN=N with BIN in {BIN_ORDER}, got {spec!r}")
        caps[b] = int(n)

    src = Path(args.in_dir) / args.lang
    ref = Path(args.ref_dir) / args.lang
    out = Path(args.out_dir) / args.lang
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)

    print(f"{'bin':<7}{'before':>11}{'after':>11}{'children':>10}{'half=top':>11}"
          f"{'cap':>7}{'MLU':>8}{'TEST MLU':>10}{'dMLU':>8}  top corpora")
    report = []
    for b in BIN_ORDER:
        fp = src / f"{b}.jsonl"
        if not fp.exists():
            continue
        rows = [json.loads(l) for l in fp.open(encoding="utf-8") if l.strip()]
        if not rows:
            continue
        if b in caps and len(rows) > caps[b]:
            kept, meta = cap_bin(rows, caps[b], args.seed)
        else:
            kept, meta = rows, {"per_child_cap": None}
        d = describe(kept)
        rp = ref / f"{b}.jsonl"
        tm = None
        if rp.exists():
            tv = [json.loads(l)["n_tokens"] for l in rp.open(encoding="utf-8") if l.strip()]
            tm = round(statistics.mean(tv), 3) if tv else None
        capstr = str(meta["per_child_cap"]) if meta["per_child_cap"] else "-"
        half = f"{d['half_from']}/{d['children']}"
        mlu_ref = f"{tm:.2f}" if tm is not None else "-"
        dmlu = f"{d['mlu'] - tm:+.2f}" if tm is not None else "-"
        tops = " ".join(f"{c}{pc}%" for c, pc in d["top_corpora"])
        print(f"{b:<7}{len(rows):>11,}{d['utts']:>11,}{d['children']:>10}{half:>11}"
              f"{capstr:>7}{d['mlu']:>8.2f}{mlu_ref:>10}{dmlu:>8}  {tops}")
        report.append({"age_bin": b, "before": len(rows), **d, **meta,
                       "ref_mlu": tm})
        if not args.dry_run:
            with (out / f"{b}.jsonl").open("w", encoding="utf-8") as fh:
                for r in kept:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    tot_b = sum(r["before"] for r in report); tot_a = sum(r["utts"] for r in report)
    print(f"\n{'TOTAL':<7}{tot_b:>11,}{tot_a:>11,}   ({100*tot_a/tot_b:.1f}% kept)")
    shares = " ".join(f"{r['age_bin']}:{100*r['utts']/tot_a:.0f}%" for r in report)
    print(f"  bin shares after: {shares}")
    if not args.dry_run:
        meta_p = Path(args.out_dir) / "balance_report.json"
        meta_p.write_text(json.dumps({"caps": caps, "seed": args.seed, "bins": report},
                                     ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  wrote -> {args.out_dir}/{args.lang}/*.jsonl  +  {meta_p}")


if __name__ == "__main__":
    main()
