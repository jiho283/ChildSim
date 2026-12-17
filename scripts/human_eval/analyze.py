#!/usr/bin/env python3
"""Human-evaluation analysis: the human column of the main human-evaluation table and the
bootstrap intervals of the appendix (raters resampled; raters and items resampled).

Inputs (none of them are released: they hold rater ids and the CHILDES-derived item key)
  --answers   the `answers` sheet export(s) written by apps_script.gs; later files win per rater
  --key       data/human_eval/key.json written by build_items.py
  --exclude   text file, one rater id (or id prefix) per line: raters removed after the speed check
  --groups    optional CSV `rater,group` (parent / expert / other) for the by-group table

Filters, in order: the latest answer per (rater, item); raters with >= 40 rated items and >= 4
attention items; minus --exclude.  Bootstrap: 1000 draws, seed 1, as in the paper.

Usage
  python scripts/human_eval/analyze.py --answers answers.csv --key data/human_eval/key.json \
      --exclude speed_excluded.txt [--groups groups.csv] [--judge-runs runs/*.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import statistics as st

BINS = ["4", "5-6", "7-8", "9-10"]
SIM = "27b_ownT"


def load_answers(paths: list[str], key: dict) -> dict:
    rows, seen = [], set()
    for p in paths:                                   # first file wins for a rater it contains
        new = [r for r in csv.DictReader(open(p, newline="")) if r["rater"] not in seen]
        seen |= {r["rater"] for r in new}
        rows += new
    lat = {}
    for r in rows:
        if r["item"] not in key:
            continue
        k = (r["rater"], r["item"])
        if k not in lat or float(r["at"]) >= float(lat[k]["at"]):
            lat[k] = r
    return lat


def good(key: dict, i: str, c: str) -> bool:
    k = key[i]
    if k["task"] == 1:
        return c == k["real"]
    if k["task"] == 2:
        return c == k["block"] if k["source"] == "attention" else c == "7-10"
    return c == k["older"]


def complete_raters(lat: dict, key: dict) -> set:
    att, n = collections.Counter(), collections.Counter()
    for (x, i) in lat:
        (att if key[i]["source"] == "attention" else n)[x] += 1
    return {x for x in att if n[x] >= 40 and att[x] >= 4}


def cells(rows, key):
    """By-age cells of the main table (part 1 by age, part 2 by source and age, parts 3/additional by pair)."""
    c = collections.defaultdict(list)
    for x, i, ch in rows:
        k = key[i]
        if k["task"] == 1:
            c[("Part 1", k["bin"])].append(ch == k["real"])
        elif k["task"] == 2:
            c[("Part 2", k["source"], k["bin"])].append(ch == "7-10")
        else:
            part = "Part 3" if k["task"] == 5 else "Additional"
            c[(part, k["pair"])].append(ch == k["older"])
            if k["task"] == 5:
                sy = sum(k["tom"]["A" if k["older"] == "B" else "B"]); so = sum(k["tom"][k["older"]])
                if sy == so:
                    c[("Part 3, same ToM score", k["pair"])].append(ch == k["older"])
    return c


def summary(rows, key):
    o = {}
    for t, nm in [(1, "Part 1"), (5, "Part 3"), (4, "Additional")]:
        s = [good(key, i, c) for x, i, c in rows if key[i]["task"] == t]
        o[nm] = sum(s) / len(s) if s else float("nan")
    s = [(key[i]["source"], key[i]["bin"], c == "7-10") for x, i, c in rows if key[i]["task"] == 2]

    def cell(src, b):
        v = [q for a, bb, q in s if a == src and bb == b]
        return sum(v) / len(v) if v else float("nan")
    o["Part 2 sim-real"] = st.mean(cell(SIM, b) - cell("real", b) for b in BINS)
    o["Part 2 real rise"] = cell("real", "9-10") - cell("real", "4")
    o["Part 2 sim rise"] = cell(SIM, "9-10") - cell(SIM, "4")
    return o


def boot(rows, key, items_too: bool, B: int = 1000, seed: int = 1):
    random.seed(seed)
    raters = sorted({x for x, _, _ in rows}); items = sorted({i for _, i, _ in rows})
    byr = collections.defaultdict(list)
    for t in rows:
        byr[t[0]].append(t)
    out = collections.defaultdict(list)
    for _ in range(B):
        rs = [random.choice(raters) for _ in raters]
        w = collections.Counter(random.choice(items) for _ in items) if items_too else None
        rr = [t for x in rs for t in byr[x] for _ in range(w[t[1]] if w else 1)]
        for k, v in summary(rr, key).items():
            if not math.isnan(v):
                out[k].append(v)
    res = {}
    for k, v in summary(rows, key).items():
        q = sorted(out[k]); res[k] = (v, q[int(.025 * len(q))], q[int(.975 * len(q)) - 1])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", nargs="+", required=True)
    ap.add_argument("--key", default="data/human_eval/key.json")
    ap.add_argument("--exclude", help="file with excluded rater ids or id prefixes")
    ap.add_argument("--groups", help="CSV rater,group")
    ap.add_argument("--judge-runs", nargs="*", default=[], help="judge_runs.py outputs; each file is one judge")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    key = json.load(open(a.key))
    lat = load_answers(a.answers, key)
    excl = [l.strip() for l in open(a.exclude) if l.strip()] if a.exclude else []
    complete = complete_raters(lat, key)
    keep = {x for x in complete if not any(x.startswith(e) for e in excl)}
    rows = [(x, i, r["choice"]) for (x, i), r in lat.items() if x in keep and key[i]["source"] != "attention"]
    print(f"{len(complete)} complete raters, {len(keep)} after exclusions, {len(rows)} answers")

    m = lambda v: sum(v) / len(v)
    c = cells(rows, key)
    print("\n## By-age cells (human raters)")
    for b in BINS:
        if c[("Part 1", b)]:
            print(f"Part 1, {b}: real child picked {m(c[('Part 1', b)]):.3f} (n={len(c[('Part 1', b)])})")
    for b in BINS:
        print(f"Part 2, {b}: '7-10' rate simulator - real child {m(c[('Part 2', SIM, b)]) - m(c[('Part 2', 'real', b)]):+.3f}")
    for k in sorted(k for k in c if k[0] not in ("Part 1", "Part 2")):
        print(f"{k[0]}, {k[1]}: older picked {m(c[k]):.3f} (n={len(c[k])})")

    if a.groups:
        grp = {r["rater"]: r["group"] for r in csv.DictReader(open(a.groups, newline=""))}
        print("\n## By group")
        for g in sorted(set(grp.values())):
            gr = [t for t in rows if grp.get(t[0]) == g]
            print(g, len({t[0] for t in gr}), {k: round(v, 3) for k, v in summary(gr, key).items()})

    for jf in a.judge_runs:      # runs play the role of raters: cell = mean over (run, item)
        jr = [json.loads(l) for l in open(jf)]
        jrows = [(r["run"], r["item"], r["choice"]) for r in jr if r["item"] in key and key[r["item"]]["source"] != "attention"]
        jc = cells(jrows, key)
        print(f"\n## Judge {jf}: {len(jrows)} judgments")
        for b in BINS:
            if jc[("Part 1", b)]:
                print(f"Part 1, {b}: {m(jc[('Part 1', b)]):.3f}")
        for b in BINS:
            if jc[("Part 2", SIM, b)]:
                print(f"Part 2, {b}: {m(jc[('Part 2', SIM, b)]) - m(jc[('Part 2', 'real', b)]):+.3f}")
        for k in sorted(k for k in jc if k[0] not in ("Part 1", "Part 2")):
            print(f"{k[0]}, {k[1]}: {m(jc[k]):.3f}")

    print("\n## Bootstrap (95% interval)")
    for nm, it in [("raters resampled", False), ("raters and items resampled", True)]:
        print("--", nm)
        for k, (v, lo, hi) in boot(rows, key, it, a.boot).items():
            print(f"   {k:18s} {v:+.3f} ({lo:+.3f} - {hi:+.3f})")


if __name__ == "__main__":
    main()
