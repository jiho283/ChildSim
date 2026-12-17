#!/usr/bin/env python3
"""Reading-speed exclusions (Appendix E.3): a complete rater (>= 40 rated items and >= 4 attention items, as in analyze.py)
is excluded when the whole study took 11 minutes or less (the sum of the answer times, rt_ms, over every answer row) and at
least seven of the part-3 story pairs (key task 5) they read for the first time were answered at 20 words per second or more. Words are counted over
everything the item shows (story, questions, both answers); a story passage met again in another age pair is not counted
again. Writes the excluded rater ids, one per line, for analyze.py --exclude; prints only counts.

  python scripts/human_eval/speed_check.py --answers answers.csv [more.csv] --items data/human_eval/items.json \
      --key data/human_eval/key.json --out speed_excluded.txt
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

MAX_MIN, WPS, MIN_FAST = 11, 20, 7
SKIP = {"id", "cell", "g", "check", "age", "who", "u"}


def words(o) -> int:
    if isinstance(o, dict):
        return sum(words(v) for k, v in o.items() if k not in SKIP and not k.endswith("ko"))
    if isinstance(o, list):
        return sum(words(v) for v in o)
    return len(o.split()) if isinstance(o, str) else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", nargs="+", required=True, help="answers sheet export(s); the first file wins for a rater it contains")
    ap.add_argument("--items", default="data/human_eval/items.json")
    ap.add_argument("--key", default="data/human_eval/key.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    key = json.loads(Path(a.key).read_text())
    idx = {it["id"]: it for v in json.loads(Path(a.items).read_text()).values() for it in v}
    rows, seen = collections.defaultdict(list), set()
    for p in a.answers:
        new = [r for r in csv.DictReader(open(p, newline="")) if r["rater"] not in seen]
        seen |= {r["rater"] for r in new}
        for r in new:
            rows[r["rater"]].append(r)
    complete, out = 0, []
    for x, L in rows.items():
        L.sort(key=lambda r: float(r["at"]))
        lat = {r["item"]: r for r in L if r["item"] in key}
        n_items = sum(key[i]["source"] != "attention" for i in lat)
        n_att = sum(key[i]["source"] == "attention" for i in lat)
        if n_items < 40 or n_att < 4:
            continue
        complete += 1
        minutes = sum(float(r["rt_ms"]) for r in L) / 60000
        read, fast, n = set(), 0, 0
        for r in L:
            i = r["item"]
            if i not in key or key[i]["task"] != 5:
                continue
            story = " ".join(idx[i]["story"])
            if story in read:
                continue
            read.add(story); n += 1
            fast += words(idx[i]) / (float(r["rt_ms"]) / 1000) >= WPS
        if minutes <= MAX_MIN and fast >= MIN_FAST:
            out.append((x, fast, n, minutes))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(x + "\n" for x, *_ in out))
    print(f"{complete} complete raters; {len(out)} excluded for reading speed -> {a.out}")
    for k, (_, fast, n, m) in enumerate(sorted(out, key=lambda o: (-o[1] / o[2], o[3])), start=1):
        print(f"  excluded rater {k}: {fast} of {n} first-read part-3 stories at >= {WPS} words/s, {m:.1f} minutes in all")


if __name__ == "__main__":
    main()
