#!/usr/bin/env python3
"""Rater groups (Appendix E.3) from the profiles sheet export(s): writes the `rater,group` CSV that analyze.py --groups reads.

  expert  Master's degree or doctorate in developmental, educational or cognitive psychology or in linguistics or
          speech-language science, or a speech-language therapist; raters of a first batch whose page did not ask for the
          degree (empty degree; recruited through a degree screen) count as experts unless they are parents
  parent  parent of a child aged 3-10 who is not an expert and holds no graduate degree in another area of psychology or
          in education
  other   everyone else
--override takes a CSV `rater,group` for individual decisions the profile fields cannot express (ids or id prefixes);
like the profiles, it holds rater ids and stays private.

  python scripts/human_eval/rater_groups.py --profiles profiles.csv [more.csv] [--override overrides.csv] --out groups.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

GRAD = {"Master's degree", "Doctorate (PhD or equivalent)"}
EXPERT_FIELDS = {"Developmental psychology", "Educational psychology", "Cognitive psychology", "Linguistics or speech-language science"}
NEAR_FIELDS = {"Other psychology", "Education"}


def group(p: dict) -> str:
    roles = set((p.get("role") or "").split("; "))
    parent = "Parent of a child aged 3–10" in roles
    deg, field = p.get("degree") or "", p.get("field") or ""
    if "Speech-language therapist" in roles or (deg in GRAD and field in EXPERT_FIELDS) or (not deg and not parent):
        return "expert"
    if parent and not (deg in GRAD and field in NEAR_FIELDS):
        return "parent"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", nargs="+", required=True, help="profiles sheet export(s); the first file wins for a rater")
    ap.add_argument("--override", help="CSV rater,group (id or id prefix)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prof = {}
    for f in a.profiles:
        for r in csv.DictReader(open(f, newline="")):
            prof.setdefault(r["rater"], r)
    over = [(r["rater"], r["group"]) for r in csv.DictReader(open(a.override, newline=""))] if a.override else []
    out = {}
    for x, p in prof.items():
        out[x] = next((g for e, g in over if x.startswith(e)), None) or group(p)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["rater", "group"]); w.writerows(sorted(out.items()))
    print(f"{len(out)} raters -> {a.out}:", dict(collections.Counter(out.values())))


if __name__ == "__main__":
    main()
