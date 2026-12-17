#!/usr/bin/env python3
"""Merge the per-alpha calibration files of one arm with the unsteered (alpha 0) cells into the file `pick` reads.

  python scripts/steer/merge_calib.py --key 27b_at4ownT --a0 data/steer/calib_lc27b_at4nokla0-L24.json --alphas 8 12 16 17 18 20 24 30 40
  -> data/steer/calib_lc27b_at4ownTP_L24.json
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True)
ap.add_argument("--a0", required=True)
ap.add_argument("--alphas", nargs="+", required=True)
ap.add_argument("--layer", type=int, default=24)
a = ap.parse_args()
d = {k: v for k, v in json.load(open(a.a0)).items() if k.startswith("0.0|")}
for x in a.alphas:
    f = f"data/steer/calib_lc{a.key}a{x}-L{a.layer}.json"
    if os.path.exists(f):
        d.update(json.load(open(f)))
    else:
        print("missing (collapsed or not run):", f)
out = f"data/steer/calib_lc{a.key}P_L{a.layer}.json"
json.dump(d, open(out, "w"), indent=1)
print(out, len(d), "cells")
