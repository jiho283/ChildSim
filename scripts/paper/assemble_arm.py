#!/usr/bin/env python3
"""Assemble one ToM-test arm folder: the steered runs at ages 4 and 5-6 (one process per age, written to
saxe/steer_parts/<ARM>_<age>/) plus, for 7-8 and 9-10, the same run's unsteered (alpha 0) arm, as the schedules
use alpha 0 there.

  python scripts/paper/assemble_arm.py --arm BALT_27b_at4own --alpha0 HF_27b_at4nokl_s0
  python scripts/paper/assemble_arm.py --arm HF_27b_at4nokl_s0              # unsteered arm: all four ages from steer_parts
"""
import argparse
import shutil
from pathlib import Path

S = Path("data/generated/eng/saxe")
ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--alpha0", help="unsteered arm that supplies ages 7-8 and 9-10")
ap.add_argument("--bins", nargs="+", default=None)
a = ap.parse_args()
out = S / a.arm
if out.exists():
    raise SystemExit(f"{out} exists; remove it first")
out.mkdir(parents=True)
bins = a.bins or (["4", "5-6"] if a.alpha0 else ["4", "5-6", "7-8", "9-10"])
for b in bins:
    fs = sorted((S / "steer_parts" / f"{a.arm}_{b}").glob(f"booklet_*_{b}.jsonl"))
    if not fs:
        raise SystemExit(f"no booklet files for {a.arm} at {b}")
    for f in fs:
        shutil.copy2(f, out / f.name)
if a.alpha0:
    for b in ("7-8", "9-10"):
        for f in sorted((S / a.alpha0).glob(f"booklet_*_{b}.jsonl")):
            shutil.copy2(f, out / f.name)
print(a.arm, sorted(p.name for p in out.glob("booklet_*.jsonl")))
