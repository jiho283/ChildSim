#!/usr/bin/env python3
"""Matched both-phase schedule: per age, the both-phase strength whose calibration false-belief rate equals the
trace-only schedule's calibration rate (its fb_pass: the rate at the grid point where its curve crossed the target),
linear between grid points. The ToM test is not used.

  python scripts/steer/match_schedule.py --both 27b_at4nokl_s2own --trace 27b_at4nokl_s2ownT --out 27b_at4nokl_s2ownM
  -> data/steer/schedule_lc27b_at4nokl_s2ownMP_wl78.json
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--both", required=True)
ap.add_argument("--trace", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
cur = json.load(open(f"data/steer/calib_lc{a.both}P_L24.json"))
ts = json.load(open(f"data/steer/schedule_lc{a.trace}P_wl78.json"))
out = json.load(open(f"data/steer/schedule_lc{a.both}P_wl78.json"))
for b in ("4", "5-6"):
    goal = ts["schedule"][b]["fb_pass"]
    pts = sorted((float(x.split("|")[0]), v["fb"]["belief"]) for x, v in cur.items() if x.split("|")[1] == b)
    al = None
    for (a0, f0), (a1, f1) in zip(pts, pts[1:]):
        if f0 >= goal >= f1:
            al = a0 if f0 == f1 else a0 + (a1 - a0) * (f0 - goal) / (f0 - f1)
            break
    out["schedule"][b] = {"alpha": round(al, 2), "fb_pass": goal, "note": f"both-phase alpha at the trace-only calibration FB {goal:.2f}"}
out["note"] = f"both-phase reality direction matched on the calibration stories to schedule_lc{a.trace}P_wl78.json"
json.dump(out, open(f"data/steer/schedule_lc{a.out}P_wl78.json", "w"), indent=1)
print(a.out, {b: out["schedule"][b]["alpha"] for b in ("4", "5-6")})
