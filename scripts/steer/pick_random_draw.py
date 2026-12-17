#!/usr/bin/env python3
"""Strength for a further trace-only random draw at age 4: the `pick` rule (first crossing of the target, linear between
grid points; the lowest false-belief rate if the target is never reached), on cells that keep control >= .45 and
non-answers <= .35.

  python scripts/steer/pick_random_draw.py --draw 3010   -> data/steer/schedule_lc27b_at4ownR3010TP_wl78.json
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--draw", required=True)
ap.add_argument("--target", type=float, default=0.4348)
ap.add_argument("--a0", default="data/steer/calib_lc27b_at4nokla0-L24.json")
a = ap.parse_args()
c = json.load(open(f"data/steer/calib_lc27b_at4ownR{a.draw}T-L24.json"))
c.update({k: v for k, v in json.load(open(a.a0)).items() if k == "0.0|4"})
pts = sorted((float(k.split("|")[0]), v["fb"]["belief"]) for k, v in c.items()
             if k.endswith("|4") and v["control_reality"] >= .45 and v["fb"]["none"] <= .35)
al = None
for (a0, f0), (a1, f1) in zip(pts, pts[1:]):
    if f0 >= a.target >= f1:
        al = a0 if f0 == f1 else a0 + (a1 - a0) * (f0 - a.target) / (f0 - f1)
        break
lo = min(pts, key=lambda p: p[1])
if al is None:
    al = lo[0]
out = {"layer": 24, "schedule": {"4": {"alpha": round(al, 2), "fb_min": lo[1]}, "5-6": None, "7-8": None, "9-10": None},
       "note": f"trace-only random draw {a.draw}, run-1 model; age 4 only", "grid": pts}
json.dump(out, open(f"data/steer/schedule_lc27b_at4ownR{a.draw}TP_wl78.json", "w"), indent=1)
print("random", a.draw, "-> alpha", round(al, 2))
