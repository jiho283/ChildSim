#!/usr/bin/env python3
"""Text-in-trace control: per age, the written level (L1-L3) whose calibration false-belief rate is closest to the
target among levels that keep control >= .45 and non-answers <= .35 (the lowest one if none reaches the target).

  python scripts/steer/pick_trace_text.py --key 27b_at4own
  -> data/steer/trace_text_pick_27b_at4own.json, data/steer/trace_text_picked_27b_at4own.json
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True)
ap.add_argument("--target4", type=float, default=0.4348)
ap.add_argument("--target56", type=float, default=0.69)
a = ap.parse_args()
pick, txt = {}, {}
for b, t in (("4", a.target4), ("5-6", a.target56)):
    rows = []
    for i, lv in enumerate(("L1", "L2", "L3")):
        f = f"data/steer/calib_lctx{lv}_{a.key}-L24.json"
        if not os.path.exists(f):
            continue
        r = json.load(open(f))[f"0.0|{b}"]
        if r["control_reality"] >= .45 and r["fb"]["none"] <= .35:
            rows.append((lv, i, r["fb"]["belief"]))
    if not rows:
        print(f"no usable text level for {a.key} {b}")
        continue
    reach = [x for x in rows if x[2] <= t]
    lv = (min(rows, key=lambda x: (abs(x[2] - t), x[1])) if reach else min(rows, key=lambda x: (x[2], x[1])))[0]
    pick[b] = lv
    txt[b] = json.load(open(f"data/steer/trace_text_{lv}.json"))[b]
    print(a.key, b, "->", lv)
json.dump(pick, open(f"data/steer/trace_text_pick_{a.key}.json", "w"), indent=1)
json.dump(txt, open(f"data/steer/trace_text_picked_{a.key}.json", "w"), indent=1)
