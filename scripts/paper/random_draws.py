#!/usr/bin/env python3
"""Trace-only steering with the reality-bias direction r and with random directions, per run and draw (Table 39):
strength at 4 (and 5-6) from the schedules, the lowest false-belief accuracy on the calibration stories at 4 over the
strength grid, ToM-test level and false-belief items at 4 and 5-6, and W1 of the talk at 4 and 5-6 (every opening
the folder answered).

ToM test: same item sets as the main ToM tables.

  python scripts/paper/random_draws.py      -> data/generated/eng/paper/review_cpu/random_draws.{json,md}
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402
import review_replay_stats as RR  # noqa: E402

OUT = ROOT / "data/generated/eng/paper/review_cpu"
STEER = ROOT / "data/steer"
BINS = ["4", "5-6"]
F = "_frozen_1113/"
REF = F + "BALR_27b_at4own"          # fixes the items the model was given
NM = {"1": "27b_at4own", "2": "27b_at4nokl_s2own", "3": "27b_at4nokl_s3own"}
# (direction, run, ToM-test arm, calibration key, talk folder under data/generated/eng)
ROWS = [("r", "1", F + "pre1110/BALT_s0", NM["1"] + "T", "steer/q27_27b_at4ownT_steered"),
        ("r", "2", F + "pre1110/BALT_s2", NM["2"] + "T", "steer/q27_27b_at4nokl_s2ownT_steered"),
        ("r", "3", F + "BALT_27b_at4nokl_s3own", NM["3"] + "T", "steer/hfT_27b_at4nokl_s3ownT")]
ROWS += [("Draw 1", r, F + f"BALT_{NM[r]}R", NM[r] + "RT", t) for r, t in
         (("1", "steer/q27_27b_at4ownRT_steered"), ("2", "steer/hfT_27b_at4nokl_s2ownRT"), ("3", "steer/hfT_27b_at4nokl_s3ownRT"))]
ROWS += [(f"Draw {i}", "1", F + f"BALT_27b_at4ownR{d}", f"27b_at4ownR{d}T", f"steer/hfT_27b_at4ownR{d}T")
         for i, d in enumerate((3010, 3011, 3012, 3013), start=2)]
UNSTEERED = {"1": "HF_27b_at4nokl_s0", "2": "HF_27b_at4nokl_s2", "3": "HF_27b_at4nokl_s3"}
UNSTEERED_TALK = {"1": "steer/q27_27b_at4nokl_hf", "2": "steer/hf_27b_at4nokl_s2", "3": "steer/hf_27b_at4nokl_s3"}


def calib_min(key, b="4"):
    """lowest false-belief accuracy over the calibration grid at age b (merged file, or the per-draw file)"""
    p = STEER / f"calib_lc{key}P_L24.json"
    if not p.exists():
        p = STEER / f"calib_lc{key}-L24.json"
    d = json.loads(p.read_text())
    return min(v["fb"]["belief"] for k, v in d.items() if k.split("|")[1] == b)


def alpha(key, b):
    c = json.loads((STEER / f"schedule_lc{key}P_wl78.json").read_text())["schedule"].get(b)
    return c["alpha"] if c else None


def w1(folder, b):
    """W1 between the folder's turn lengths and the real children's, on every opening it answered"""
    X = RR.load(folder, b)
    if not X:
        return None
    return RR.w1(np.array([len(v["gen"]) for v in X.values()]), np.array([len(v["gold"]) for v in X.values()]))


def f2(x):
    return "--" if x is None else f"{x:.2f}".replace("0.", ".", 1)


def fa(x):
    return "--" if x is None else f"{x:g}"


def main():
    meta = RB.battery_meta()
    kids = RB.load_kids(meta)
    ref = RB.load_model(REF, meta)
    sets = {}
    for b in BINS:
        given = {q for ep in ref[b].values() for e in ep.values() for q in e}
        qs = RB.item_set(meta, kids[b], given)
        sets[b] = (qs, np.array([meta[q]["concept"].startswith("False Belief") for q in qs]))

    def tom(arm, b):
        m = RB.load_model(arm, meta)
        if b not in m:
            return None
        qs, fb = sets[b]
        r = RB.Mat(m[b], qs).rate()
        return {"level": float(np.nanmean(r)), "fb": float(np.nanmean(r[fb]))}

    J = {"children": {}, "unsteered": {}, "rows": []}
    for b in BINS:
        qs, fb = sets[b]
        cr = RB.child_mat(kids[b], qs).rate()
        J["children"][b] = {"level": float(np.nanmean(cr)), "fb": float(np.nanmean(cr[fb]))}
        u = [tom(a, b) for a in UNSTEERED.values()]
        J["unsteered"][b] = {"level": float(np.mean([x["level"] for x in u])), "fb": float(np.mean([x["fb"] for x in u])),
                             "w1": float(np.mean([w1(t, b) for t in UNSTEERED_TALK.values()]))}
    for dirn, run, arm, key, talk in ROWS:
        row = {"direction": dirn, "run": run, "arm": arm, "alpha": {b: alpha(key, b) for b in BINS},
               "calib_min_4": calib_min(key)}
        for b in BINS:
            row[b] = tom(arm, b)
            row[f"w1_{b}"] = w1(talk, b)
        J["rows"].append(row)
    L = ["# Trace-only steering: r against random directions, per run and draw (Table 39)", "",
         "| direction | run | alpha 4 | alpha 5-6 | calib. min 4 | level 4 | FB 4 | level 5-6 | FB 5-6 | W1 4 | W1 5-6 |",
         "|---|---|---|---|---|---|---|---|---|---|---|",
         "| Children | -- | -- | -- | -- | " + " | ".join(f2(J["children"][b][k]) for b in BINS for k in ("level", "fb")) + " | 0 | 0 |"]
    for r in J["rows"]:
        tm = [f2(r[b][k]) if r[b] else "--" for b in BINS for k in ("level", "fb")]
        L.append(f"| {r['direction']} | {r['run']} | {fa(r['alpha']['4'])} | {fa(r['alpha']['5-6'])} | {f2(r['calib_min_4'])} | "
                 + " | ".join(tm) + f" | {f2(r['w1_4'])} | {f2(r['w1_5-6'])} |")
    L += ["", "Unsteered model (mean of three runs): " + "; ".join(
        f"{b}: level {f2(J['unsteered'][b]['level'])}, FB {f2(J['unsteered'][b]['fb'])}, W1 {f2(J['unsteered'][b]['w1'])}" for b in BINS)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "random_draws.json").write_text(json.dumps(J, indent=1))
    (OUT / "random_draws.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
