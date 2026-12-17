#!/usr/bin/env python3
"""ToM-test level and false-belief items at 4 and 5-6, per training run, for every steered system (Table F3, the
ToM-test columns; Table F7, the ToM-test rows). Same item sets as the main ToM tables: T0 coded items answered by >= 8
children of that age, among the items the model was given; FB = items whose concept starts with "False Belief".

  python scripts/paper/steer_transfer.py      -> data/generated/eng/paper/review_cpu/steer_transfer.{json,md}
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402

OUT = ROOT / "data/generated/eng/paper/review_cpu"
BINS = ["4", "5-6"]
F = "_frozen_1113/"
REF = F + "BALR_27b_at4own"          # fixes the items the model was given
ARMS = {  # system -> {run: ToM-test arm}
    "Trace only (ChildSim)": {"1": F + "pre1110/BALT_s0", "2": F + "pre1110/BALT_s2", "3": F + "BALT_27b_at4nokl_s3own"},
    "Both phases": {"1": F + "BALR_27b_at4own", "2": F + "BALR_27b_at4nokl_s2own", "3": F + "BALR_27b_at4nokl_s3own"},
    "Both phases, matched": {"2": F + "BALM_27b_at4nokl_s2own", "3": F + "BALM_27b_at4nokl_s3own"},
    "Answer only": {"1": F + "BALA_27b_at4own"},
    "Text in trace, no steering": {"1": F + "BALX_27b_at4own", "2": F + "BALX_27b_at4nokl_s2own", "3": F + "BALX_27b_at4nokl_s3own"},
    "Ability lines in trace, no steering": {"1": F + "BALXA_27b_at4own"},
}


def f2(x):
    return f"{x:.2f}".replace("0.", ".", 1)


def main():
    meta, _ = RB.battery_meta()
    kids = RB.load_kids(meta)
    ref = RB.load_model(REF, meta)
    J = {}
    for b in BINS:
        given = {q for ep in ref[b].values() for e in ep.values() for q in e}
        qs = RB.item_set(meta, kids[b], given)
        fb = np.array([meta[q]["concept"].startswith("False Belief") for q in qs])
        J[b] = {"items": len(qs), "fb_items": int(fb.sum())}
        for sysname, runs in ARMS.items():
            for run, arm in runs.items():
                m = RB.load_model(arm, meta)
                if b not in m:
                    raise SystemExit(f"{arm} has no age {b}")
                r = RB.Mat(m[b], qs).rate()
                J[b].setdefault(sysname, {})[run] = {"level": float(np.nanmean(r)), "fb": float(np.nanmean(r[fb]))}
    L = ["# ToM test per training run for the steered systems (Tables F3, F7)", "",
         "Level: mean pass rate over the items; FB: false-belief items. Values: run 1 / run 2 / run 3 (the runs each system has).", "",
         "| system | level 4 | FB 4 | level 5-6 | FB 5-6 |", "|---|---|---|---|---|"]
    for sysname, runs in ARMS.items():
        cells = [" / ".join(f2(J[b][sysname][r][k]) for r in runs) for b in BINS for k in ("level", "fb")]
        L.append(f"| {sysname} | " + " | ".join(cells) + " |")
    L += ["", "Items: " + ", ".join(f"{b}: {J[b]['items']} ({J[b]['fb_items']} false belief)" for b in BINS)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "steer_transfer.json").write_text(json.dumps(J, indent=1))
    (OUT / "steer_transfer.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
