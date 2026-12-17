#!/usr/bin/env python3
"""(2026-11-15) Booklet levels at all four ages for the arms that were PENDING in the long paper: AT4g78 (3 training runs),
AT4gR78 (1 run), the child-style model at 7-8 / 9-10 (3 runs) and the Qwen base prompts at 7-8 / 9-10. Same item sets as
review_booklet_stats (T0 items asked at that age and answered by >= 8 children). Level, FB-item mean, other-item mean,
item rho and debiased msd against the children. Read-only on outputs; writes review_cpu/levels_1115.{md,json}.
  ~/anaconda3/bin/python scripts/paper/review_levels_1115.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402

ARMS = {"AT4g": {s: f"HF_27b_at4g78_s{s}" for s in "023"}, "AT4gR": {"0": "HF_27b_at4gR78_s0"},
        "child-style alpha 0": {"0": "HF_27b_at4nokl_s0", "2": "HF_27b_at4nokl_s2", "3": "HF_27b_at4nokl_s3"},
        "trace-only (frozen)": {"0": "_frozen_1113/pre1110/BALT_s0", "2": "_frozen_1113/pre1110/BALT_s2", "3": "_frozen_1113/BALT_27b_at4nokl_s3own"},
        # both-phase arms as assembled by run/04 (assemble_arm.py --alpha0): steered at 4 and 5-6, alpha 0 at 7-8 and 9-10
        "both-phase": {"0": "BALR_27b_at4own", "2": "BALR_27b_at4nokl_s2own", "3": "BALR_27b_at4nokl_s3own"},
        "Qwen base age prompt": {"-": "HF_27b_base_age"}, "Qwen base ability prompt": {"-": "HF_27b_base_ability"}}


def main():
    meta, _ = RB.battery_meta(); kids = RB.load_kids(meta)
    ref = RB.load_model(RB.R["s0"], meta)
    mods = {(a, s): RB.load_model(run, meta) for a, d in ARMS.items() for s, run in d.items()}
    J, L = {}, ["# Booklet levels, all ages (2026-11-15)", ""]
    for b in RB.BINS:
        given = {q for ep in ref[b].values() for e in ep.values() for q in e}
        qs = RB.item_set(meta, kids[b], given); fb = np.array([meta[q]["concept"].startswith("False Belief") for q in qs])
        cm = RB.child_mat(kids[b], qs); cr = cm.rate()
        L += [f"## Age {b} ({len(qs)} items, {int(fb.sum())} FB); children level {np.nanmean(cr):.3f}, FB {np.nanmean(cr[fb]):.3f}", "",
              "| arm | run | level | FB | other | ρ | msd |", "|---|---|---|---|---|---|---|"]
        J[b] = {"children": float(np.nanmean(cr))}
        for (a, s), m in mods.items():
            if b not in m:
                L.append(f"| {a} | {s} | missing | | | | |"); continue
            M = RB.Mat(m[b], qs); r = M.rate(); st = RB.mstats(M, cm)
            J[b][f"{a} {s}"] = {"level": float(np.nanmean(r)), "fb": float(np.nanmean(r[fb])), "other": float(np.nanmean(r[~fb])),
                                "rho": st["rho"], "msd": st["msd"]}
            L.append(f"| {a} | {s} | {np.nanmean(r):.3f} | {np.nanmean(r[fb]):.3f} | {np.nanmean(r[~fb]):.3f} | {st['rho']:.2f} | {st['msd']:.4f} |")
        for a, d in ARMS.items():
            v = [J[b][f"{a} {s}"]["level"] for s in d if f"{a} {s}" in J[b]]
            if len(v) > 1:
                L.append(f"| **{a} mean ± SD** | {len(v)} | {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f} | | | | |")
        L.append("")
    (RB.OUT / "levels_1115.json").write_text(json.dumps(J, indent=1))
    (RB.OUT / "levels_1115.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
