#!/usr/bin/env python3
"""(2026-11-20, added AFTER the results) Young-only training to fail (AT4gYO: ages 4 and 5-6 answered as in AT4g78, 7-8 and
9-10 all correct; training runs 0/2/3) against AT4g78, the child-style model at alpha 0, trace-only steering and the children,
at all four ages. Booklet: same item sets as review_booklet_stats (level, FB, other, debiased msd). Talk: replay against the
same slot's real child (W1 of turn length, |<=2-token gap|), slots common to every unit. At 7-8 and 9-10 the calibrated
trace-only strength is 0, so trace-only there is the alpha-0 run. Read-only on outputs; writes
data/train_runs/review_cpu/review1120_at4gyo.{md,json}.
  ~/anaconda3/bin/python scripts/paper/review1120_at4gyo.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402
import review_replay_stats as RR  # noqa: E402

FR = "_frozen_1113"
BOOK = {"alpha 0": {"0": "HF_27b_at4nokl_s0", "2": "HF_27b_at4nokl_s2", "3": "HF_27b_at4nokl_s3"},
        "trace-only": {"0": f"{FR}/pre1110/BALT_s0", "2": f"{FR}/pre1110/BALT_s2", "3": f"{FR}/BALT_27b_at4nokl_s3own"},
        "AT4g (all ages)": {s: f"HF_27b_at4g78_s{s}" for s in "023"},
        "AT4gYO (young only)": {s: f"HF_27b_at4gyo_s{s}" for s in "023"}}
TALK = {"alpha 0": {"0": "steer/q27_27b_at4nokl_hf", "2": "steer/hf_27b_at4nokl_s2", "3": "steer/hf_27b_at4nokl_s3"},
        "trace-only": {"0": "steer/q27_27b_at4ownT_steered", "2": "steer/q27_27b_at4nokl_s2ownT_steered", "3": "steer/hfT_27b_at4nokl_s3ownT"},
        "AT4g (all ages)": {s: f"steer/hf_27b_at4g78_s{s}" for s in "023"},
        "AT4gYO (young only)": {s: f"steer/hf_27b_at4gyo_s{s}" for s in "023"}}
OLD = ("7-8", "9-10")


def ms(v):
    v = np.asarray(v, float); return [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]


def main():
    meta, _ = RB.battery_meta(); kids = RB.load_kids(meta); ref = RB.load_model(RB.R["s0"], meta)
    J = {"booklet": {}, "talk": {}, "per_run": {"booklet": {}, "talk": {}}}
    L = ["# Young-only training to fail (AT4gYO), all ages — added 2026-11-20 after the results", "",
         "Values are mean ± SD over three training runs. At 7-8 and 9-10 trace-only = alpha 0 (calibrated strength 0).", "",
         "## Booklet", ""]
    for b in RB.BINS:
        given = {q for ep in ref[b].values() for e in ep.values() for q in e}
        qs = RB.item_set(meta, kids[b], given); fb = np.array([meta[q]["concept"].startswith("False Belief") for q in qs])
        cm = RB.child_mat(kids[b], qs); cr = cm.rate()
        J["booklet"][b] = {"children": {"level": float(np.nanmean(cr)), "fb": float(np.nanmean(cr[fb])), "other": float(np.nanmean(cr[~fb]))}}
        L += [f"### Age {b} ({len(qs)} items, {int(fb.sum())} FB)", "", "| arm | level | FB | other | msd |", "|---|---|---|---|---|",
              f"| children | {np.nanmean(cr):.3f} | {np.nanmean(cr[fb]):.3f} | {np.nanmean(cr[~fb]):.3f} | — |"]
        for a, d in BOOK.items():
            src = BOOK["alpha 0"] if (a == "trace-only" and b in OLD) else d
            rows = []
            for s, run in src.items():
                m = RB.load_model(run, meta)
                if b not in m:
                    continue
                M = RB.Mat(m[b], qs); r = M.rate(); st = RB.mstats(M, cm)
                rows.append((np.nanmean(r), np.nanmean(r[fb]), np.nanmean(r[~fb]), st["msd"]))
                J["per_run"]["booklet"][f"{a} s{s} {b}"] = dict(zip(("level", "fb", "other", "msd"), map(float, rows[-1])))
            R = np.array(rows)
            J["booklet"][b][a] = {k: ms(R[:, i]) for i, k in enumerate(("level", "fb", "other", "msd"))}
            L.append(f"| {a} | " + " | ".join(f"{R[:, i].mean():.3f} ± {R[:, i].std(ddof=1):.3f}" for i in range(4)) + " |")
        L.append("")
    L += ["## Talk (replay, against the same slot's real child)", ""]
    for b in RB.BINS:
        X = {}
        for a, d in TALK.items():
            src = TALK["alpha 0"] if (a == "trace-only" and b in OLD) else d
            for s, run in src.items():
                X[(a, s)] = RR.load(run, b)
        keys = sorted(set.intersection(*[set(v) for v in X.values()]))
        cl = np.array([len(X[("alpha 0", "0")][k]["gold"]) for k in keys])
        J["talk"][b] = {"n": len(keys), "child_tok": float(cl.mean()), "child_le2": float((cl <= 2).mean())}
        L += [f"### Age {b} ({len(keys)} common slots; child mean {cl.mean():.2f} tokens, ≤2 share {(cl <= 2).mean():.3f})", "",
              "| arm | tokens | ≤2 share | W1 | |≤2 gap| |", "|---|---|---|---|---|"]
        for a in TALK:
            rows = []
            for s in TALK[a]:
                g = np.array([len(X[(a, s)][k]["gen"]) for k in keys])
                rows.append((g.mean(), (g <= 2).mean(), RR.w1(g, cl), abs((g <= 2).mean() - (cl <= 2).mean())))
                J["per_run"]["talk"][f"{a} s{s} {b}"] = dict(zip(("tok", "le2", "w1", "abs_le2_gap"), map(float, rows[-1])))
            R = np.array(rows)
            J["talk"][b][a] = {k: ms(R[:, i]) for i, k in enumerate(("tok", "le2", "w1", "abs_le2_gap"))}
            L.append(f"| {a} | " + " | ".join(f"{R[:, i].mean():.3f} ± {R[:, i].std(ddof=1):.3f}" for i in range(4)) + " |")
        L.append("")
    L += ["## Per run", "", "| key | values |", "|---|---|"] + \
         [f"| {k} | {', '.join(f'{n} {v:.3f}' for n, v in d.items())} |" for sec in ("booklet", "talk") for k, d in J["per_run"][sec].items()]
    out = ROOT / "data/train_runs/review_cpu"
    (out / "review1120_at4gyo.md").write_text("\n".join(L) + "\n"); (out / "review1120_at4gyo.json").write_text(json.dumps(J, indent=1))
    print("\n".join(L[: L.index("## Per run")]))


if __name__ == "__main__":
    main()
