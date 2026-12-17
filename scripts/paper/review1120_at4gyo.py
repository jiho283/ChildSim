#!/usr/bin/env python3
"""Training to fail by age at all four ages (Tables 1, 13 and 36): the three variants (every age with varied reasons,
AT4g78, runs 0/2/3; every age with reality reasons, AT4gR78, run 0; young ages only, AT4gYO, runs 0/2/3) against the
children, the unsteered child-style model and trace-only steering.
  ToM test: level and false-belief items, mean +- SD over runs, on the item sets of review_booklet_stats.py.
  Talk: tokens per turn on the openings every unit answered (Appendix G.3 text); W1 is in at4g_tables.py.
At 7-8 and 9-10 the calibrated trace-only strength is 0, so trace-only there is the unsteered run.

  python scripts/paper/review1120_at4gyo.py  -> data/train_runs/review_cpu/review1120_at4gyo.{md,json}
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
        "AT4gR (all ages, reality reasons)": {"0": "HF_27b_at4gR78_s0"},
        "AT4gYO (young only)": {s: f"HF_27b_at4gyo_s{s}" for s in "023"}}
TALK = {"alpha 0": {"0": "steer/q27_27b_at4nokl_hf", "2": "steer/hf_27b_at4nokl_s2", "3": "steer/hf_27b_at4nokl_s3"},
        "trace-only": {"0": "steer/q27_27b_at4ownT_steered", "2": "steer/q27_27b_at4nokl_s2ownT_steered", "3": "steer/hfT_27b_at4nokl_s3ownT"},
        "AT4g (all ages)": {s: f"steer/hf_27b_at4g78_s{s}" for s in "023"},
        "AT4gYO (young only)": {s: f"steer/hf_27b_at4gyo_s{s}" for s in "023"}}
OLD = ("7-8", "9-10")


def ms(v):
    v = np.asarray(v, float); return [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]


def fms(m):
    return f"{m[0]:.3f} ± {m[1]:.3f}"


def main():
    meta = RB.battery_meta(); kids = RB.load_kids(meta); ref = RB.load_model(RB.R["s0"], meta)
    J = {"booklet": {}, "talk": {}}
    L = ["# Training to fail by age, all ages", "",
         "Values are mean ± SD over training runs (reality reasons: one run). At 7-8 and 9-10 trace-only = alpha 0.", "",
         "## ToM test", ""]
    for b in RB.BINS:
        given = {q for ep in ref[b].values() for e in ep.values() for q in e}
        qs = RB.item_set(meta, kids[b], given); fb = np.array([meta[q]["concept"].startswith("False Belief") for q in qs])
        cr = RB.child_mat(kids[b], qs).rate()
        J["booklet"][b] = {"children": {"level": float(np.nanmean(cr)), "fb": float(np.nanmean(cr[fb]))}}
        L += [f"### Age {b} ({len(qs)} items, {int(fb.sum())} FB)", "", "| arm | runs | level | FB |", "|---|---|---|---|",
              f"| children | — | {np.nanmean(cr):.3f} | {np.nanmean(cr[fb]):.3f} |"]
        for a, d in BOOK.items():
            src = BOOK["alpha 0"] if (a == "trace-only" and b in OLD) else d
            rows = []
            for run in src.values():
                m = RB.load_model(run, meta)
                if b in m:
                    r = RB.Mat(m[b], qs).rate(); rows.append((np.nanmean(r), np.nanmean(r[fb])))
            if not rows:
                L.append(f"| {a} | 0 | missing | |"); continue
            R = np.array(rows)
            J["booklet"][b][a] = {"level": ms(R[:, 0]), "fb": ms(R[:, 1]), "runs": len(rows)}
            L.append(f"| {a} | {len(rows)} | {fms(J['booklet'][b][a]['level'])} | {fms(J['booklet'][b][a]['fb'])} |")
        L.append("")
    L += ["## Talk: tokens per turn on the openings every unit answered", "", "| age | openings | children | " + " | ".join(TALK) + " |",
          "|---|---|---|" + "---|" * len(TALK)]
    for b in RB.BINS:
        X = {}
        for a, d in TALK.items():
            src = TALK["alpha 0"] if (a == "trace-only" and b in OLD) else d
            for s, run in src.items():
                X[(a, s)] = RR.load(run, b)
        keys = sorted(set.intersection(*[set(v) for v in X.values()]))
        cl = np.array([len(X[("alpha 0", "0")][k]["gold"]) for k in keys])
        J["talk"][b] = {"n": len(keys), "child_tok": float(cl.mean())}
        for a in TALK:
            J["talk"][b][a] = ms([np.mean([len(X[(a, s)][k]["gen"]) for k in keys]) for s in TALK[a]])
        L.append(f"| {b} | {len(keys)} | {cl.mean():.2f} | " + " | ".join(f"{J['talk'][b][a][0]:.2f} ± {J['talk'][b][a][1]:.2f}" for a in TALK) + " |")
    out = ROOT / "data/train_runs/review_cpu"
    out.mkdir(parents=True, exist_ok=True)
    (out / "review1120_at4gyo.md").write_text("\n".join(L) + "\n"); (out / "review1120_at4gyo.json").write_text(json.dumps(J, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
