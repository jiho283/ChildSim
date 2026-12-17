#!/usr/bin/env python3
"""Handoff control, talk at age 4 (Tables 18 and 33): both-phase traces given as text to an unsteered answer pass,
against alpha 0, trace-only and both-phase steering on the same run (runs 1-3), with the same metrics as
review1117_talk.py (opening-paired bootstrap, |<=2 gap| and W1 against the same opening's real child); mean +- SD over
runs of the per-run differences.

  ~/anaconda3/bin/python scripts/paper/review1118_talk.py  -> data/train_runs/review_cpu/review1118_talk.{md,json}
"""
import json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
import review_replay_stats as RR  # noqa: E402

B = int(os.environ.get("REVIEW_B", 10000))
RUNS = {"0": {"alpha 0": "steer/q27_27b_at4nokl_hf", "trace-only": "steer/q27_27b_at4ownT_steered",
              "both-phase": "steer/q27_27b_at4own_steered", "transplant": "steer/hfXP_27b_at4own"},
        "2": {"alpha 0": "steer/hf_27b_at4nokl_s2", "trace-only": "steer/q27_27b_at4nokl_s2ownT_steered",
              "both-phase": "steer/q27_27b_at4nokl_s2own_steered", "transplant": "steer/hfXP_27b_at4nokl_s2own"},
        "3": {"alpha 0": "steer/hf_27b_at4nokl_s3", "trace-only": "steer/hfT_27b_at4nokl_s3ownT",
              "both-phase": "steer/q27_27b_at4nokl_s3own_steered", "transplant": "steer/hfXP_27b_at4nokl_s3own"}}


def level(X):
    keys = sorted(X)
    g = np.array([len(X[k]["gen"]) for k in keys]); c = np.array([len(X[k]["gold"]) for k in keys])
    return {"n": len(keys), "tok": float(g.mean()), "child_tok": float(c.mean()), "le2_gap": float((g <= 2).mean() - (c <= 2).mean()),
            "w1": float(RR.w1(g, c)), "empty": int((g == 0).sum())}


def diff(X, Y, rng):
    keys = sorted(set(X) & set(Y))
    xl = np.array([len(X[k]["gen"]) for k in keys]); yl = np.array([len(Y[k]["gen"]) for k in keys])
    cl = np.array([len(X[k]["gold"]) for k in keys])

    def d(i):
        return (abs((xl[i] <= 2).mean() - (cl[i] <= 2).mean()) - abs((yl[i] <= 2).mean() - (cl[i] <= 2).mean()),
                RR.w1(xl[i], cl[i]) - RR.w1(yl[i], cl[i]))
    pt = d(np.arange(len(keys)))
    bs = np.array([d(rng.integers(0, len(keys), len(keys))) for _ in range(B)])
    q = lambda j: (float(np.quantile(bs[:, j], .025)), float(np.quantile(bs[:, j], .975)))  # noqa: E731
    return {"n": len(keys), "le2": pt[0], "le2_ci": q(0), "w1": pt[1], "w1_ci": q(1)}


def main():
    rng = np.random.default_rng(0)
    J = {"transplant": {}}
    L = ["# Handoff control: talk at age 4", ""]
    L += ["## Transplant: both-phase trace, unsteered answer pass", "",
          "| run | arm | n | tokens (child) | ≤2 gap | W1 |", "|---|---|---|---|---|---|"]
    per = {}
    for s, arms in RUNS.items():
        raw = {a: RR.load(d, "4") for a, d in arms.items()}
        for a, X in raw.items():
            if X:
                st = level(X); J["transplant"].setdefault(s, {})[a] = st
                L.append(f"| {s} | {a} | {st['n']} | {st['tok']:.2f} ({st['child_tok']:.2f}) | {st['le2_gap']:+.2f} | {st['w1']:.2f} |")
        if raw.get("transplant"):
            for y in ("alpha 0", "trace-only", "both-phase"):
                dd = diff(raw["transplant"], raw[y], rng)
                J["transplant"][s][f"transplant − {y}"] = dd
                per.setdefault(y, []).append(dd)
    L += ["", "| comparison | run | n | |≤2 gap| diff [95% CI] | W1 diff [95% CI] |", "|---|---|---|---|---|"]
    for s in RUNS:
        for y in ("alpha 0", "trace-only", "both-phase"):
            dd = J["transplant"].get(s, {}).get(f"transplant − {y}")
            if dd:
                L.append(f"| transplant − {y} | {s} | {dd['n']} | {dd['le2']:+.2f} [{dd['le2_ci'][0]:+.2f}, {dd['le2_ci'][1]:+.2f}] | "
                         f"{dd['w1']:+.2f} [{dd['w1_ci'][0]:+.2f}, {dd['w1_ci'][1]:+.2f}] |")
    L += ["", "| comparison | runs | W1 diff mean ± SD | |≤2 gap| diff mean ± SD |", "|---|---|---|---|"]
    for y, v in per.items():
        w = np.array([x["w1"] for x in v]); g = np.array([x["le2"] for x in v])
        sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else float("nan")  # noqa: E731
        J.setdefault("summary", {})[f"transplant − {y}"] = {"runs": len(v), "w1_mean": float(w.mean()), "w1_sd": sd(w),
                                                            "le2_mean": float(g.mean()), "le2_sd": sd(g)}
        L.append(f"| transplant − {y} | {len(v)} | {w.mean():+.2f} ± {sd(w):.2f} | {g.mean():+.2f} ± {sd(g):.2f} |")
    out = ROOT / "data/train_runs/review_cpu"
    out.mkdir(parents=True, exist_ok=True)
    (out / "review1118_talk.md").write_text("\n".join(L) + "\n")
    (out / "review1118_talk.json").write_text(json.dumps(J, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
