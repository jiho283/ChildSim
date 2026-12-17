#!/usr/bin/env python3
"""(2026-11-17 review round) Talk cost of answer-only steering at fixed low strengths (α 8, 16; age 4; seed 0), against the
unsteered child-style model, trace-only and answer-only at α 24, on the same replay slots. Slot-paired bootstrap as in
review_short_cpu.py (|≤2 gap| and W1 differences, 95% CI). Writes data/train_runs/review_cpu/review1117_talk.{md,json}.
"""
import json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
import review_replay_stats as RR  # noqa: E402

ARMS = {"alpha 0": "steer/q27_27b_at4nokl_hf", "trace-only": "steer/q27_27b_at4ownT_steered",
        "both-phase": "steer/q27_27b_at4own_steered", "answer-only α24": "steer/hfA_27b_at4ownA",
        "answer-only α16": "steer/hfA16_27b_at4own", "answer-only α8": "steer/hfA8_27b_at4own"}
B = int(os.environ.get("REVIEW_B", 10000))


def main():
    rng = np.random.default_rng(0)
    raw = {a: RR.load(d, "4") for a, d in ARMS.items()}
    raw = {a: v for a, v in raw.items() if v}
    L = ["# Answer-only steering at fixed low strengths, age 4, seed 0 (added 2026-11-17, after the results)", "",
         "| arm | n | tokens (child) | ≤2 gap | W1 | no turn |", "|---|---|---|---|---|---|"]
    J = {"levels": {}, "diff": {}}
    for a, X in raw.items():
        keys = sorted(X)
        g = np.array([len(X[k]["gen"]) for k in keys]); c = np.array([len(X[k]["gold"]) for k in keys])
        empty = int((g == 0).sum())
        st = {"n": len(keys), "tok": float(g.mean()), "child_tok": float(c.mean()), "le2_gap": float((g <= 2).mean() - (c <= 2).mean()),
              "w1": float(RR.w1(g, c)), "empty": empty}
        J["levels"][a] = st
        L.append(f"| {a} | {st['n']} | {st['tok']:.2f} ({st['child_tok']:.2f}) | {st['le2_gap']:+.2f} | {st['w1']:.2f} | {empty} |")
    L += ["", "| comparison | n | |≤2 gap| diff [95% CI] | W1 diff [95% CI] |", "|---|---|---|---|"]
    for x in [a for a in raw if a != "alpha 0"]:
        y = "alpha 0"
        X, Y = raw[x], raw[y]
        keys = sorted(set(X) & set(Y))
        xl = np.array([len(X[k]["gen"]) for k in keys]); yl = np.array([len(Y[k]["gen"]) for k in keys])
        cl = np.array([len(X[k]["gold"]) for k in keys])

        def d(i):
            return (abs((xl[i] <= 2).mean() - (cl[i] <= 2).mean()) - abs((yl[i] <= 2).mean() - (cl[i] <= 2).mean()),
                    RR.w1(xl[i], cl[i]) - RR.w1(yl[i], cl[i]))
        pt = d(np.arange(len(keys)))
        bs = np.array([d(rng.integers(0, len(keys), len(keys))) for _ in range(B)])
        cg = (float(np.quantile(bs[:, 0], .025)), float(np.quantile(bs[:, 0], .975)))
        cw = (float(np.quantile(bs[:, 1], .025)), float(np.quantile(bs[:, 1], .975)))
        J["diff"][f"{x} − {y}"] = {"n": len(keys), "le2": pt[0], "le2_ci": cg, "w1": pt[1], "w1_ci": cw}
        L.append(f"| {x} − {y} | {len(keys)} | {pt[0]:+.2f} [{cg[0]:+.2f}, {cg[1]:+.2f}] | {pt[1]:+.2f} [{cw[0]:+.2f}, {cw[1]:+.2f}] |")
    out = ROOT / "data/train_runs/review_cpu"
    out.mkdir(parents=True, exist_ok=True)
    (out / "review1117_talk.md").write_text("\n".join(L) + "\n")
    (out / "review1117_talk.json").write_text(json.dumps(J, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
