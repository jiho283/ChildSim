#!/usr/bin/env python3
"""Age-4 talk of the further variants (Table 18), on the same openings, with an opening-paired bootstrap (|<=2 gap| and
W1 differences, 95% CI):
  - answer-only steering at alpha 8, 16 and 24 and trace-only steering, run 1, against the unsteered model of run 1;
  - random directions in the trace (the draws of runs 1-3 and four further draws on run 1), each against trace-only
    steering of its own run (W1 difference).
Each block has its own random stream (seed 0). REVIEW_B sets the resamples (default 10,000).
Writes data/train_runs/review_cpu/review1117_talk.{md,json}.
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
# random directions in the trace: (label, run, folder); reference = trace-only steering of the same run
TRACE = {"1": "steer/q27_27b_at4ownT_steered", "2": "steer/q27_27b_at4nokl_s2ownT_steered", "3": "steer/hfT_27b_at4nokl_s3ownT"}
RANDOM = [("Draw of run 1", "1", "steer/q27_27b_at4ownRT_steered")] + \
         [(f"Further draw {c} ({d})", "1", f"steer/hfT_27b_at4ownR{d}T") for c, d in zip("abcd", (3010, 3011, 3012, 3013))] + \
         [("Draw of run 2", "2", "steer/hfT_27b_at4nokl_s2ownRT"), ("Draw of run 3", "3", "steer/hfT_27b_at4nokl_s3ownRT")]


def level(X):
    keys = sorted(X)
    g = np.array([len(X[k]["gen"]) for k in keys]); c = np.array([len(X[k]["gold"]) for k in keys])
    return {"n": len(keys), "tok": float(g.mean()), "child_tok": float(c.mean()), "le2_gap": float((g <= 2).mean() - (c <= 2).mean()),
            "w1": float(RR.w1(g, c)), "empty": int((g == 0).sum())}


def random_dirs(L, J):
    rng = np.random.default_rng(0)
    L += ["", "## Random directions in the trace (reference: trace-only steering of the same run)", "",
          "| draw | run | n | tokens (child) | ≤2 gap | W1 | reference W1 | W1 diff [95% CI] |", "|---|---|---|---|---|---|---|---|"]
    J["random"] = {}
    for lab, run, d in RANDOM:
        X, Y = RR.load(d, "4"), RR.load(TRACE[run], "4")
        if not X or not Y:
            continue
        st, ref = level(X), level(Y)
        keys = sorted(set(X) & set(Y))
        xl = np.array([len(X[k]["gen"]) for k in keys]); yl = np.array([len(Y[k]["gen"]) for k in keys])
        cl = np.array([len(X[k]["gold"]) for k in keys])

        def d1(i):
            return RR.w1(xl[i], cl[i]) - RR.w1(yl[i], cl[i])
        pt = float(d1(np.arange(len(keys))))
        bs = np.array([d1(rng.integers(0, len(keys), len(keys))) for _ in range(B)])
        ci = (float(np.quantile(bs, .025)), float(np.quantile(bs, .975)))
        J["random"][lab] = {"run": run, **st, "ref_w1": ref["w1"], "n_paired": len(keys), "w1_diff": pt, "w1_diff_ci": ci}
        L.append(f"| {lab} | {run} | {st['n']} | {st['tok']:.2f} ({st['child_tok']:.2f}) | {st['le2_gap']:+.2f} | {st['w1']:.2f} | "
                 f"{ref['w1']:.2f} | {pt:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] |")
    n0 = sum(v["w1_diff_ci"][0] > 0 or v["w1_diff_ci"][1] < 0 for v in J["random"].values())
    L += ["", f"Intervals excluding 0: {n0} of {len(J['random'])}."]


def main():
    rng = np.random.default_rng(0)
    raw = {a: RR.load(d, "4") for a, d in ARMS.items()}
    raw = {a: v for a, v in raw.items() if v}
    L = ["# Age-4 talk of further variants (Table 18)", "", "## Answer-only steering by strength, run 1 (reference: no steering, run 1)", "",
         "| arm | n | tokens (child) | ≤2 gap | W1 | no turn |", "|---|---|---|---|---|---|"]
    J = {"levels": {}, "diff": {}}
    for a, X in raw.items():
        st = level(X)
        J["levels"][a] = st
        L.append(f"| {a} | {st['n']} | {st['tok']:.2f} ({st['child_tok']:.2f}) | {st['le2_gap']:+.2f} | {st['w1']:.2f} | {st['empty']} |")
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
    random_dirs(L, J)
    out = ROOT / "data/train_runs/review_cpu"
    out.mkdir(parents=True, exist_ok=True)
    (out / "review1117_talk.md").write_text("\n".join(L) + "\n")
    (out / "review1117_talk.json").write_text(json.dumps(J, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
