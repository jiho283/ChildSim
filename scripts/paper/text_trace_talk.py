#!/usr/bin/env python3
"""Talk under the text intervention (Appendix F.6): a sentence written into the trace (three runs) and, on run 1, the ToM
lines of the ability prompt written into the trace. Per age (4, 5-6): tokens per turn, <=2 gap and W1 per run, mean +- SD
over runs, and for run 1 the W1 difference to the unsteered model of run 1 on the openings all three systems answered,
with an opening bootstrap (2,000; one random stream, seed 0, in the order printed).

  python scripts/paper/text_trace_talk.py   -> data/generated/eng/paper/review_cpu/text_trace_talk.{md,json}
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import review_replay_stats as RR  # noqa: E402

BINS = ["4", "5-6"]
UNSTEERED = "steer/q27_27b_at4nokl_hf"           # run 1
TRACE_ONLY = "steer/q27_27b_at4ownT_steered"     # run 1; its openings also bound the paired comparison
ARMS = {"ability-prompt ToM lines in the trace": {"1": "steer/hfXA_27b_at4own"},
        "sentence in the trace": {"1": "steer/hfX_27b_at4own", "2": "steer/hfX_27b_at4nokl_s2own", "3": "steer/hfX_27b_at4nokl_s3own"}}
B = 2000


def ci(v):
    v = np.sort(np.asarray(v)); return [float(v[int(.025 * len(v))]), float(v[int(.975 * len(v)) - 1])]


def main():
    rng = np.random.default_rng(0)
    J = {"levels": {}, "diff": {}}
    L = ["# Text intervention: talk (Appendix F.6)", "", "| system | run | age | n | tokens (child) | ≤2 gap | W1 |", "|---|---|---|---|---|---|---|"]
    D = ["", "## Run 1 minus the unsteered model of run 1: W1 difference [95% CI]", "", "| system | age | n | W1 diff [95% CI] |", "|---|---|---|---|"]
    S = ["", "## Mean ± SD over runs", "", "| system | runs | " + " | ".join(f"W1, {b}" for b in BINS) + " |", "|---|---|---|---|"]
    for b in BINS:
        core = RR.rv.child_core([b])[b]
        r, a0 = RR.load(TRACE_ONLY, b), RR.load(UNSTEERED, b)
        for lab, runs in ARMS.items():
            for run, d in runs.items():
                x = RR.load(d, b)
                if not x:
                    continue
                st = RR.stats(RR.Arm(x, sorted(x), core))
                J["levels"].setdefault(lab, {}).setdefault(run, {})[b] = st
                L.append(f"| {lab} | {run} | {b} | {st['n']} | {st['tok']:.2f} ({st['child_tok']:.2f}) | {st['le2_gap']:+.2f} | {st['w1']:.2f} |")
                if run != "1":
                    continue
                keys = sorted(set(x) & set(r) & set(a0))
                X, Z = RR.Arm(x, keys, core), RR.Arm(a0, keys, core)
                w = lambda A, rows: RR.w1(A.ml[rows], A.cl[rows])  # noqa: E731
                dz = []
                for _ in range(B):
                    rows = rng.integers(0, len(keys), len(keys))
                    dz.append(w(X, rows) - w(Z, rows))
                al = np.arange(len(keys)); pt = float(w(X, al) - w(Z, al)); c = ci(dz)
                J["diff"].setdefault(lab, {})[b] = {"n": len(keys), "w1_diff": pt, "ci": c}
                D.append(f"| {lab} | {b} | {len(keys)} | {pt:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}] |")
    for lab, runs in J["levels"].items():
        cells = []
        for b in BINS:
            v = [runs[k][b]["w1"] for k in runs if b in runs[k]]
            cells.append(f"{np.mean(v):.2f}" if len(v) == 1 else f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}")
        S.append(f"| {lab} | {len(runs)} | " + " | ".join(cells) + " |")
    L += D + S
    RR.OUT.mkdir(parents=True, exist_ok=True)
    (RR.OUT / "text_trace_talk.json").write_text(json.dumps(J, indent=1))
    (RR.OUT / "text_trace_talk.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
