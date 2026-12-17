#!/usr/bin/env python3
"""Talk per training run (Table 17): W1 (tokens) and the signed short-turn gap (share of turns of <= 2 tokens, model minus
children) at each age, for the unsteered model, trace-only and both-phase steering, the trace-only random direction and
training to fail by age. Steered variants use alpha 0 at 7-8 and 9-10, so they equal the unsteered model there ("=").

Talk folders are the ones run/05_talk.sh and run/06_baselines.sh write (data/generated/eng/steer/), scored with the
same helpers as review_replay_stats.py on every opening the folder answered.

  python scripts/paper/talk_per_run.py          (childsim env)
  -> data/generated/eng/paper/review_cpu/talk_per_run.{json,md}
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import review_replay_stats as RR  # noqa: E402

OUT = HERE.parents[1] / "data/generated/eng/paper/review_cpu"
SYSTEMS = [  # label, folders of runs 1 / 2 / 3, steered (alpha 0 at 7-8 and 9-10)
    ("No steering", ["steer/q27_27b_at4nokl_hf", "steer/hf_27b_at4nokl_s2", "steer/hf_27b_at4nokl_s3"], False),
    ("Trace only (ChildSim)", ["steer/q27_27b_at4ownT_steered", "steer/q27_27b_at4nokl_s2ownT_steered",
                               "steer/hfT_27b_at4nokl_s3ownT"], True),
    ("Both phases", ["steer/q27_27b_at4own_steered", "steer/q27_27b_at4nokl_s2own_steered",
                     "steer/q27_27b_at4nokl_s3own_steered"], True),
    ("Trace only, random direction", ["steer/q27_27b_at4ownRT_steered", "steer/hfT_27b_at4nokl_s2ownRT",
                                      "steer/hfT_27b_at4nokl_s3ownRT"], True),
    ("Training to fail by age", ["steer/hf_27b_at4g78_s0", "steer/hf_27b_at4g78_s2", "steer/hf_27b_at4g78_s3"], False),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    core = RR.rv.child_core(RR.BINS)
    J = {}
    L = ["# Talk per training run (Table 17)", "", "W1 (tokens) and signed ≤2 gap (model − children). =: same as no steering.", "",
         "| system | run | " + " | ".join(f"W1, {b} | ≤2, {b}" for b in RR.BINS) + " |", "|---|---|" + "---|---|" * len(RR.BINS)]
    for lab, dirs, steered in SYSTEMS:
        for r, d in enumerate(dirs, 1):
            cells = []
            for b in RR.BINS:
                if steered and b in ("7-8", "9-10"):
                    cells += ["=", "="]; continue
                X = RR.load(d, b)
                if not X:
                    cells += ["missing", "missing"]; continue
                st = RR.stats(RR.Arm(X, sorted(X), core[b]))
                J.setdefault(lab, {}).setdefault(str(r), {})[b] = st
                cells += [RR.f(st["w1"]), RR.sg(st["le2_gap"])]
            L.append(f"| {lab if r == 1 else ''} | {r} | " + " | ".join(cells) + " |")
    ch = {b: next(iter(J["No steering"].values()))[b]["child_tok"] for b in RR.BINS}
    L += ["", "Children's tokens per turn: " + " / ".join(f"{ch[b]:.2f}" for b in RR.BINS), ""]
    (OUT / "talk_per_run.json").write_text(json.dumps(J, indent=1))
    (OUT / "talk_per_run.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
