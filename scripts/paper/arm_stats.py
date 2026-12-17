#!/usr/bin/env python3
"""Per-arm levels used by the appendix tables that have no comparison in them (prompting baselines, turns-only model,
model size): talk on the replay openings and ToM level on the ToM test, per age, with the same helpers and item sets as
the main analyses (review_replay_stats.py, review_booklet_stats.py).

  python scripts/paper/arm_stats.py \
      --talk "turns-only 1=steer/hf_27b_sft_s0" "Qwen base, age prompt=steer/hf_27b_base_age" \
      --book "Qwen base, age prompt=HF_27b_base_age" "Qwen base, ability prompt=HF_27b_base_ability" \
      --json-out data/generated/eng/paper/review_cpu/arm_stats.json

Talk dirs are relative to data/generated/eng, ToM-test arms to data/generated/eng/saxe. Talk fields: tokens per turn
(tok), the children's (child_tok), |delta| (absd), share of turns of <= 2 tokens (le2) and its gap to the children,
W1 between the length distributions, and core-vocabulary rho. ToM fields: level (mean pass rate over the test items
the children answered at that age) and the false-belief items' rate.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import review_booklet_stats as RB  # noqa: E402
import review_replay_stats as RR  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--talk", nargs="*", default=[], help="LABEL=DIR under data/generated/eng")
    ap.add_argument("--book", nargs="*", default=[], help="LABEL=ARM under data/generated/eng/saxe")
    ap.add_argument("--ref", default="BALR_27b_at4own", help="ToM-test arm that fixes the item set (the items the model was given)")
    ap.add_argument("--bins", nargs="+", default=RB.BINS)
    ap.add_argument("--json-out")
    a = ap.parse_args()
    J = {"talk": {}, "tom": {}}
    if a.talk:
        core = RR.rv.child_core(RR.BINS)
        for b in a.bins:
            J["talk"][b] = {}
            for spec in a.talk:
                lab, d = spec.split("=", 1)
                s = RR.load(d, b)
                if s:
                    J["talk"][b][lab] = RR.stats(RR.Arm(s, sorted(s), core[b]))
                    v = J["talk"][b][lab]
                    print(f"talk {b:5s} {lab:40s} tok {v['tok']:.2f} (child {v['child_tok']:.2f})  |d| {v['absd']:.2f}  "
                          f"<=2 {v['le2']:.2f} (gap {v['le2_gap']:+.2f})  W1 {v['w1']:.2f}  core rho {v['core_rho']:.2f}")
    if a.book:
        meta = RB.battery_meta(); kids = RB.load_kids(meta); ref = RB.load_model(a.ref, meta)
        for b in a.bins:
            given = {q for ep in ref[b].values() for e in ep.values() for q in e}
            qs = RB.item_set(meta, kids[b], given)
            fb = np.array([meta[x]["concept"].startswith("False Belief") for x in qs])
            J["tom"][b] = {}
            for spec in a.book:
                lab, run = spec.split("=", 1)
                m = RB.load_model(run, meta)
                if not m.get(b):
                    continue
                rate = RB.Mat(m[b], qs).rate()
                J["tom"][b][lab] = {"level": float(np.nanmean(rate)), "fb": float(np.nanmean(rate[fb]))}
                print(f"tom  {b:5s} {lab:40s} level {np.nanmean(rate):.3f}  false belief {np.nanmean(rate[fb]):.3f}")
    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(json.dumps(J, indent=1))


if __name__ == "__main__":
    main()
