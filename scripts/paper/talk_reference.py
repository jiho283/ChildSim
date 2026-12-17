#!/usr/bin/env python3
"""Talk reference values (Table 16) and turn-length shares of the prompting baselines (Table 12), on the talk-test openings.

  Table 16  per age: number of openings; W1 and |<=2 gap| that a perfect simulator scores (its turns drawn with
            replacement from the children's own turns on these openings, 10,000 draws, mean [2.5th, 97.5th percentile]);
            |delta| of a child of the same age (the children's turns shuffled across openings, 2,000 permutations);
            vocabulary rho between two random halves of the children's turns (core words, 2,000 splits);
            the children's tokens per turn. Each quantity has its own random stream (seed 0).
            At ages 4 and 5-6 the two perfect-simulator rows are taken from review_short_cpu.py (key "floor" of
            final_1118.json, written earlier in run/07_tables.sh), so that Table 16 and Table 1 print the same values;
            the same simulator is computed here when that file is missing.
  Table 12  shares of turns of 1-2 / 3-5 / 6 or more tokens for the children and the prompting baselines, on the
            openings that all of them answered (turns-only model: mean of its three training runs).

The openings and the children's turns are read from the unsteered run-1 talk folder (every opening of every age).

  python scripts/paper/talk_reference.py        (childsim env: spaCy for the core vocabulary)
  -> data/generated/eng/paper/review_cpu/talk_reference.{json,md}
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import review_replay_stats as RR  # noqa: E402

OUT = HERE.parents[1] / "data/generated/eng/paper/review_cpu"
BASE = "steer/q27_27b_at4nokl_hf"           # unsteered model, run 1 (run/05_talk.sh)
SHARES = {"Gemini, age": ["exp7/gemini-3.8-flash/baseline_scene"], "GPT, age": ["exp7/gpt-5.6-luna/baseline_scene"],
          "Gemini, ability": ["exp7/gemini-3.8-flash/teacher"], "GPT, ability": ["exp7/gpt-5.6-luna/teacher"],
          "Turns-only model": [f"steer/hf_27b_sft_s{s}" for s in (0, 1, 2)]}


def shares(x):
    x = np.asarray(x)
    return [float((x <= 2).mean()), float(((x >= 3) & (x <= 5)).mean()), float((x >= 6).mean())]


def f2(x):
    s = f"{abs(x):.2f}"
    return ("−" if x < 0 else "") + (s[1:] if s.startswith("0.") else s)


def lo(x):                                   # interval ends print "0" for zero, as in the paper
    return "0" if abs(x) < .005 else f2(x)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    core = RR.rv.child_core(RR.BINS)
    J = {"reference": {}, "shares": {}}
    L = ["# Talk reference values and turn-length shares", ""]

    # ---------------- Table 16
    rng_floor = np.random.default_rng(0)        # one stream over the four ages, in age order
    for b in RR.BINS:
        X = RR.load(BASE, b)
        a = RR.Arm(X, sorted(X), core[b])
        cl, n = a.cl, len(a.cl)
        cf = np.array([len(v["gold"]) for v in X.values()])     # file order (the order the draws index)
        w, g = [], []
        for _ in range(10000):
            m = rng_floor.choice(cf, n)
            w.append(RR.w1(m, cf)); g.append(abs((m <= 2).mean() - (cf <= 2).mean()))
        rng = np.random.default_rng(0)
        sh = [float(np.abs(cl - rng.permutation(cl)).mean()) for _ in range(2000)]
        rng = np.random.default_rng(0)
        hv = []
        for _ in range(2000):
            p = rng.permutation(n)
            hv.append(RR.rho(a.cc, a.ct, p[: n // 2], a.cc, a.ct, p[n // 2:]))
        q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        J["reference"][b] = {"openings": n, "w1_floor": float(np.mean(w)), "w1_floor_range": q(w),
                             "le2_floor": float(np.mean(g)), "le2_floor_range": q(g), "shuffled_child_absd": float(np.mean(sh)),
                             "child_half_rho": float(np.mean(hv)), "child_tok": float(cl.mean()), "child_le2": float((cl <= 2).mean())}
    fin = OUT / "final_1118.json"                 # ages 4 and 5-6: the values Table 1 prints (review_short_cpu floor)
    if fin.exists():
        for b, v in json.loads(fin.read_text())["floor"].items():
            J["reference"][b].update(w1_floor=v["w1"], w1_floor_range=v["w1_ci"], le2_floor=v["le2"], le2_floor_range=v["le2_ci"])
    R = J["reference"]
    L += ["## Table 16. Reference values for the talk measures", "", "| | " + " | ".join(RR.BINS) + " |", "|---|---|---|---|---|",
          "| openings | " + " | ".join(str(R[b]["openings"]) for b in RR.BINS) + " |",
          "| W1, perfect simulator | " + " | ".join(f"{f2(R[b]['w1_floor'])} [{lo(R[b]['w1_floor_range'][0])}, "
                                                  f"{f2(R[b]['w1_floor_range'][1])}]" for b in RR.BINS) + " |",
          "| |≤2 gap|, perfect simulator | " + " | ".join(f"{f2(R[b]['le2_floor'])} [{lo(R[b]['le2_floor_range'][0])}, "
                                                        f"{f2(R[b]['le2_floor_range'][1])}]" for b in RR.BINS) + " |",
          "| |Δ|, child of the same age | " + " | ".join(f"{R[b]['shuffled_child_absd']:.2f}" for b in RR.BINS) + " |",
          "| vocab. ρ, half vs. half of the children | " + " | ".join(f2(R[b]["child_half_rho"]) for b in RR.BINS) + " |",
          "| children: tokens per turn | " + " | ".join(f"{R[b]['child_tok']:.2f}" for b in RR.BINS) + " |", ""]

    # ---------------- Table 12
    L += ["## Table 12. Shares of turns of 1–2 / 3–5 / 6+ tokens, openings answered by every system", "",
          "| system | " + " | ".join(RR.BINS) + " |", "|---|---|---|---|---|"]
    rows = {"Real children": {}}
    for b in RR.BINS:
        loaded = {(lab, d): RR.load(d, b) for lab, ds in SHARES.items() for d in ds}
        missing = [d for (_, d), v in loaded.items() if not v]
        if missing:
            print("missing:", b, missing); continue
        keys = sorted(set.intersection(*[set(v) for v in loaded.values()]))
        any_x = next(iter(loaded.values()))
        rows["Real children"][b] = shares([len(any_x[k]["gold"]) for k in keys])
        for lab, ds in SHARES.items():
            rows.setdefault(lab, {})[b] = list(np.mean([shares([len(loaded[(lab, d)][k]["gen"]) for k in keys]) for d in ds], axis=0))
        J["shares"].setdefault("openings", {})[b] = len(keys)
    J["shares"]["rows"] = rows
    for lab, v in rows.items():
        L.append(f"| {lab} | " + " | ".join(" / ".join(f2(x) for x in v[b]) if b in v else "—" for b in RR.BINS) + " |")
    L += ["", "Openings answered by every system: " + " / ".join(str(J["shares"].get("openings", {}).get(b, "—")) for b in RR.BINS), ""]

    (OUT / "talk_reference.json").write_text(json.dumps(J, indent=1))
    (OUT / "talk_reference.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
