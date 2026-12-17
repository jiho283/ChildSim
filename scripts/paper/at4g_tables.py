#!/usr/bin/env python3
"""Training to fail by age (Appendix G): the training data (Table 35) and the talk rows of Table 36.

  Table 35  from the released assemblies data/steer/agegraded/at4g78_assembled.json (varied reasons) and at4gR78_assembled.json
            (reality reasons only), training split (810 episodes, the same questions at every age): per question type and age
            the target / realized pass rate and the number of questions; the always-correct types; the "why?" follow-ups;
            the failed "why?" answers by kind of reason.
            Targets: Peterson, Wellman & Slaughter (2012, Table 1, typically developing children) for the scale tasks and the
            second-order estimate, written out below (the values of agegraded_episodes.TARGET1), with the 7-8 cells of
            data/steer/targets_wl_78.json; sarcasm and the author estimates from agegraded_episodes.TARGET2.
  Table 36  talk: W1 (tokens) per age for the unsteered model, trace-only steering and the three training-to-fail variants,
            mean +- SD over training runs (one run for the reality-reasons variant).

  python scripts/paper/at4g_tables.py           (childsim env)
  -> data/generated/eng/paper/review_cpu/at4g_tables.{json,md}
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "train"))
import review_replay_stats as RR  # noqa: E402
import agegraded_episodes as AG  # noqa: E402

OUT = ROOT / "data/generated/eng/paper/review_cpu"
AGD = ROOT / "data/steer/agegraded"
BINS = ["4", "5-6", "7-8", "9-10"]
# Peterson, Wellman & Slaughter (2012) Table 1, typically developing groups (mean age 4.75 / 6.96 / 8.77; 9-10 keeps the
# oldest group's rates); second-order belief: author estimate (agegraded_episodes.TARGET1["SO"]).
PWS = {"DD": {"4": .9565, "5-6": .875, "7-8": .97, "9-10": 1.0}, "DB": {"4": .8261, "5-6": .9375, "7-8": .97, "9-10": 1.0},
       "KA": {"4": .7391, "5-6": 1.0, "7-8": 1.0, "9-10": 1.0}, "LFB": {"4": .4348, "5-6": .6875, "7-8": .85, "9-10": 1.0},
       "CFB": {"4": .4348, "5-6": .6875, "7-8": .85, "9-10": 1.0}, "HE": {"4": .2174, "5-6": .5, "7-8": .65, "9-10": .7931},
       "SO": {"4": .08, "5-6": .35, "7-8": .65, "9-10": .85}}
ROWS = [("Rates of typically developing children (Peterson et al. 2012)",
         [("DD", "Diverse desires"), ("DB", "Diverse beliefs"), ("KA", "Knowledge access"), ("LFB", "False belief, location"),
          ("CFB", "False belief, contents"), ("HE", "Hidden emotion"), ("SAR", "Sarcasm")]),
        ("Author estimates", [("SO", "Second-order belief"), ("BE", "Belief-based emotion"), ("MOR", "Moral judgement, accidental harm"),
                              ("LIE", "White lie"), ("ME", "Mixed emotions"), ("PE", "Emotion from a past event")])]
REASONS = [("R", "Reality"), ("O", "Other detail"), ("M", "Wrong mind content"), ("D", "Desire"), ("P", "Own view"), (None, "No reason")]
TALK = [("Child-style model, no steering", ["steer/q27_27b_at4nokl_hf", "steer/hf_27b_at4nokl_s2", "steer/hf_27b_at4nokl_s3"], True),
        ("Trace only (ChildSim)", ["steer/q27_27b_at4ownT_steered", "steer/q27_27b_at4nokl_s2ownT_steered",
                                   "steer/hfT_27b_at4nokl_s3ownT"], False),
        ("Fail, every age, varied reasons", ["steer/hf_27b_at4g78_s0", "steer/hf_27b_at4g78_s2", "steer/hf_27b_at4g78_s3"], True),
        ("Fail, every age, reality reasons", ["steer/hf_27b_at4gR78_s0"], True),
        ("Fail, young ages only", ["steer/hf_27b_at4gyo_s0", "steer/hf_27b_at4gyo_s2", "steer/hf_27b_at4gyo_s3"], True)]


def f2(x):
    s = f"{x:.2f}"
    return s[1:] if s.startswith("0.") else s


def targets():
    T = {c: dict(v) for c, v in {**PWS, **AG.TARGET2}.items()}
    for c, bins in json.loads((ROOT / "data/steer/targets_wl_78.json").read_text())["override"].items():
        T[c].update(bins)
    return T


def training(J, L):
    T = targets()
    for name, lab in (("at4g78_assembled.json", "varied reasons"), ("at4gR78_assembled.json", "reality reasons only")):
        R = [r for r in json.loads((AGD / name).read_text()) if r["split"] == "train"]
        acc, why = defaultdict(list), defaultdict(Counter)
        for r in R:
            for s in r["steps"]:
                t = s.get("type")
                if t is None:
                    continue
                acc[(t, r["age_bin"])].append(s["pass"])
                if t == "WHY" and not s["pass"]:
                    why[r["age_bin"]][s.get("reason_kind")] += 1
        n = {t: len(acc[(t, "4")]) for t, _ in acc}
        assert all(len(acc[(t, b)]) == n[t] for t, b in acc), "question counts differ across ages"
        J[lab] = {"episodes": len({r["episode"] for r in R}), "rows": len(R),
                  "graded": {t: {"n": n[t], **{b: {"target": T[t][b], "realized": float(np.mean(acc[(t, b)]))} for b in BINS}}
                             for g in ROWS for t, _ in g[1]},
                  "always": {"types": AG.ALWAYS, "n": sum(n[t] for t in AG.ALWAYS),
                             **{b: float(np.mean([x for t in AG.ALWAYS for x in acc[(t, b)]])) for b in BINS}},
                  "why": {"n": n["WHY"], **{b: float(np.mean(acc[("WHY", b)])) for b in BINS}},
                  "why_failed": {b: {"n": sum(why[b].values()), **{str(k): v / sum(why[b].values()) for k, v in why[b].items()}}
                                 for b in BINS}}
        V = J[lab]
        L += [f"## Table 35. Training data, {lab} ({V['episodes']} episodes, {V['rows']} rows): target / realized pass rate", "",
              "| question type | n | " + " | ".join(BINS) + " |", "|---|---|---|---|---|---|"]
        for g, rows in ROWS:
            L.append(f"| *{g}* | | | | | |")
            for t, name_t in rows:
                c = V["graded"][t]
                L.append(f"| {name_t} | {c['n']} | " + " | ".join(f"{f2(c[b]['target'])} / {f2(c[b]['realized'])}" for b in BINS) + " |")
        a, w = V["always"], V["why"]
        L += [f"| Always correct ({', '.join(a['types'])}) | {a['n']:,} | " + " | ".join(f2(a[b]) for b in BINS) + " |",
              f"| \"Why?\" follow-ups | {w['n']} | " + " | ".join(f2(w[b]) for b in BINS) + " |",
              "| Failed \"why?\" answers (n) | | " + " | ".join(str(V["why_failed"][b]["n"]) for b in BINS) + " |"]
        for k, name_k in REASONS:
            L.append(f"| {name_k} | | " + " | ".join(f2(V["why_failed"][b].get(str(k), 0.0)) for b in BINS) + " |")
        other = sorted({k for b in BINS for k in V["why_failed"][b] if k not in {str(x) for x, _ in REASONS} | {"n"}})
        if other:
            L.append(f"| (other kinds: {', '.join(other)}) | | | | | |")
        L.append("")


def talk(J, L):
    core = RR.rv.child_core(RR.BINS)
    L += ["## Table 36. Talk W1 (tokens), mean ± SD over runs", "", "| system | runs | " + " | ".join(BINS) + " |", "|---|---|---|---|---|---|"]
    J["talk"] = {}
    for lab, dirs, older in TALK:
        cells = []
        for b in BINS:
            if not older and b in ("7-8", "9-10"):
                cells.append("= unsteered"); continue
            v = []
            for d in dirs:
                X = RR.load(d, b)
                if X:
                    v.append(RR.stats(RR.Arm(X, sorted(X), core[b]))["w1"])
            J["talk"].setdefault(lab, {})[b] = v
            if len(v) != len(dirs):
                cells.append("missing")
            elif len(v) == 1:
                cells.append(f2(v[0]))
            else:
                cells.append(f"{f2(float(np.mean(v)))} ± {f2(float(np.std(v, ddof=1)))}")
        L.append(f"| {lab} | {len(dirs)} | " + " | ".join(cells) + " |")
    L.append("")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    J, L = {}, ["# Training to fail by age: training data and talk", ""]
    training(J, L); talk(J, L)
    (OUT / "at4g_tables.json").write_text(json.dumps(J, indent=1))
    (OUT / "at4g_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
