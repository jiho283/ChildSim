#!/usr/bin/env python3
"""(2026-12-12) Subordination gap for the paper's appendix tables H1/H2: the same arms and runs as the talk columns
(review_short_cpu.SPEECH + AT4g from review_final_1115), all four ages, with the clause counting of review_clause_stats.
Gap = model - child share of turns with >= 1 subordinate clause, on the same slots.

  python scripts/paper/review_clause_paper.py -> data/generated/eng/paper/review_cpu/clauses_paper_1212.{md,json}
"""
import json, sys
from pathlib import Path
import numpy as np
import spacy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import review_clause_stats as RC  # noqa: E402
import review_short_cpu as RS  # noqa: E402

RR = RC.RR
OUT = RC.OUT
BINS = ["4", "5-6", "7-8", "9-10"]
ARMS = dict(RS.SPEECH)
ARMS["AT4g"] = {s: f"steer/hf_27b_at4g78_s{s}" for s in "023"}
STEM = "clauses_paper_1212"


def main():
    assert not (OUT / f"{STEM}.json").exists(), "new stem"
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    J = {}
    L = ["# Subordination gap for Tables H1/H2", "", "model − child share of turns with a subordinate clause, same slots; "
         "clause counting as review_clause_stats.py.", ""]
    for b in BINS:
        J[b] = {}; child = {}
        L += [f"## Age {b}", "", "| arm | seed | n | model share | child share | gap |", "|---|---|---|---|---|---|"]
        for a, dd in ARMS.items():
            for s, d in dd.items():
                sl = RR.load(d, b)
                if not sl:
                    continue
                keys = sorted(sl)
                g = RC.counts(nlp, [" ".join(RC.clean(sl[k]["gen"])) for k in keys])
                miss = [k for k in keys if k not in child]
                for k, v in zip(miss, RC.counts(nlp, [" ".join(RC.clean(sl[k]["gold"])) for k in miss])):
                    child[k] = v
                c = np.array([child[k] for k in keys])
                gm, cm = float((g[:, 1] > 0).mean()), float((c[:, 1] > 0).mean())
                J[b][f"{a} s{s}"] = {"arm": a, "seed": s, "n": len(keys), "model": gm, "child": cm, "gap": gm - cm}
                L.append(f"| {a} | {s} | {len(keys)} | {gm:.3f} | {cm:.3f} | {gm - cm:+.3f} |")
        L.append("")
    L += ["## Per arm: mean ± SD over runs", "", "| arm | " + " | ".join(BINS) + " |", "|---|" + "---|" * len(BINS)]
    for a in ARMS:
        row = []
        for b in BINS:
            v = [x["gap"] for x in J[b].values() if x["arm"] == a]
            row.append("—" if not v else (f"{np.mean(v):+.3f}" if len(v) == 1 else f"{np.mean(v):+.3f} ± {np.std(v, ddof=1):.3f}"))
        L.append(f"| {a} | " + " | ".join(row) + " |")
    (OUT / f"{STEM}.json").write_text(json.dumps(J, indent=1))
    (OUT / f"{STEM}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[-(len(ARMS) + 2):]))


if __name__ == "__main__":
    main()
