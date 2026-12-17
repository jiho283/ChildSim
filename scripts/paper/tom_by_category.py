#!/usr/bin/env python3
"""ToM-test pass rate by question category and age (Table D1): the children next to the unsteered child-style model,
trace-only steering, both-phase steering and training to fail by age. Per category: item-weighted mean of the item
pass rates, per training run, then the mean (and SD) over the three runs. Same item sets as the main ToM tables:
T0 coded items answered by >= 8 children of that age, among the items the model was given.

  python scripts/paper/tom_by_category.py      -> data/generated/eng/paper/review_cpu/tom_by_category.{json,md}
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402

OUT = ROOT / "data/generated/eng/paper/review_cpu"
BINS = ["4", "5-6", "7-8", "9-10"]
F = "_frozen_1113/"
# three training runs per system; at 7-8 and 9-10 the steered systems use alpha 0, so only Un and Fa are shown there
ARMS = {
    "Un": {"1": "HF_27b_at4nokl_s0", "2": "HF_27b_at4nokl_s2", "3": "HF_27b_at4nokl_s3"},
    "Tr": {"1": F + "pre1110/BALT_s0", "2": F + "pre1110/BALT_s2", "3": F + "BALT_27b_at4nokl_s3own"},
    "Bo": {"1": F + "BALR_27b_at4own", "2": F + "BALR_27b_at4nokl_s2own", "3": F + "BALR_27b_at4nokl_s3own"},
    "Fa": {"1": "HF_27b_at4g78_s0", "2": "HF_27b_at4g78_s2", "3": "HF_27b_at4g78_s3"},
}
SHOWN = {"4": ["Un", "Tr", "Bo", "Fa"], "5-6": ["Un", "Tr", "Bo", "Fa"], "7-8": ["Un", "Fa"], "9-10": ["Un", "Fa"]}
REF = F + "BALR_27b_at4own"          # fixes the items the model was given
GROUP = {"Common Desires": "Desires", "Diverse Desires": "Desires"}
ORDER = [("Desires", "Desires (common, diverse)"), ("Diverse Beliefs", "Diverse beliefs"),
         ("True Belief - Location", "True belief: location"), ("False Belief - Location", "False belief: location"),
         ("False Belief - Expectations", "False belief: expectations"), ("False Belief - Emotion", "False belief: emotion"),
         ("False Belief - Lies", "False belief: lies"), ("2nd Order Belief-Desire Reasoning", "Second-order belief-desire"),
         ("Emotion", "Emotion"), ("Emotion Reminder", "Emotion reminder"),
         ("Moral Reasoning False Beliefs", "Moral judgement, false belief"),
         ("Moral Reasoning True Beliefs", "Moral judgement, true belief"), ("Sarcasm", "Sarcasm"),
         ("Sarcasm - Control", "Sarcasm control (literal)"), ("ALL", "All items (ToM level)"), ("FB", "False-belief items (FB)")]


def f2(x):
    return "--" if x is None else f"{x:.2f}".replace("0.", ".", 1)


def main():
    meta, _ = RB.battery_meta()
    kids = RB.load_kids(meta)
    ref = RB.load_model(REF, meta)
    mods = {(a, r): RB.load_model(p, meta) for a, d in ARMS.items() for r, p in d.items()}
    J = {}
    for b in BINS:
        given = {q for ep in ref[b].values() for e in ep.values() for q in e}
        qs = RB.item_set(meta, kids[b], given)
        cats = np.array([GROUP.get(meta[q]["concept"], meta[q]["concept"]) for q in qs])
        fb = np.array([meta[q]["concept"].startswith("False Belief") for q in qs])
        cr = RB.child_mat(kids[b], qs).rate()
        rates = {k: RB.Mat(m[b], qs).rate() for k, m in mods.items() if b in m}
        J[b] = {}
        for c, _ in ORDER:
            idx = np.ones(len(qs), bool) if c == "ALL" else fb if c == "FB" else cats == c
            if not idx.sum():
                continue
            row = {"items": int(idx.sum()), "Ch": float(np.nanmean(cr[idx]))}
            for a in SHOWN[b]:
                v = [float(np.nanmean(rates[(a, r)][idx])) for r in ARMS[a] if (a, r) in rates]
                if len(v) != len(ARMS[a]):
                    raise SystemExit(f"{a} is missing a run at {b}")
                row[a] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "runs": v}
            J[b][c] = row
    L = ["# ToM-test pass rate by question category and age (Table D1)", "",
         "Children (Ch); unsteered child-style model (Un); trace-only steering (Tr); both phases (Bo); training to fail by "
         "age (Fa). Model values: mean over three training runs. Items: at 4 / 5-6 / 7-8 / 9-10.", "",
         "| category | items | " + " | ".join(f"{b} {a}" for b in BINS for a in ["Ch"] + SHOWN[b]) + " |",
         "|---|---|" + "---|" * sum(1 + len(SHOWN[b]) for b in BINS)]
    for c, name in ORDER:
        n = " / ".join(str(J[b][c]["items"]) if c in J[b] else "--" for b in BINS)
        cells = []
        for b in BINS:
            row = J[b].get(c)
            cells.append(f2(row["Ch"]) if row else "--")
            cells += [f2(row[a]["mean"]) if row else "--" for a in SHOWN[b]]
        L.append(f"| {name} | {n} | " + " | ".join(cells) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tom_by_category.json").write_text(json.dumps(J, indent=1))
    (OUT / "tom_by_category.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
