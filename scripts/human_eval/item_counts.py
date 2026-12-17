#!/usr/bin/env python3
"""Rated items per part and age (Table 23) and the part-3 story pairs by belief category and age pair (Table 24),
counted from the locally rebuilt data/human_eval/items.json (build_items.py) and the released assignment plan
(data/human_eval/plans.json): an item counts if some rater's list holds it; attention checks are left out.

  python scripts/human_eval/item_counts.py  -> data/human_eval/item_counts.json (and a printout)
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "human_eval"))
from build_items import SAXE_UNITS  # noqa: E402

BINS = ["4", "5-6", "7-8", "9-10"]
PAIRS = [(y, o) for i, y in enumerate(BINS) for o in BINS[i + 1:]]
PART = {"task1": "1 Real or simulated", "task2": "2 Age band", "task5": "3 ToM answers", "task4": "Additional"}
CAT = {"False Belief - Location": "False belief, location", "False Belief - Expectations": "False belief, expectations",
       "Moral Reasoning False Beliefs": "Moral, false belief", "Moral Reasoning True Beliefs": "Moral, true belief"}


def iid(*parts):
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


def main():
    items = json.loads((ROOT / "data/human_eval/items.json").read_text())
    shown = {x for plan in json.loads((ROOT / "data/human_eval/plans.json").read_text())["plans"] for x in plan}
    lab = {}
    for b in BINS:
        lab[iid("c1", "27b_ownT", b)] = b
        lab[iid("c2", "real", b)] = f"{b} real"
        lab[iid("c2", "27b_ownT", b)] = f"{b} simulated"
    for y, o in PAIRS:
        lab[iid("c4", "27b_ownT", y, o)] = f"{y} vs. {o}"
        lab[iid("c5", "27b_ownT", y, o)] = f"{y} vs. {o}"

    J = {"parts": {}, "part3": {}}
    for task, name in PART.items():
        c = collections.Counter(lab[it["cell"]] for it in items[task] if it["cell"] in lab and it["id"] in shown)
        J["parts"][name] = {"by_cell": dict(c), "rated": sum(c.values()),
                            "checks": sum(1 for it in items[task] if it["cell"] == "check" and it["id"] in shown)}
    J["rated_total"] = sum(p["rated"] for p in J["parts"].values())

    book = json.loads((ROOT / "data/probes/saxe_booklet.json").read_text())
    steps = {s["id"]: s["steps"] for bk in book["booklets"] for s in bk["stories"]}

    def text(st):
        t = st["text"]
        if st.get("options"):
            t = t.replace("{optA}", st["options"][0]).replace("{optB}", st["options"][1])
        return t
    unit = {}
    for story, grp, _pre, q1, _mid, q2 in SAXE_UNITS:
        S = steps[story]
        unit[(text(S[q1]), text(S[q2]))] = (story, grp, CAT.get(S[q2]["concept"], S[q2]["concept"]))
    pairs, units = collections.Counter(), collections.defaultdict(set)
    for it in items["task5"]:
        cat = unit[(it["q1"], it["q2"])][2]
        pairs[(lab[it["cell"]], cat)] += 1
        units[lab[it["cell"]]].add((it["q1"], it["q2"]))
    for (ap, cat), n in pairs.items():
        J["part3"].setdefault(cat, {})[ap] = n
    J["part3_units"] = {ap: len(u) for ap, u in units.items()}

    for name, p in J["parts"].items():
        print(f"{name}: " + " · ".join(f"{k}: {v}" for k, v in sorted(p["by_cell"].items())) + f"  (rated {p['rated']}, checks {p['checks']})")
    print(f"All rated items: {J['rated_total']}")
    cols = [f"{y} vs. {o}" for y, o in (("4", "9-10"), ("5-6", "9-10"), ("4", "5-6"))]
    print("\nPart 3 | " + " | ".join(cols))
    for cat in CAT.values():
        print(f"{cat} | " + " | ".join(str(J["part3"].get(cat, {}).get(c, 0)) for c in cols))
    print("units | " + " | ".join(str(J["part3_units"].get(c, 0)) for c in cols))
    (ROOT / "data/human_eval/item_counts.json").write_text(json.dumps(J, indent=1))


if __name__ == "__main__":
    main()
