#!/usr/bin/env python3
"""Handoff control, ToM test at age 4 (Table 33): both-phase traces handed to an unsteered answer pass, teacher-forced per
step (transplant.py), next to alpha 0, trace-only and both-phase steering of the same run; level and false-belief items
per run and mean +- SD over runs, on the item set of review_short_cpu.py. The steered and unsteered runs are read from the
snapshot saxe/_frozen_1113, as in Table 1; the handoff runs (made after the snapshot) from saxe/XPB_*.

  python scripts/paper/review1118_booklet.py  -> data/train_runs/review_cpu/review1118_booklet.{md,json}
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402
import review_short_cpu as RS  # noqa: E402
BOOK = {a: {s: f"_frozen_1113/{RS.FROZEN_ALIAS.get(r, r)}" for s, r in RS.BOOK[a].items()}
        for a in ("alpha 0", "trace-only", "both-phase")}
BOOK["transplant"] = {"0": "XPB_27b_at4own", "2": "XPB_27b_at4nokl_s2own", "3": "XPB_27b_at4nokl_s3own"}


def main():
    meta = RB.battery_meta(); kids = RB.load_kids(meta)
    mods = {(a, s): RB.load_model(r, meta) for a, d in BOOK.items() for s, r in d.items()}
    b = "4"; ref = mods[("both-phase", "0")]
    given = {q for ep in ref[b].values() for e in ep.values() for q in e}
    qs = RB.item_set(meta, kids[b], given); fb = np.array([meta[q]["concept"].startswith("False Belief") for q in qs])
    cr = RB.child_mat(kids[b], qs).rate()
    mats = {k: RB.Mat(m[b], qs) for k, m in mods.items()}
    J = {"children": {"level": float(np.nanmean(cr)), "fb": float(np.nanmean(cr[fb]))}, "arms": {}}
    L = [f"# Handoff control, ToM test at age 4 ({len(qs)} items, {int(fb.sum())} false belief)", "",
         "| arm | run | level | FB |", "|---|---|---|---|",
         f"| children | — | {J['children']['level']:.3f} | {J['children']['fb']:.3f} |"]
    for (a, s), m in mats.items():
        r = m.rate()
        J["arms"][f"{a} s{s}"] = {"level": float(np.nanmean(r)), "fb": float(np.nanmean(r[fb]))}
        L.append(f"| {a} | {s} | {np.nanmean(r):.3f} | {np.nanmean(r[fb]):.3f} |")
    L += ["", "| arm | level mean ± SD | FB mean ± SD |", "|---|---|---|"]
    for a in BOOK:
        lv = np.array([J["arms"][f"{a} s{s}"]["level"] for s in BOOK[a]]); f = np.array([J["arms"][f"{a} s{s}"]["fb"] for s in BOOK[a]])
        J.setdefault("summary", {})[a] = {"level": [float(lv.mean()), float(lv.std(ddof=1))], "fb": [float(f.mean()), float(f.std(ddof=1))]}
        L.append(f"| {a} | {lv.mean():.2f} ± {lv.std(ddof=1):.2f} | {f.mean():.2f} ± {f.std(ddof=1):.2f} |")
    out = ROOT / "data/train_runs/review_cpu"
    out.mkdir(parents=True, exist_ok=True)
    (out / "review1118_booklet.md").write_text("\n".join(L) + "\n"); (out / "review1118_booklet.json").write_text(json.dumps(J, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
