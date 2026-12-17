#!/usr/bin/env python3
"""(2026-11-18, added AFTER the results) Age-4 booklet under the transplant control (both-phase trace, unsteered answer pass,
teacher-forced per step; scripts/paper/transplant.py) next to alpha 0, trace-only and both-phase on the same run.
Same item set and metrics as review_short_cpu.booklet. Writes data/train_runs/review_cpu/review1118_booklet.{md,json}."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402
import review_short_cpu as RS  # noqa: E402
BOOK = {a: RS.BOOK[a] for a in ("alpha 0", "trace-only", "both-phase")}
BOOK["transplant"] = {"0": "XPB_27b_at4own", "2": "XPB_27b_at4nokl_s2own", "3": "XPB_27b_at4nokl_s3own"}


def main():
    meta, _ = RB.battery_meta(); kids = RB.load_kids(meta); rng = np.random.default_rng(0)
    mods = {(a, s): RB.load_model(r, meta) for a, d in BOOK.items() for s, r in d.items()}
    b = "4"; ref = mods[("both-phase", "0")]
    given = {q for ep in ref[b].values() for e in ep.values() for q in e}
    qs = RB.item_set(meta, kids[b], given); fb = np.array([meta[q]["concept"].startswith("False Belief") for q in qs])
    cm = RB.child_mat(kids[b], qs); cr = cm.rate()
    mats = {k: RB.Mat(m[b], qs) for k, m in mods.items()}
    J = {"children": {"level": float(np.nanmean(cr)), "fb": float(np.nanmean(cr[fb])), "other": float(np.nanmean(cr[~fb]))}, "arms": {}, "diff": {}}
    L = [f"# Age-4 booklet, transplant control ({len(qs)} items, {int(fb.sum())} false belief; added 2026-11-18 after the results)", "",
         "| arm | run | level | FB | other | msd |", "|---|---|---|---|---|---|",
         f"| children | — | {J['children']['level']:.3f} | {J['children']['fb']:.3f} | {J['children']['other']:.3f} | — |"]
    for (a, s), m in mats.items():
        r = m.rate(); st = RB.mstats(m, cm)
        J["arms"][f"{a} s{s}"] = {"level": float(np.nanmean(r)), "fb": float(np.nanmean(r[fb])), "other": float(np.nanmean(r[~fb])), "msd": st["msd"]}
        L.append(f"| {a} | {s} | {np.nanmean(r):.3f} | {np.nanmean(r[fb]):.3f} | {np.nanmean(r[~fb]):.3f} | {st['msd']:.4f} |")
    L += ["", "| arm | level mean ± SD | FB mean ± SD |", "|---|---|---|"]
    for a in BOOK:
        lv = np.array([J["arms"][f"{a} s{s}"]["level"] for s in BOOK[a]]); f = np.array([J["arms"][f"{a} s{s}"]["fb"] for s in BOOK[a]])
        J.setdefault("summary", {})[a] = {"level": [float(lv.mean()), float(lv.std(ddof=1))], "fb": [float(f.mean()), float(f.std(ddof=1))]}
        L.append(f"| {a} | {lv.mean():.2f} ± {lv.std(ddof=1):.2f} | {f.mean():.2f} ± {f.std(ddof=1):.2f} |")
    L += ["", "| msd difference (two-level bootstrap) | run | diff [95% CI] |", "|---|---|---|"]
    for y in ("both-phase", "trace-only", "alpha 0"):
        for s in ("0", "2", "3"):
            p = (("transplant", s), (y, s)); res = RB.boot([p], mats, cm, 10000, rng, two_level=True)
            v = np.array(res[p]["msd"]); pt = RB.mstats(mats[p[0]], cm)["msd"] - RB.mstats(mats[p[1]], cm)["msd"]
            J["diff"][f"transplant − {y} s{s}"] = {"diff": pt, "ci": RB.ci(v)}
            L.append(f"| transplant − {y} | {s} | {pt:+.4f} [{RB.ci(v)[0]:+.4f}, {RB.ci(v)[1]:+.4f}] |")
    out = ROOT / "data/train_runs/review_cpu"
    (out / "review1118_booklet.md").write_text("\n".join(L) + "\n"); (out / "review1118_booklet.json").write_text(json.dumps(J, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
