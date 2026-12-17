#!/usr/bin/env python3
"""(2026-11-18, third reviewer round, added after the results) Pooled comparisons that propagate training-run variance.
Hierarchical bootstrap: training runs (or random draws) resampled with replacement, then items + children + episodes
(booklet, two-level as in review_booklet_stats.boot) or slots (talk), shared across arms in each draw. Arms that share
a child-style model (alpha 0, trace-only) are paired by run; training to fail by age is paired by run index; random
directions are their own units (three runs + four further draws on run 1 at age 4; three runs at 5-6).
Booklets from the frozen snapshot saxe/_frozen_1113 (training to fail: saxe/HF_27b_at4g78_s*, as in final_1115).
Writes data/train_runs/review_cpu/review1118_pooled.{md,json}."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402
import review_replay_stats as RR  # noqa: E402

F = "_frozen_1113/"
BOOK = {"alpha 0": [F + "pre1110/HF0_s0", F + "HF_27b_at4nokl_s2", F + "HF_27b_at4nokl_s3"],
        "trace-only": [F + "pre1110/BALT_s0", F + "pre1110/BALT_s2", F + "BALT_27b_at4nokl_s3own"],
        "random": [F + "BALT_27b_at4ownR", F + "BALT_27b_at4nokl_s2ownR", F + "BALT_27b_at4nokl_s3ownR"]
                  + [F + f"BALT_27b_at4ownR{d}" for d in (3010, 3011, 3012, 3013)],
        "training to fail": [f"HF_27b_at4g78_s{s}" for s in "023"],
        "both-phase": [F + "BALR_27b_at4own", F + "BALR_27b_at4nokl_s2own", F + "BALR_27b_at4nokl_s3own"]}
TALK = {"alpha 0": ["steer/q27_27b_at4nokl_hf", "steer/hf_27b_at4nokl_s2", "steer/hf_27b_at4nokl_s3"],
        "trace-only": ["steer/q27_27b_at4ownT_steered", "steer/q27_27b_at4nokl_s2ownT_steered", "steer/hfT_27b_at4nokl_s3ownT"],
        "random": ["steer/q27_27b_at4ownRT_steered", "steer/hfT_27b_at4nokl_s2ownRT", "steer/hfT_27b_at4nokl_s3ownRT"]
                  + [f"steer/hfT_27b_at4ownR{d}T" for d in (3010, 3011, 3012, 3013)],
        "training to fail": [f"steer/hf_27b_at4g78_s{s}" for s in "023"],
        "both-phase": ["steer/q27_27b_at4own_steered", "steer/q27_27b_at4nokl_s2own_steered", "steer/q27_27b_at4nokl_s3own_steered"]}
PAIRED = {("trace-only", "alpha 0"), ("trace-only", "training to fail"), ("trace-only", "both-phase")}
CMP = [("trace-only", "alpha 0"), ("trace-only", "random"), ("trace-only", "training to fail"), ("trace-only", "both-phase")]
B = 2000


def pick(a, b, rng, units):
    na, nb = units[a], units[b]
    if (a, b) in PAIRED and na == nb:
        i = rng.integers(0, na, na); return i, i
    return rng.integers(0, na, na), rng.integers(0, nb, nb)


def q(v):
    v = np.sort(np.asarray(v)); v = v[~np.isnan(v)]
    return [float(v[int(.025 * len(v))]), float(v[int(.975 * len(v)) - 1])]


def booklet(b, rng, L, J):
    meta, _ = RB.battery_meta(); kids = RB.load_kids(meta)
    mods = {a: [RB.load_model(r, meta) for r in rs] for a, rs in BOOK.items()}
    mods = {a: [m for m in ms if b in m] for a, ms in mods.items()}
    ref = mods["both-phase"][0]
    given = {qq for ep in ref[b].values() for e in ep.values() for qq in e}
    qs = RB.item_set(meta, kids[b], given)
    fb = np.array([meta[x]["concept"].startswith("False Belief") for x in qs])
    cm = RB.child_mat(kids[b], qs); cr = cm.rate()
    mats = {a: [RB.Mat(m[b], qs) for m in ms] for a, ms in mods.items()}
    units = {a: len(v) for a, v in mats.items()}

    def stats(m, rows=None, rc=None, qi=None):
        r = m.rate(rows); f = fb
        if qi is not None:
            r, f = r[qi], fb[qi]
        return {"level": np.nanmean(r), "fb": np.nanmean(r[f]), "other": np.nanmean(r[~f]),
                "fb−other": np.nanmean(r[f]) - np.nanmean(r[~f]), "msd": RB.mstats(m, cm, rows, rc, qi)["msd"]}
    keys = ["level", "fb", "other", "fb−other", "msd"]
    pt = {a: {k: float(np.mean([stats(m)[k] for m in ms])) for k in keys} for a, ms in mats.items()}
    kid = {"level": float(np.nanmean(cr)), "fb": float(np.nanmean(cr[fb])), "other": float(np.nanmean(cr[~fb]))}
    kid["fb−other"] = kid["fb"] - kid["other"]
    res = {c: {k: [] for k in keys} for c in CMP}
    nq = len(qs)
    for _ in range(B):
        qi = rng.integers(0, nq, nq); rc = cm.resample_rows(rng)
        cache = {}
        for a, bb in CMP:
            ia, ib = pick(a, bb, rng, units)
            for k in keys:
                pass
            sa = [cache.setdefault((a, i), stats(mats[a][i], mats[a][i].resample_rows(rng), rc, qi)) for i in ia]
            sb = [cache.setdefault((bb, i), stats(mats[bb][i], mats[bb][i].resample_rows(rng), rc, qi)) for i in ib]
            for k in keys:
                res[(a, bb)][k].append(np.mean([s[k] for s in sa]) - np.mean([s[k] for s in sb]))
    L += [f"## Booklet, age {b} ({nq} items, {int(fb.sum())} false belief)", "",
          "| arm | units | level | FB | other | FB − other | msd |", "|---|---|---|---|---|---|---|",
          f"| children | — | {kid['level']:.3f} | {kid['fb']:.3f} | {kid['other']:.3f} | {kid['fb−other']:+.3f} | — |"]
    for a in mats:
        p = pt[a]; L.append(f"| {a} | {units[a]} | {p['level']:.3f} | {p['fb']:.3f} | {p['other']:.3f} | {p['fb−other']:+.3f} | {p['msd']:.4f} |")
    L += ["", "| comparison (pooled) | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    J[f"booklet {b}"] = {"points": pt, "children": kid, "diff": {}}
    for c in CMP:
        row = []
        for k in keys:
            d = pt[c[0]][k] - pt[c[1]][k]; lo, hi = q(res[c][k])
            J[f"booklet {b}"]["diff"][f"{c[0]} − {c[1]}|{k}"] = {"diff": d, "ci": [lo, hi]}
            row.append(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        L.append(f"| {c[0]} − {c[1]} | " + " | ".join(row) + " |")
    L.append("")


def talk(b, rng, L, J):
    data = {a: [RR.load(d, b) for d in ds] for a, ds in TALK.items()}
    data = {a: [x for x in v if x] for a, v in data.items()}
    keys = sorted(set.intersection(*[set(x) for v in data.values() for x in v]))
    gold = np.array([len(data["alpha 0"][0][k]["gold"]) for k in keys])
    gen = {a: [np.array([len(x[k]["gen"]) for k in keys]) for x in v] for a, v in data.items()}
    units = {a: len(v) for a, v in gen.items()}

    def st(g, idx=None):
        c = gold if idx is None else gold[idx]; g = g if idx is None else g[idx]
        return {"W1": RR.w1(g, c), "|≤2 gap|": abs((g <= 2).mean() - (c <= 2).mean())}
    ks = ["W1", "|≤2 gap|"]
    pt = {a: {k: float(np.mean([st(g)[k] for g in v])) for k in ks} for a, v in gen.items()}
    res = {c: {k: [] for k in ks} for c in CMP}
    n = len(keys)
    for _ in range(B):
        idx = rng.integers(0, n, n); cache = {}
        for a, bb in CMP:
            ia, ib = pick(a, bb, rng, units)
            sa = [cache.setdefault((a, i), st(gen[a][i], idx)) for i in ia]
            sb = [cache.setdefault((bb, i), st(gen[bb][i], idx)) for i in ib]
            for k in ks:
                res[(a, bb)][k].append(np.mean([s[k] for s in sa]) - np.mean([s[k] for s in sb]))
    L += [f"## Talk, age {b} ({n} slots common to every unit)", "", "| arm | units | W1 | |≤2 gap| |", "|---|---|---|---|"]
    for a in gen:
        L.append(f"| {a} | {units[a]} | {pt[a]['W1']:.3f} | {pt[a]['|≤2 gap|']:.3f} |")
    L += ["", "| comparison (pooled) | W1 | |≤2 gap| |", "|---|---|---|"]
    J[f"talk {b}"] = {"points": pt, "n_slots": n, "diff": {}}
    for c in CMP:
        row = []
        for k in ks:
            d = pt[c[0]][k] - pt[c[1]][k]; lo, hi = q(res[c][k])
            J[f"talk {b}"]["diff"][f"{c[0]} − {c[1]}|{k}"] = {"diff": d, "ci": [lo, hi]}
            row.append(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        L.append(f"| {c[0]} − {c[1]} | " + " | ".join(row) + " |")
    L.append("")


def main():
    rng = np.random.default_rng(0); J = {}
    L = ["# Pooled comparisons with training-run variance (2026-11-18, added after the results)", "",
         f"Hierarchical bootstrap ({B:,}): units (training runs; random draws) resampled, then items/children/episodes or slots. "
         "Point = mean over units of the per-unit statistic.", ""]
    for b in ("4", "5-6"):
        booklet(b, rng, L, J); talk(b, rng, L, J)
    out = ROOT / "data/train_runs/review_cpu"
    (out / "review1118_pooled.md").write_text("\n".join(L) + "\n"); (out / "review1118_pooled.json").write_text(json.dumps(J, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
