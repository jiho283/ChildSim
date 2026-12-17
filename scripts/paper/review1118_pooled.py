#!/usr/bin/env python3
"""Pooled comparison of trace-only steering with r against random directions (Table 40), propagating the variance between
training runs and random draws. Hierarchical bootstrap: units (the three runs of r; the random draws: three runs plus four
further draws on run 1 at age 4, three runs at 5-6) resampled with replacement, then items + children + episodes (ToM test,
two-level) or openings (talk), shared across both sides in each draw. Point = mean over units of the per-unit statistic.
ToM-test arms from the snapshot saxe/_frozen_1113. Each age and measure group has its own random stream.

  python scripts/paper/review1118_pooled.py  -> data/train_runs/review_cpu/review1118_pooled.{md,json}
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402
import review_replay_stats as RR  # noqa: E402

F = "_frozen_1113/"
REF = F + "BALR_27b_at4own"          # fixes the items the model was given
BOOK = {"trace-only": [F + "pre1110/BALT_s0", F + "pre1110/BALT_s2", F + "BALT_27b_at4nokl_s3own"],
        "random": [F + "BALT_27b_at4ownR", F + "BALT_27b_at4nokl_s2ownR", F + "BALT_27b_at4nokl_s3ownR"]
                  + [F + f"BALT_27b_at4ownR{d}" for d in (3010, 3011, 3012, 3013)]}
TALK = {"trace-only": ["steer/q27_27b_at4ownT_steered", "steer/q27_27b_at4nokl_s2ownT_steered", "steer/hfT_27b_at4nokl_s3ownT"],
        "random": ["steer/q27_27b_at4ownRT_steered", "steer/hfT_27b_at4nokl_s2ownRT", "steer/hfT_27b_at4nokl_s3ownRT"]
                  + [f"steer/hfT_27b_at4ownR{d}T" for d in (3010, 3011, 3012, 3013)]}
A, Z = "trace-only", "random"
B = 2000


def q(v):
    v = np.sort(np.asarray(v)); v = v[~np.isnan(v)]
    return [float(v[int(.025 * len(v))]), float(v[int(.975 * len(v)) - 1])]


def booklet(b, rng, L, J):
    meta = RB.battery_meta(); kids = RB.load_kids(meta)
    ref = RB.load_model(REF, meta)
    given = {qq for ep in ref[b].values() for e in ep.values() for qq in e}
    qs = RB.item_set(meta, kids[b], given)
    fb = np.array([meta[x]["concept"].startswith("False Belief") for x in qs])
    cm = RB.child_mat(kids[b], qs); cr = cm.rate()
    mats = {a: [RB.Mat(m[b], qs) for m in (RB.load_model(r, meta) for r in rs) if b in m] for a, rs in BOOK.items()}
    units = {a: len(v) for a, v in mats.items()}

    def stats(m, rows=None, qi=None):
        r = m.rate(rows); f = fb
        if qi is not None:
            r, f = r[qi], fb[qi]
        return {"level": np.nanmean(r), "fb": np.nanmean(r[f])}
    keys = ["level", "fb"]
    pt = {a: {k: float(np.mean([stats(m)[k] for m in ms])) for k in keys} for a, ms in mats.items()}
    res = {k: [] for k in keys}
    nq = len(qs)
    for _ in range(B):
        qi = rng.integers(0, nq, nq)
        ia, iz = rng.integers(0, units[A], units[A]), rng.integers(0, units[Z], units[Z])
        cache = {}                       # a unit drawn twice keeps one resample of its episodes

        def one(a, i):
            if (a, i) not in cache:
                cache[(a, i)] = stats(mats[a][i], mats[a][i].resample_rows(rng), qi)
            return cache[(a, i)]
        sa, sb = [one(A, i) for i in ia], [one(Z, i) for i in iz]
        for k in keys:
            res[k].append(np.mean([s[k] for s in sa]) - np.mean([s[k] for s in sb]))
    L += [f"## ToM test, age {b} ({nq} items, {int(fb.sum())} false belief)", "",
          "| arm | units | level | FB |", "|---|---|---|---|",
          f"| children | — | {np.nanmean(cr):.3f} | {np.nanmean(cr[fb]):.3f} |"]
    for a in mats:
        L.append(f"| {a} | {units[a]} | {pt[a]['level']:.3f} | {pt[a]['fb']:.3f} |")
    J[f"booklet {b}"] = {"points": pt, "units": units, "diff": {}}
    row = []
    for k in keys:
        d = pt[A][k] - pt[Z][k]; lo, hi = q(res[k])
        J[f"booklet {b}"]["diff"][k] = {"diff": d, "ci": [lo, hi]}
        row.append(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    L += ["", f"| {A} − {Z} (pooled) | level | FB |", "|---|---|---|", "| | " + " | ".join(row) + " |", ""]


def talk(b, rng, L, J):
    data = {a: [x for x in (RR.load(d, b) for d in ds) if x] for a, ds in TALK.items()}
    keys = sorted(set.intersection(*[set(x) for v in data.values() for x in v]))
    gold = np.array([len(data[A][0][k]["gold"]) for k in keys])
    gen = {a: [np.array([len(x[k]["gen"]) for k in keys]) for x in v] for a, v in data.items()}
    units = {a: len(v) for a, v in gen.items()}

    def st(g, idx=None):
        c = gold if idx is None else gold[idx]; g = g if idx is None else g[idx]
        return {"W1": RR.w1(g, c), "|≤2 gap|": abs((g <= 2).mean() - (c <= 2).mean())}
    ks = ["W1", "|≤2 gap|"]
    pt = {a: {k: float(np.mean([st(g)[k] for g in v])) for k in ks} for a, v in gen.items()}
    res = {k: [] for k in ks}
    n = len(keys)
    for _ in range(B):
        idx = rng.integers(0, n, n)
        ia, iz = rng.integers(0, units[A], units[A]), rng.integers(0, units[Z], units[Z])
        sa, sb = [st(gen[A][i], idx) for i in ia], [st(gen[Z][i], idx) for i in iz]
        for k in ks:
            res[k].append(np.mean([s[k] for s in sa]) - np.mean([s[k] for s in sb]))
    L += [f"## Talk, age {b} ({n} openings common to every unit)", "", "| arm | units | W1 | |≤2 gap| |", "|---|---|---|---|"]
    for a in gen:
        L.append(f"| {a} | {units[a]} | {pt[a]['W1']:.3f} | {pt[a]['|≤2 gap|']:.3f} |")
    J[f"talk {b}"] = {"points": pt, "n_slots": n, "units": units, "diff": {}}
    row = []
    for k in ks:
        d = pt[A][k] - pt[Z][k]; lo, hi = q(res[k])
        J[f"talk {b}"]["diff"][k] = {"diff": d, "ci": [lo, hi]}
        row.append(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    L += ["", f"| {A} − {Z} (pooled) | W1 | |≤2 gap| |", "|---|---|---|", "| | " + " | ".join(row) + " |", ""]


def main():
    J = {}
    L = ["# Trace-only steering, r against random directions, pooled", "",
         f"Hierarchical bootstrap ({B:,}): units (training runs; random draws) resampled, then items/children/episodes or openings. "
         "Point = mean over units of the per-unit statistic.", ""]
    for i, b in enumerate(("4", "5-6")):
        booklet(b, np.random.default_rng([0, i, 0]), L, J)
        talk(b, np.random.default_rng([0, i, 1]), L, J)
    out = ROOT / "data/train_runs/review_cpu"
    out.mkdir(parents=True, exist_ok=True)
    (out / "review1118_pooled.md").write_text("\n".join(L) + "\n"); (out / "review1118_pooled.json").write_text(json.dumps(J, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
