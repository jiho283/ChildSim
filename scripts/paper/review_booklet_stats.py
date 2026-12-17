#!/usr/bin/env python3
"""Shared ToM-test helpers (children's per-item answers, model runs, item sets, bootstrap) and the age-4 norm group.

Child data: the open per-child answers (ToMBooklet{1,2}-Data.xlsx) with the same inclusion rule as
build_saxe_booklet.build_norms. Model data: scored_llm-gemini.jsonl of each run (Gemini judge, as in the paper).
Item set per age: T0 coded items answered by >= 8 children of that age (28 at 4, 71 at 5-6 / 7-8), as the paper.

Run as a script, it writes the age-4 norm group (Appendix D.1): how many of the 34 age-4 children are 3;6-3;11, and how
the 4;0-4;11 children alone score on the 28 items (all items, the six false-belief items, and false belief counting the
four moral-judgement-under-false-belief items).

  ~/anaconda3/bin/python scripts/paper/review_booklet_stats.py  -> data/generated/eng/paper/review_cpu/{stats.json,stats.md}
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import build_saxe_booklet as BSB  # noqa: E402

S = ROOT / "data/generated/eng/saxe"
OUT = ROOT / "data/generated/eng/paper/review_cpu"
BINS = ["4", "5-6", "7-8", "9-10"]
MIN_CHILD = 8

R = {"s0": "BALR_27b_at4own", "s2": "BALR_27b_at4nokl_s2own", "s3": "BALR_27b_at4nokl_s3own"}
# --------------------------------------------------------------------------- data
def battery_meta():
    bat = json.loads((ROOT / "data/probes/saxe_booklet.json").read_text())
    meta = {}
    for bk in bat["booklets"]:
        for st in bk["stories"]:
            for s in st["steps"]:
                if s["kind"] == "ask" and s.get("coded") and s.get("qtype") != "Control":
                    meta[s["qid"]] = {"booklet": bk["id"], "tier": s.get("visual_tier", "T0"),
                                      "concept": s.get("concept") or ""}
    return meta, bat["child_norms"]


def load_kids(meta):
    """{bin: {"B1"|"B2": {sid: {"age": a, "ans": {qid: 0|1}}}}} with build_norms' inclusion rule."""
    out = defaultdict(lambda: defaultdict(dict))
    for fname, booklet in (("ToMBooklet1-Data.xlsx", "B1"), ("ToMBooklet2-Data.xlsx", "B2")):
        kids = BSB.load_children(BSB.DATA_DIR / fname)
        for d in BSB.load_rows(BSB.DATA_DIR / fname):
            kid = kids.get(d["subID"])
            if kid is None or kid["asd"] or not kid["bin"]:
                continue
            inc, err = str(d.get("Include?", "")).strip(), str(d.get("Exp Error?", "")).strip()
            ans, qid = str(d.get("Answer (0 /1)", "")).strip(), str(d.get("Question_ID", "")).strip()
            if inc != "1" or err == "1" or ans not in ("0", "1") or qid not in meta:
                continue
            rec = out[kid["bin"]][booklet].setdefault(d["subID"], {"age": kid["age"], "ans": {}})
            rec["ans"][qid] = int(ans)
    return out


def load_model(run, meta):
    """{bin: {booklet: {episode: {qid: score}}}}, coded non-control items, invalid answers dropped."""
    out = defaultdict(lambda: defaultdict(dict))
    for line in (S / run / "scored_llm-gemini.jsonl").open():
        r = json.loads(line)
        if r.get("kind") != "ask" or r["qid"] not in meta or r.get("score") is None:
            continue
        out[r["target_bin"]][r["booklet"]].setdefault(r["episode"], {})[r["qid"]] = float(r["score"] > 0)
    return out


class Mat:
    """rows (children or episodes) x items, NaN where not answered; rows grouped by booklet."""

    def __init__(self, recs_by_booklet, qids):
        rows, grp = [], []
        for bk, recs in recs_by_booklet.items():
            for rec in recs.values():
                rows.append([rec.get(q, np.nan) for q in qids])
                grp.append(bk)
        self.X = np.array(rows, dtype=float).reshape(len(rows), len(qids))
        self.groups = [np.flatnonzero(np.array(grp) == g) for g in sorted(set(grp))]

    def rate(self, rows=None):
        X = self.X if rows is None else self.X[rows]
        with np.errstate(invalid="ignore"):
            return np.nanmean(X, axis=0)

    def n(self, rows=None):
        X = self.X if rows is None else self.X[rows]
        return np.sum(~np.isnan(X), axis=0)

    def resample_rows(self, rng):
        return np.concatenate([rng.choice(g, size=len(g), replace=True) for g in self.groups])


def child_mat(kids_bin, qids, age_min=None):
    recs = {bk: {sid: rec["ans"] for sid, rec in d.items() if age_min is None or rec["age"] >= age_min}
            for bk, d in kids_bin.items()}
    return Mat(recs, qids)


def item_set(meta, kids_bin, given, age_min=None):
    """given = qids the model is asked at that age (the age-4 booklet is shortened)"""
    qs = sorted(q for q, m in meta.items() if m["tier"] == "T0" and q in given)
    cm = child_mat(kids_bin, qs, age_min)
    return [q for q, n in zip(qs, cm.n()) if n >= MIN_CHILD]


# --------------------------------------------------------------------------- metrics
def metrics(m, c, km=None, kc=None):
    """km / kc = answers per item (model episodes, children). With them, the debiased distance: per item
    (m - c)^2 - m(1-m)/(km-1) - c(1-c)/(kc-1) is unbiased for the squared distance between the TRUE rates, so its
    mean (msd) has no noise floor; msd = level^2 + shape^2 exactly (level^2 debiased with the variance of the mean)."""
    ok = ~(np.isnan(m) | np.isnan(c))
    if km is not None:
        ok &= (km >= 2) & (kc >= 2)
    m, c = m[ok], c[ok]
    d = m - c
    out = {"n": int(ok.sum()), "mean": float(m.mean()), "child": float(c.mean()),
           "absdiff": float(np.abs(d).mean()), "level": float(abs(d.mean())),
           "shape": float(np.abs(d - d.mean()).mean()),
           "rho": float(spearmanr(m, c)[0]) if m.std() > 0 and c.std() > 0 else float("nan")}
    if km is not None:
        vm, vc = m * (1 - m) / (km[ok] - 1), c * (1 - c) / (kc[ok] - 1)
        msd = float(np.mean(d ** 2 - vm - vc))
        lev2 = float(d.mean() ** 2 - np.sum(vm + vc) / len(d) ** 2)
        out.update({"msd": msd, "level2": lev2, "shape2": msd - lev2,
                    "rms_db": float(np.sign(msd) * np.sqrt(abs(msd))),
                    "level_db": float(np.sign(lev2) * np.sqrt(abs(lev2))),
                    "shape_db": float(np.sign(msd - lev2) * np.sqrt(abs(msd - lev2)))})
    return out


def mstats(mat, cm, rows_m=None, rows_c=None, qi=None):
    m, km = mat.rate(rows_m), mat.n(rows_m)
    c, kc = cm.rate(rows_c), cm.n(rows_c)
    if qi is not None:
        m, km, c, kc = m[qi], km[qi], c[qi], kc[qi]
    return metrics(m, c, km, kc)


def ci(x):
    x = np.sort(np.asarray(x)[~np.isnan(x)])
    return [float(x[int(.025 * len(x))]), float(x[int(.975 * len(x)) - 1])]


# --------------------------------------------------------------------------- 1. noise floor
def floor_parametric(c_rate, c_n, k, reps, rng):
    p = np.clip(c_rate, 0, 1)
    out = defaultdict(list)
    for _ in range(reps):
        m = rng.binomial(k, p) / k
        c = rng.binomial(c_n, p) / c_n
        for key, v in metrics(m, c).items():
            if key in ("absdiff", "level", "shape", "rho"):
                out[key].append(v)
    return {key: {"mean": float(np.nanmean(v)), "ci": ci(v)} for key, v in out.items()}


def floor_heldout(cm, k, reps, rng):
    """k children per booklet play the simulator, the others are the norm; items need >= MIN_CHILD in the norm."""
    out = defaultdict(list)
    for _ in range(reps):
        sim, rest = [], []
        for g in cm.groups:
            perm = rng.permutation(g)
            sim.append(perm[:k]); rest.append(perm[k:])
        sim, rest = np.concatenate(sim), np.concatenate(rest)
        m, c = cm.rate(sim), cm.rate(rest)
        nrest = np.sum(~np.isnan(cm.X[rest]), axis=0)
        nsim = np.sum(~np.isnan(cm.X[sim]), axis=0)
        keep = (nrest >= MIN_CHILD) & (nsim >= 4)
        for key, v in metrics(m[keep], c[keep]).items():
            if key in ("absdiff", "level", "shape", "rho"):
                out[key].append(v)
    return {key: {"mean": float(np.nanmean(v)), "ci": ci(v)} for key, v in out.items()}


def splithalf_rho(cm, reps, rng):
    raw = []
    for _ in range(reps):
        a, b = [], []
        for g in cm.groups:
            perm = rng.permutation(g); h = len(g) // 2
            a.append(perm[:h]); b.append(perm[h:])
        ra, rb = cm.rate(np.concatenate(a)), cm.rate(np.concatenate(b))
        ok = ~(np.isnan(ra) | np.isnan(rb))
        raw.append(spearmanr(ra[ok], rb[ok])[0])
    raw = np.array(raw)
    sb = 2 * raw / (1 + raw)
    return {"half": float(np.nanmean(raw)), "spearman_brown": float(np.nanmean(sb)), "sb_ci": ci(sb)}


# --------------------------------------------------------------------------- 3. bootstrap
def boot(pairs, mats, cm, B, rng, two_level=True):
    """paired differences r - X of absdiff / level / shape / rho; returns {pair: {key: [values]}}"""
    nq = cm.X.shape[1]
    res = {p: defaultdict(list) for p in pairs}
    arms = sorted({a for p in pairs for a in p})
    for _ in range(B):
        qi = rng.integers(0, nq, nq)
        rc = cm.resample_rows(rng) if two_level else None
        M = {a: mstats(mats[a], cm, mats[a].resample_rows(rng) if two_level else None, rc, qi) for a in arms}
        for p in pairs:
            for key in ("absdiff", "level", "shape", "rho", "msd", "level2", "shape2"):
                res[p][key].append(M[p[0]][key] - M[p[1]][key])
    return res


# --------------------------------------------------------------------------- report
def f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace("0.", ".", 1) if x >= 0 else f"−{-x:.{d}f}".replace("0.", ".", 1)


def sg(x, d=3):
    return ("+" if x >= 0 else "−") + f"{abs(x):.{d}f}".replace("0.", ".", 1)


def fci(v):
    return f"[{sg(v[0])}, {sg(v[1])}]"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, _ = battery_meta()
    kids = load_kids(meta)["4"]
    ref = load_model(R["s0"], meta)["4"]                      # the items the model was given at 4
    qs = item_set(meta, kids, {q for ep in ref.values() for e in ep.values() for q in e})
    fb = np.array([meta[q]["concept"].startswith("False Belief") for q in qs])
    fbm = np.array(["false" in meta[q]["concept"].lower() for q in qs])     # + moral judgement under false belief
    ages = [r["age"] for d in kids.values() for r in d.values()]

    def rate(lo, hi):
        return Mat({bk: {s: r["ans"] for s, r in d.items() if lo <= r["age"] < hi} for bk, d in kids.items()}, qs).rate()

    r_all, r3, r4 = rate(0, 99), rate(0, 4), rate(4, 99)
    A = {"items": len(qs), "n_children": len(ages), "n_children_3": sum(x < 4 for x in ages),
         "n_children_4": sum(x >= 4 for x in ages), "child_mean_all": float(np.nanmean(r_all)),
         "child_mean_3": float(np.nanmean(r3)), "child_mean_4": float(np.nanmean(r4)),
         "fb_items": int(fb.sum()), "fb_moral_items": int(fbm.sum()),
         "child_fb_other": [float(np.nanmean(r4[fb])), float(np.nanmean(r4[~fb]))],
         "child_fb_incl_moral_4": float(np.nanmean(r4[fbm])), "child_fb_all": float(np.nanmean(r_all[fb]))}
    L = ["# Age-4 norm group (ToM test, booklet 2)", "",
         f"{A['n_children']} children: {A['n_children_3']} aged 3;6–3;11, {A['n_children_4']} aged 4;0–4;11. {A['items']} items.", "",
         f"- all children: {f(A['child_mean_all'], 2)} (false belief, {A['fb_items']} items: {f(A['child_fb_all'], 2)})",
         f"- 3;6–3;11: {f(A['child_mean_3'], 2)}",
         f"- 4;0–4;11: {f(A['child_mean_4'], 2)}; false belief {f(A['child_fb_other'][0], 2)} ({A['fb_items']} items), "
         f"{f(A['child_fb_incl_moral_4'], 2)} with the moral-judgement items ({A['fb_moral_items']} items)", ""]
    (OUT / "stats.json").write_text(json.dumps({"age4_only": A}, indent=1))
    (OUT / "stats.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
