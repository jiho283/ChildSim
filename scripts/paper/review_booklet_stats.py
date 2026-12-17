#!/usr/bin/env python3
"""Shared ToM-test helpers (children's per-item answers, model runs, item sets) and the age-4 norm group.

Child data: the open per-child answers (ToMBooklet{1,2}-Data.xlsx) with the same inclusion rule as
build_saxe_booklet.build_norms. Model data: scored_llm-gemini.jsonl of each run (Gemini judge, as in the paper).
Item set per age: T0 coded items answered by >= 8 children of that age (28 at 4, 71 at 5-6 / 7-8), as the paper.

Run as a script, it writes the age-4 norm group (Section 5): how many of the 34 age-4 children are 3;6-3;11, and how
the 4;0-4;11 children alone score on the 28 items (all items, the six false-belief items, and false belief with the
four moral-judgement-under-false-belief items counted in).

  python scripts/paper/review_booklet_stats.py  -> data/generated/eng/paper/review_cpu/{stats.json,stats.md}
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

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
    """{qid: {booklet, tier, concept}} for the coded, non-control items of the ToM test"""
    bat = json.loads((ROOT / "data/probes/saxe_booklet.json").read_text())
    meta = {}
    for bk in bat["booklets"]:
        for st in bk["stories"]:
            for s in st["steps"]:
                if s["kind"] == "ask" and s.get("coded") and s.get("qtype") != "Control":
                    meta[s["qid"]] = {"booklet": bk["id"], "tier": s.get("visual_tier", "T0"),
                                      "concept": s.get("concept") or ""}
    return meta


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


def child_mat(kids_bin, qids):
    return Mat({bk: {sid: rec["ans"] for sid, rec in d.items()} for bk, d in kids_bin.items()}, qids)


def item_set(meta, kids_bin, given):
    """given = qids the model is asked at that age (the age-4 booklet is shortened)"""
    qs = sorted(q for q, m in meta.items() if m["tier"] == "T0" and q in given)
    cm = child_mat(kids_bin, qs)
    return [q for q, n in zip(qs, cm.n()) if n >= MIN_CHILD]


# --------------------------------------------------------------------------- report
def f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace("0.", ".", 1) if x >= 0 else f"−{-x:.{d}f}".replace("0.", ".", 1)


def sg(x, d=3):
    return ("+" if x >= 0 else "−") + f"{abs(x):.{d}f}".replace("0.", ".", 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = battery_meta()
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
