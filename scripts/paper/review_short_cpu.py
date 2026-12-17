#!/usr/bin/env python3
"""CPU checks for the short-paper draft after the 3-reviewer attack (2026-11-10). One source for every number, ages 4 and 5-6.

  1. booklet, per arm: level, false-belief items, other items, selectivity (FB - other) with two-level bootstrap CIs, msd, rho;
     the children's own selectivity
  2. the 11-10 hypotheses as written (docs/experiments/2026-10-29_construct_steer_27b_plan.md, "생각만 조향"), seed-paired:
     H1 speech (|<=2 gap|, W1: trace-only vs both-phase; auxiliary TOST vs alpha 0 at +-.03 / +-.25 on the 90% CI),
     H2 msd trace-only vs both-phase, H3 msd trace-only vs alpha 0 at age 4, H4 from the calibration files
  3. what a perfect simulator would score on the speech measures (W1, short-turn gap) with these slot counts

Trace-only and alpha-0 booklets are read from the scratch-scored copies until the chain assembles its own (pass ARM=DIR to
override); arms whose files do not exist yet are reported as pending.
  ~/anaconda3/bin/python scripts/paper/review_short_cpu.py  (needs the childsim env for spaCy-free replay_vocab: plain numpy is enough)
"""
import glob, json, os, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402
import review_replay_stats as RR  # noqa: E402

OUT = RB.OUT
BINS = ["4", "5-6"]
SEEDS = ["0", "2", "3"]
# arm -> seed -> booklet run (relative to data/generated/eng/saxe or absolute)
BOOK = {"alpha 0": {"0": "HF_27b_at4nokl_s0", "2": "HF_27b_at4nokl_s2", "3": "HF_27b_at4nokl_s3"},
        "both-phase": {"0": "BALR_27b_at4own", "2": "BALR_27b_at4nokl_s2own", "3": "BALR_27b_at4nokl_s3own"},
        "trace-only": {"0": "BALT_27b_at4own", "2": "BALT_27b_at4nokl_s2own", "3": "BALT_27b_at4nokl_s3own"},
        "trace-only random": {"0": "BALT_27b_at4ownR", "2": "BALT_27b_at4nokl_s2ownR", "3": "BALT_27b_at4nokl_s3ownR"},
        # auxiliary (added after the 11-10 00:50 registration): both-phase at the trace-only arm's calibration FB; answer-only
        "matched both-phase": {"2": "BALM_27b_at4nokl_s2own", "3": "BALM_27b_at4nokl_s3own"},
        "answer-only": {"0": "BALA_27b_at4own"},
        # auxiliary (11-12): text written into the trace (picked sentence per seed and age; ability lines), further random trace-only draws (seed 0)
        "text in trace": {"0": "BALX_27b_at4own", "2": "BALX_27b_at4nokl_s2own", "3": "BALX_27b_at4nokl_s3own"},
        "ability lines in trace": {"0": "BALXA_27b_at4own"},
        "random draw 3010": {"0": "BALT_27b_at4ownR3010"},
        "random draw 3011": {"0": "BALT_27b_at4ownR3011"},
        "random draw 3012": {"0": "BALT_27b_at4ownR3012"},
        "random draw 3013": {"0": "BALT_27b_at4ownR3013"},
        # prompting: API models, the base model and the child-style model itself (ability = the teacher prompt)
        "Gemini age prompt": {"0": "BAL_gemini_baseline"}, "GPT age prompt": {"0": "BAL_gpt_baseline"},
        "Gemini ability prompt": {"0": "gemini_teacher_bal"}, "GPT ability prompt": {"0": "gpt_teacher_bal"},
        "base age prompt": {"0": "early1110/HF_27b_base_age"}, "base ability prompt": {"0": "early1110/HF_27b_base_ability"},
        "child-style ability prompt": {"0": "early1110/HF_27b_at4nokl_s0_ability"}}
PROMPTS = [a for a in BOOK if a.endswith("prompt")]
# arm -> seed -> replay dir under data/generated/eng
SPEECH = {"alpha 0": {"0": "steer/q27_27b_at4nokl_hf", "2": "steer/hf_27b_at4nokl_s2", "3": "steer/hf_27b_at4nokl_s3"},
          "both-phase": {"0": "steer/q27_27b_at4own_steered", "2": "steer/q27_27b_at4nokl_s2own_steered", "3": "steer/q27_27b_at4nokl_s3own_steered"},
          "trace-only": {"0": "steer/q27_27b_at4ownT_steered", "2": "steer/q27_27b_at4nokl_s2ownT_steered", "3": "steer/hfT_27b_at4nokl_s3ownT"},
          "trace-only random": {"0": "steer/q27_27b_at4ownRT_steered", "2": "steer/hfT_27b_at4nokl_s2ownRT", "3": "steer/hfT_27b_at4nokl_s3ownRT"},
          "matched both-phase": {"2": "steer/hfM_27b_at4nokl_s2ownM", "3": "steer/hfM_27b_at4nokl_s3ownM"},
          "answer-only": {"0": "steer/hfA_27b_at4ownA"},
          "text in trace": {"0": "steer/hfX_27b_at4own", "2": "steer/hfX_27b_at4nokl_s2own", "3": "steer/hfX_27b_at4nokl_s3own"},
          "ability lines in trace": {"0": "steer/hfXA_27b_at4own"},
          "random draw 3010": {"0": "steer/hfT_27b_at4ownR3010T"},
          "random draw 3011": {"0": "steer/hfT_27b_at4ownR3011T"},
          "random draw 3012": {"0": "steer/hfT_27b_at4ownR3012T"},
          "random draw 3013": {"0": "steer/hfT_27b_at4ownR3013T"},
          "Gemini age prompt": {"0": "exp7/gemini-3.8-flash/baseline_scene"}, "GPT age prompt": {"0": "exp7/gpt-5.6-luna/baseline_scene"},
          "Gemini ability prompt": {"0": "exp7/gemini-3.8-flash/teacher"}, "GPT ability prompt": {"0": "exp7/gpt-5.6-luna/teacher"},
          "base age prompt": {"0": "steer/hf_27b_base_age"}, "base ability prompt": {"0": "steer/hf_27b_base_ability"},
          "child-style ability prompt": {"0": "steer/hf_27b_at4nokl_s0_ability"}}
CALIB = {"r": {"0": "27b_at4ownT", "2": "27b_at4nokl_s2ownT", "3": "27b_at4nokl_s3ownT"},
         "random": {"0": "27b_at4ownRT", "2": "27b_at4nokl_s2ownRT", "3": "27b_at4nokl_s3ownRT"}}
B = int(os.environ.get("REVIEW_B", 1000))          # 10000 for the long paper (11-11 reviewer round)
STEM = os.environ.get("REVIEW_STEM", "short_checks")  # output stem under review_cpu/, never overwrite an older stem
BS = {}  # (test label, seed, age) -> bootstrap draws of the |<=2 gap| and W1 differences, for p-values and Holm


def exists_book(run):
    return (RB.S / run / "scored_llm-gemini.jsonl").exists()


def pboot(v):
    """two-sided bootstrap p for a difference of 0 (share of draws on the far side of 0, doubled)"""
    v = np.asarray(v)[~np.isnan(v)]
    return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))) if len(v) else np.nan


def holm(ps):
    """Holm step-down adjusted p-values, same order as ps"""
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj.tolist()


def ci(v, lo=.025):
    v = np.sort(np.asarray(v)[~np.isnan(v)])
    return [float(v[int(lo * len(v))]), float(v[int((1 - lo) * len(v)) - 1])] if len(v) else [np.nan, np.nan]


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else RB.sg(x, d)


def fci(m, c, d=3):
    return f"{fmt(m, d)} [{fmt(c[0], d)}, {fmt(c[1], d)}]"


# --------------------------------------------------------------------------- booklet
def booklet(meta, kids, rng, L, J):
    mods = {(a, s): RB.load_model(run, meta) for a, d in BOOK.items() for s, run in d.items() if exists_book(run)}
    ref = mods[("both-phase", "0")]
    J["booklet"] = {}
    for b in BINS:
        given = {q for ep in ref[b].values() for e in ep.values() for q in e}
        qs = RB.item_set(meta, kids[b], given)
        fb = np.array([meta[q]["concept"].startswith("False Belief") for q in qs])
        cm = RB.child_mat(kids[b], qs)
        mats = {k: RB.Mat(m[b], qs) for k, m in mods.items() if b in m}
        nq = len(qs); ifb, ioth = np.flatnonzero(fb), np.flatnonzero(~fb)

        def sel(rate, qi_fb, qi_oth):
            return float(np.nanmean(rate[qi_fb]) - np.nanmean(rate[qi_oth]))
        # bootstrap: items within FB / other, child rows, episode rows (two-level)
        draws = defaultdict(list)
        for _ in range(B):
            qf, qo = rng.choice(ifb, len(ifb)), rng.choice(ioth, len(ioth))
            rc = cm.resample_rows(rng); crate = cm.rate(rc)
            draws["children"].append(sel(crate, qf, qo))
            for k, m in mats.items():
                draws[k].append(sel(m.rate(m.resample_rows(rng)), qf, qo))
        L += [f"### Age {b} — {nq} items ({int(fb.sum())} false belief)", "",
              "| arm | seed | level | FB items | other items | selectivity FB − other [95% CI] | msd | ρ |", "|---|---|---|---|---|---|---|---|"]
        cr = cm.rate()
        L.append(f"| children | — | {RB.f(np.nanmean(cr))} | {RB.f(np.nanmean(cr[fb]))} | {RB.f(np.nanmean(cr[~fb]))} | "
                 f"{fci(sel(cr, ifb, ioth), ci(draws['children']))} | — | — |")
        J["booklet"][b] = {"children": {"level": float(np.nanmean(cr)), "sel": sel(cr, ifb, ioth), "sel_ci": ci(draws["children"])}}
        for (a, s), m in sorted(mats.items(), key=lambda kv: (list(BOOK).index(kv[0][0]), kv[0][1])):
            r = m.rate(); st = RB.mstats(m, cm)
            J["booklet"][b][f"{a} s{s}"] = {"level": float(np.nanmean(r)), "fb": float(np.nanmean(r[fb])), "other": float(np.nanmean(r[~fb])),
                                             "sel": sel(r, ifb, ioth), "sel_ci": ci(draws[(a, s)]), "msd": st["msd"], "rho": st["rho"]}
            L.append(f"| {a} | {s} | {RB.f(np.nanmean(r))} | {RB.f(np.nanmean(r[fb]))} | {RB.f(np.nanmean(r[~fb]))} | "
                     f"{fci(sel(r, ifb, ioth), ci(draws[(a, s)]))} | {fmt(st['msd'])} | {fmt(st['rho'], 2)} |")
        pend = [f"{a} s{s}" for a, d in BOOK.items() for s, run in d.items() if (a, s) not in mats]
        L += ["", f"Pending (not generated or not scored yet): {', '.join(pend) or '—'}", ""]
        # H2 / H3: seed-paired msd differences, two-level bootstrap
        for hyp, (x, y) in (("H2 msd trace-only − both-phase", ("trace-only", "both-phase")), ("H3 msd trace-only − alpha 0", ("trace-only", "alpha 0")),
                            ("aux msd trace-only − matched both-phase", ("trace-only", "matched both-phase")),
                            ("aux msd trace-only − answer-only", ("trace-only", "answer-only"))):
            if hyp.startswith("H3") and b != "4":
                continue
            pairs = [((x, s), (y, s)) for s in SEEDS if (x, s) in mats and (y, s) in mats]
            if not pairs:
                L.append(f"- {hyp}: pending"); continue
            res = RB.boot(pairs, mats, cm, B, rng, two_level=True)
            parts = []
            J["booklet"][b][hyp] = {}
            for p in pairs:
                v = np.array(res[p]["msd"]); point = RB.mstats(mats[p[0]], cm)["msd"] - RB.mstats(mats[p[1]], cm)["msd"]
                c95, c90 = ci(v), ci(v, .05)
                J["booklet"][b][hyp][p[0][1]] = {"diff": point, "ci95": c95, "ci90": c90, "p": pboot(v)}
                parts.append(f"s{p[0][1]} {fci(point, c95)}")
            L.append(f"- {hyp} (negative = trace-only closer): " + "; ".join(parts))
        L.append("")


# --------------------------------------------------------------------------- speech
def speech(rng, L, J):
    J["speech"] = {}
    L += ["## Speech: H1 and the TOST against alpha 0", "",
          f"Slot-paired bootstrap ({B:,}) on the slots both arms answered. Distances: |≤2 gap| (model − child share of turns ≤ 2 tokens, absolute) "
          "and W1 (tokens). Negative difference = first arm closer to the children. Equivalence margins (11-10): ±.03 for the short-turn gap, "
          "±.25 for W1, on the 90% CI.", ""]
    raw = {(a, s): {b: RR.load(d, b) for b in BINS} for a, dd in SPEECH.items() for s, d in dd.items()}
    core = RR.rv.child_core(RR.BINS)
    arms = {b: {k: RR.Arm(v[b], sorted(v[b]), core[b]) for k, v in raw.items() if v[b]} for b in BINS}
    for b in BINS:
        # levels: length and the core-vocabulary rank correlation with the children (Table 1's core ρ; positive = closer)
        # no CI on the level: resampling slots duplicates rows and pulls a frequency-profile ρ down (percentile CI below the point);
        # the paired differences below share that bias on both sides
        L += [f"### Age {b}: levels", "", "| arm | seed | n | tokens (child) | ≤2 gap | W1 | core ρ |", "|---|---|---|---|---|---|---|"]
        J["speech"].setdefault(b, {})["levels"] = {}
        for (a, s), A in sorted(arms[b].items(), key=lambda kv: (list(SPEECH).index(kv[0][0]), kv[0][1])):
            st = RR.stats(A); n = len(A.keys)
            J["speech"][b]["levels"][f"{a} s{s}"] = st
            L.append(f"| {a} | {s} | {n} | {st['tok']:.2f} ({st['child_tok']:.2f}) | {fmt(st['le2_gap'], 2)} | {st['w1']:.2f} | {fmt(st['core_rho'], 2)} |")
        pend = [f"{a} s{s}" for (a, s), v in raw.items() if not v[b]]
        L += ["", f"Pending: {', '.join(pend) or '—'}", ""]
        L += [f"### Age {b}: paired differences", "",
              "| comparison | seed | n | |≤2 gap| diff [95% CI] | W1 diff [95% CI] | core ρ diff [95% CI] | 90% CI |≤2| | 90% CI W1 | equivalent? |",
              "|---|---|---|---|---|---|---|---|---|"]
        for lab, (x, y) in (("H1 trace-only − both-phase", ("trace-only", "both-phase")), ("TOST trace-only − alpha 0", ("trace-only", "alpha 0")),
                            ("both-phase − alpha 0", ("both-phase", "alpha 0")),
                            ("aux trace-only − matched both-phase", ("trace-only", "matched both-phase")),
                            ("aux matched both-phase − alpha 0", ("matched both-phase", "alpha 0")),
                            ("aux trace-only − answer-only", ("trace-only", "answer-only")),
                            ("aux answer-only − alpha 0", ("answer-only", "alpha 0")),
                            ("trace-only − child-style ability prompt", ("trace-only", "child-style ability prompt")),
                            ("child-style ability prompt − alpha 0", ("child-style ability prompt", "alpha 0"))):
            for s in SEEDS:
                if (x, s) not in raw or (y, s) not in raw:
                    continue
                X, Y = raw[(x, s)][b], raw[(y, s)][b]
                if not X or not Y:
                    L.append(f"| {lab} | {s} | pending | | | | | | |"); continue
                keys = sorted(set(X) & set(Y))
                xl = np.array([len(X[k]["gen"]) for k in keys]); yl = np.array([len(Y[k]["gen"]) for k in keys])
                cl = np.array([len(X[k]["gold"]) for k in keys])
                AX, AY = arms[b][(x, s)], arms[b][(y, s)]
                px, py = {k: i for i, k in enumerate(AX.keys)}, {k: i for i, k in enumerate(AY.keys)}
                ix, iy = np.array([px[k] for k in keys]), np.array([py[k] for k in keys])

                def d(idx):
                    gx = abs((xl[idx] <= 2).mean() - (cl[idx] <= 2).mean()); gy = abs((yl[idx] <= 2).mean() - (cl[idx] <= 2).mean())
                    rx = RR.rho(AX.mc, AX.mt, ix[idx], AX.cc, AX.ct, ix[idx]); ry = RR.rho(AY.mc, AY.mt, iy[idx], AY.cc, AY.ct, iy[idx])
                    return gx - gy, RR.w1(xl[idx], cl[idx]) - RR.w1(yl[idx], cl[idx]), rx - ry
                pt = d(np.arange(len(keys)))
                bs = np.array([d(rng.integers(0, len(keys), len(keys))) for _ in range(B)])
                BS[(lab, s, b)] = bs
                c95g, c95w, c90g, c90w, c95r = ci(bs[:, 0]), ci(bs[:, 1]), ci(bs[:, 0], .05), ci(bs[:, 1], .05), ci(bs[:, 2])
                eq = (c90g[0] > -.03 and c90g[1] < .03, c90w[0] > -.25 and c90w[1] < .25)
                J["speech"][b][f"{lab} s{s}"] = {"n": len(keys), "le2": pt[0], "le2_ci": c95g, "w1": pt[1], "w1_ci": c95w,
                                                  "core_rho": pt[2], "core_rho_ci": c95r, "le2_ci90": c90g, "w1_ci90": c90w, "equiv": eq,
                                                  "le2_p": pboot(bs[:, 0]), "w1_p": pboot(bs[:, 1]),
                                                  # post hoc (11-11): equivalence margin from the perfect-simulator floor's 95% bound
                                                  "equiv_floor": (c90g[0] > -.05 and c90g[1] < .05, c90w[0] > -.25 and c90w[1] < .25)}
                L.append(f"| {lab} | {s} | {len(keys)} | {fci(pt[0], c95g, 2)} | {fci(pt[1], c95w, 2)} | {fci(pt[2], c95r, 2)} | [{fmt(c90g[0], 2)}, {fmt(c90g[1], 2)}] | "
                         f"[{fmt(c90w[0], 2)}, {fmt(c90w[1], 2)}] | {'≤2: yes' if eq[0] else '≤2: no'}, {'W1: yes' if eq[1] else 'W1: no'} |")
        L.append("")
    # perfect-simulator floor: a model whose turns are independent draws from the children's distribution, same n
    L += ["## Speech floor: what a perfect simulator scores with these slots", "",
          f"Each slot's child length distribution is approximated by the pooled child lengths of that age; a perfect simulator draws its turn "
          f"independently from it ({B:,} draws). Also: two random halves of the real children against each other (W1 rescaled to n).", "",
          "| age | n | W1 perfect sim, mean [95%] | |≤2 gap| perfect sim, mean [95%] | W1 child half vs half (raw, n/2 each) |", "|---|---|---|---|---|"]
    J["floor"] = {}
    for b in BINS:
        X = raw[("alpha 0", "0")][b]
        cl = np.array([len(v["gold"]) for v in X.values()]); n = len(cl)
        w, g, h = [], [], []
        for _ in range(B):
            m = rng.choice(cl, n)
            w.append(RR.w1(m, cl)); g.append(abs((m <= 2).mean() - (cl <= 2).mean()))
            p = rng.permutation(n); h.append(RR.w1(cl[p[:n // 2]], cl[p[n // 2:]]))
        J["floor"][b] = {"w1": float(np.mean(w)), "w1_ci": ci(w), "le2": float(np.mean(g)), "le2_ci": ci(g), "half": float(np.mean(h))}
        L.append(f"| {b} | {n} | {fci(np.mean(w), ci(w), 2)} | {fci(np.mean(g), ci(g), 3)} | {fmt(np.mean(h), 2)} |")
    L.append("")


# --------------------------------------------------------------------------- the 11-10 hypotheses under their own rule
def verdicts(L, J):
    """H1 as written on 11-10: a measure x age cell is 'closer' only if all three seed pairs point the same way and at least two 95% CIs
    exclude 0. Also Holm over the 12 H1 tests, over the 8 auxiliary matched-arm tests and over the 3 H3 tests (added 11-11, post hoc)."""
    sp = J["speech"]
    L += ["## Hypotheses under the rule written on 11-10", "",
          "Cell rule: all three seed pairs in the same direction and at least two 95% CIs excluding 0. Holm adjustment over each family "
          "(added 11-11 after the reviewer round; not part of the 11-10 rule).", "",
          "| test | age | measure | per seed: diff (p, Holm p) | same direction | CIs excluding 0 | cell verdict (11-10 rule) | Holm < .05 |",
          "|---|---|---|---|---|---|---|---|"]
    J["verdicts"] = {}
    for fam, lab, seeds in (("H1", "H1 trace-only − both-phase", SEEDS), ("aux", "aux trace-only − matched both-phase", ["2", "3"])):
        cells = [(b, m) for b in BINS for m in ("le2", "w1")]
        tests = [(b, m, s) for b, m in cells for s in seeds if f"{lab} s{s}" in sp[b]]
        ps = [sp[b][f"{lab} s{s}"][f"{m}_p"] for b, m, s in tests]
        adj = dict(zip(tests, holm(ps))) if ps else {}
        for b, m in cells:
            rows = [(s, sp[b][f"{lab} s{s}"]) for s in seeds if f"{lab} s{s}" in sp[b]]
            if not rows:
                continue
            ds = [r[m] for _, r in rows]; cis = [r[f"{m}_ci"] for _, r in rows]
            same = all(x < 0 for x in ds) or all(x > 0 for x in ds)
            nex = sum(c[0] > 0 or c[1] < 0 for c in cis)
            ok = same and all(x < 0 for x in ds) and nex >= min(2, len(rows))
            nh = sum(adj[(b, m, s)] < .05 for s, _ in rows)
            J["verdicts"][f"{fam} {b} {m}"] = {"same": same, "n_excl": nex, "closer": ok, "holm": {s: adj[(b, m, s)] for s, _ in rows}}
            L.append(f"| {fam} | {b} | {'|≤2 gap|' if m == 'le2' else 'W1'} | " +
                     "; ".join(f"s{s} {fmt(r[m], 2)} (p {r[f'{m}_p']:.3f}, {adj[(b, m, s)]:.3f})" for s, r in rows) +
                     f" | {'yes' if same else 'no'} | {nex}/{len(rows)} | {'closer' if ok else 'not met'} | {nh}/{len(rows)} |")
    # H3 with Holm over the three seeds
    h3 = J["booklet"]["4"].get("H3 msd trace-only − alpha 0", {})
    if h3:
        adj = holm([v["p"] for v in h3.values()])
        L += ["", "H3 (age-4 msd, trace-only − alpha 0), Holm over three seeds: " +
              "; ".join(f"s{s} {fmt(v['diff'])} {fci(v['diff'], v['ci95'])[len(fmt(v['diff'])):]} p {v['p']:.3f}, Holm {a:.3f}"
                        for (s, v), a in zip(h3.items(), adj))]
    # equivalence with the floor-based margin (post hoc)
    L += ["", "Equivalence to alpha 0 on the 90% CI, margins as written (±.03 |≤2|, ±.25 W1) and post hoc from the floor (±.05 |≤2|, ±.25 W1):", ""]
    for b in BINS:
        for s in SEEDS:
            r = sp[b].get(f"TOST trace-only − alpha 0 s{s}")
            if r:
                L.append(f"- {b} s{s}: written ≤2 {'yes' if r['equiv'][0] else 'no'}, W1 {'yes' if r['equiv'][1] else 'no'}; "
                         f"floor margin ≤2 {'yes' if r['equiv_floor'][0] else 'no'}, W1 {'yes' if r['equiv_floor'][1] else 'no'}")
    L.append("")


# --------------------------------------------------------------------------- calibration (H4 first clause, and r itself)
def calib(L, J):
    L += ["## Calibration stories, age 4 false-belief pass by α (trace-only; target .43, H4 bar .60)", "",
          "| direction | seed | α grid: FB pass | minimum | reaches .43? | below .60? |", "|---|---|---|---|---|---|"]
    J["calib"] = {}
    for d, dd in CALIB.items():
        for s, k in dd.items():
            rows = {}
            for f in glob.glob(str(ROOT / f"data/steer/calib_lc{k}a*-L24.json")):
                rows.update(json.load(open(f)))
            merged = ROOT / f"data/steer/calib_lc{k}P_L24.json"     # the released merged file (alpha 0 cells dropped)
            if not rows and merged.exists():
                rows = {key: v for key, v in json.load(open(merged)).items() if float(key.split("|")[0]) != 0}
            pts = sorted((float(key.split("|")[0]), v["fb"]["belief"]) for key, v in rows.items() if key.split("|")[1] == "4")
            if not pts:
                L.append(f"| {d} | {s} | pending | | | |"); continue
            mn = min(p[1] for p in pts)
            J["calib"][f"{d} s{s}"] = {"grid": pts, "min": mn}
            L.append(f"| {d} | {s} | {' · '.join(f'{a:g}: {v:.2f}' for a, v in pts)} | {mn:.2f} | {'yes' if mn <= .43 else 'no'} | {'yes' if mn < .60 else 'no'} |")
    L.append("")


def main():
    if os.environ.get("REVIEW_FROZEN"):   # (2026-11-13) read every booklet from the snapshot saxe/_frozen_1113 (MANIFEST.tsv)
        for d in BOOK.values():
            for s, run in d.items():
                d[s] = f"_frozen_1113/pre1110/{Path(run).name}" if os.path.isabs(run) else f"_frozen_1113/{run}"
    for a in sys.argv[1:]:
        k, v = a.split("=", 1); arm, s = k.rsplit(" s", 1); BOOK[arm][s] = v
    rng = np.random.default_rng(0)
    meta, _ = RB.battery_meta(); kids = RB.load_kids(meta)
    J = {}
    L = ["# Short-paper CPU checks (2026-11-10)", "",
         "## Booklet: one source for every number (T0 item sets, ages 4 and 5–6)", "",
         "Level and category means over the same items for every arm. Selectivity = FB items − other items; CI = two-level bootstrap "
         f"(items within each group, children, episodes; {B:,}). msd = debiased mean squared item distance to the children.", ""]
    booklet(meta, kids, rng, L, J)
    speech(rng, L, J)
    verdicts(L, J)
    calib(L, J)
    (OUT / f"{STEM}.json").write_text(json.dumps(J, indent=1, default=str))
    (OUT / f"{STEM}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
