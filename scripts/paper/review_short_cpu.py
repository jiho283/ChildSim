#!/usr/bin/env python3
"""ToM test and talk of the main systems at ages 4 and 5-6, per training run (Tables 1 and 14), and the talk tests of
Table 15 / Appendix C.1.

  1. ToM test, per arm and run: level and false-belief items on the item set of each age (review_booklet_stats.py),
     next to the children's; mean +- SD over runs.
  2. talk, per arm and run, on every opening the arm answered: tokens per turn, short-turn gap (model - children share of
     turns of <= 2 tokens), W1 and core-vocabulary rho; mean +- SD over runs.
  3. opening-paired bootstrap (REVIEW_B draws) of the |<=2 gap| and W1 differences, trace-only minus both-phase and minus
     the unsteered model (alpha 0), per run and age, on the openings both arms answered: Holm-adjusted p-values over the
     twelve trace-only - both-phase tests, and equivalence of trace-only steering to alpha 0 on W1 (90% interval within
     +-.25 tokens). Each bootstrap has its own random stream.

Run through review_final_1115.py (run/07_tables.sh), which adds training to fail by age. Environment: REVIEW_FROZEN=1 reads
the ToM-test arms from the snapshot saxe/_frozen_1113, REVIEW_B sets the bootstrap draws, REVIEW_STEM the output name under
data/generated/eng/paper/review_cpu/. Arguments "ARM sRUN=DIR" add or replace a ToM-test arm (DIR under saxe/).
"""
import json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402
import review_replay_stats as RR  # noqa: E402

OUT = RB.OUT
BINS = ["4", "5-6"]
SEEDS = ["0", "2", "3"]
# arm -> training seed -> ToM-test arm (under data/generated/eng/saxe)
BOOK = {"alpha 0": {"0": "HF_27b_at4nokl_s0", "2": "HF_27b_at4nokl_s2", "3": "HF_27b_at4nokl_s3"},
        "both-phase": {"0": "BALR_27b_at4own", "2": "BALR_27b_at4nokl_s2own", "3": "BALR_27b_at4nokl_s3own"},
        "trace-only": {"0": "BALT_27b_at4own", "2": "BALT_27b_at4nokl_s2own", "3": "BALT_27b_at4nokl_s3own"},
        "trace-only random": {"0": "BALT_27b_at4ownR", "2": "BALT_27b_at4nokl_s2ownR", "3": "BALT_27b_at4nokl_s3ownR"},
        "matched both-phase": {"2": "BALM_27b_at4nokl_s2own", "3": "BALM_27b_at4nokl_s3own"},
        "answer-only": {"0": "BALA_27b_at4own"},
        "text in trace": {"0": "BALX_27b_at4own", "2": "BALX_27b_at4nokl_s2own", "3": "BALX_27b_at4nokl_s3own"}}
# arm -> training seed -> talk folder (under data/generated/eng)
SPEECH = {"alpha 0": {"0": "steer/q27_27b_at4nokl_hf", "2": "steer/hf_27b_at4nokl_s2", "3": "steer/hf_27b_at4nokl_s3"},
          "both-phase": {"0": "steer/q27_27b_at4own_steered", "2": "steer/q27_27b_at4nokl_s2own_steered", "3": "steer/q27_27b_at4nokl_s3own_steered"},
          "trace-only": {"0": "steer/q27_27b_at4ownT_steered", "2": "steer/q27_27b_at4nokl_s2ownT_steered", "3": "steer/hfT_27b_at4nokl_s3ownT"},
          "trace-only random": {"0": "steer/q27_27b_at4ownRT_steered", "2": "steer/hfT_27b_at4nokl_s2ownRT", "3": "steer/hfT_27b_at4nokl_s3ownRT"},
          "matched both-phase": {"2": "steer/hfM_27b_at4nokl_s2ownM", "3": "steer/hfM_27b_at4nokl_s3ownM"},
          "answer-only": {"0": "steer/hfA_27b_at4ownA"},
          "text in trace": {"0": "steer/hfX_27b_at4own", "2": "steer/hfX_27b_at4nokl_s2own", "3": "steer/hfX_27b_at4nokl_s3own"}}
# the snapshot holds three run-1/run-2 arms under these names (freeze_snapshot.ALIASES)
FROZEN_ALIAS = {"HF_27b_at4nokl_s0": "pre1110/HF0_s0", "BALT_27b_at4own": "pre1110/BALT_s0", "BALT_27b_at4nokl_s2own": "pre1110/BALT_s2"}
# talk tests: label, first arm, second arm (difference = first - second)
TESTS = [("H1 trace-only − both-phase", "trace-only", "both-phase"), ("TOST trace-only − alpha 0", "trace-only", "alpha 0")]
B = int(os.environ.get("REVIEW_B", 1000))
STEM = os.environ.get("REVIEW_STEM", "short_checks")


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


def mean_sd(v):
    v = np.asarray(v, float)
    return f"{RB.f(v.mean(), 2)} ± {RB.f(v.std(ddof=1), 2)}" if len(v) > 1 else RB.f(v.mean(), 2)


# --------------------------------------------------------------------------- ToM test
def booklet(meta, kids, L, J):
    mods = {(a, s): RB.load_model(run, meta) for a, d in BOOK.items() for s, run in d.items() if exists_book(run)}
    ref = mods[("both-phase", "0")]
    J["booklet"] = {}
    for b in BINS:
        given = {q for ep in ref[b].values() for e in ep.values() for q in e}
        qs = RB.item_set(meta, kids[b], given)
        fb = np.array([meta[q]["concept"].startswith("False Belief") for q in qs])
        cr = RB.child_mat(kids[b], qs).rate()
        mats = {k: RB.Mat(m[b], qs) for k, m in mods.items() if b in m}
        L += [f"### Age {b} — {len(qs)} items ({int(fb.sum())} false belief)", "",
              "| arm | run | level | FB items |", "|---|---|---|---|",
              f"| children | — | {RB.f(np.nanmean(cr))} | {RB.f(np.nanmean(cr[fb]))} |"]
        J["booklet"][b] = {"children": {"level": float(np.nanmean(cr)), "fb": float(np.nanmean(cr[fb]))}}
        for (a, s), m in sorted(mats.items(), key=lambda kv: (list(BOOK).index(kv[0][0]), kv[0][1])):
            r = m.rate()
            J["booklet"][b][f"{a} s{s}"] = {"level": float(np.nanmean(r)), "fb": float(np.nanmean(r[fb]))}
            L.append(f"| {a} | {s} | {RB.f(np.nanmean(r))} | {RB.f(np.nanmean(r[fb]))} |")
        L += ["", "| arm | runs | level, mean ± SD | FB items, mean ± SD |", "|---|---|---|---|"]
        for a in BOOK:
            v = [J["booklet"][b][f"{a} s{s}"] for s in BOOK[a] if f"{a} s{s}" in J["booklet"][b]]
            if v:
                L.append(f"| {a} | {len(v)} | {mean_sd([x['level'] for x in v])} | {mean_sd([x['fb'] for x in v])} |")
        pend = [f"{a} s{s}" for a, d in BOOK.items() for s, run in d.items() if (a, s) not in mats]
        L += ["", f"Missing (not generated or not scored): {', '.join(pend) or '—'}", ""]


# --------------------------------------------------------------------------- talk
def speech(L, J):
    J["speech"] = {}
    raw = {(a, s): {b: RR.load(d, b) for b in BINS} for a, dd in SPEECH.items() for s, d in dd.items()}
    core = RR.rv.child_core(BINS)
    for b in BINS:
        L += [f"### Age {b}: talk levels", "", "| arm | run | n | tokens (child) | ≤2 gap | W1 | core ρ |", "|---|---|---|---|---|---|---|"]
        J["speech"].setdefault(b, {})["levels"] = {}
        for (a, s), v in sorted(raw.items(), key=lambda kv: (list(SPEECH).index(kv[0][0]), kv[0][1])):
            if not v[b]:
                continue
            st = RR.stats(RR.Arm(v[b], sorted(v[b]), core[b]))
            J["speech"][b]["levels"][f"{a} s{s}"] = st
            L.append(f"| {a} | {s} | {st['n']} | {st['tok']:.2f} ({st['child_tok']:.2f}) | {fmt(st['le2_gap'], 2)} | {st['w1']:.2f} | "
                     f"{fmt(st['core_rho'], 2)} |")
        L += ["", "| arm | runs | ≤2 gap | W1 | core ρ |", "|---|---|---|---|---|"]
        for a in SPEECH:
            v = [J["speech"][b]["levels"][f"{a} s{s}"] for s in SPEECH[a] if f"{a} s{s}" in J["speech"][b]["levels"]]
            if v:
                L.append(f"| {a} | {len(v)} | {mean_sd([x['le2_gap'] for x in v])} | {mean_sd([x['w1'] for x in v])} | "
                         f"{mean_sd([x['core_rho'] for x in v])} |")
        pend = [f"{a} s{s}" for (a, s), v in raw.items() if not v[b]]
        L += ["", f"Missing: {', '.join(pend) or '—'}", ""]
    L += ["## Talk tests", "",
          f"Opening-paired bootstrap ({B:,} draws) on the openings both arms answered. |≤2 gap|: absolute short-turn gap; W1 in "
          "tokens. Negative difference = trace-only steering closer to the children. Equivalence: 90% interval of the W1 "
          "difference within ±.25 tokens.", "",
          "| comparison | age | run | n | |≤2 gap| diff [95% CI] | W1 diff [95% CI] | W1 diff, 90% CI |", "|---|---|---|---|---|---|---|"]
    for ti, (lab, x, y) in enumerate(TESTS):
        for bi, b in enumerate(BINS):
            for si, s in enumerate(SEEDS):
                X, Y = raw.get((x, s), {}).get(b), raw.get((y, s), {}).get(b)
                if not X or not Y:
                    L.append(f"| {lab} | {b} | {s} | missing | | | |"); continue
                keys = sorted(set(X) & set(Y))
                xl = np.array([len(X[k]["gen"]) for k in keys]); yl = np.array([len(Y[k]["gen"]) for k in keys])
                cl = np.array([len(X[k]["gold"]) for k in keys])

                def d(idx):
                    gx = abs((xl[idx] <= 2).mean() - (cl[idx] <= 2).mean()); gy = abs((yl[idx] <= 2).mean() - (cl[idx] <= 2).mean())
                    return gx - gy, RR.w1(xl[idx], cl[idx]) - RR.w1(yl[idx], cl[idx])
                pt = d(np.arange(len(keys)))
                rng = np.random.default_rng([0, ti, bi, si])         # its own stream per test
                bs = np.array([d(rng.integers(0, len(keys), len(keys))) for _ in range(B)])
                c95g, c95w, c90w = ci(bs[:, 0]), ci(bs[:, 1]), ci(bs[:, 1], .05)
                J["speech"][b][f"{lab} s{s}"] = {"n": len(keys), "le2": pt[0], "le2_ci": c95g, "w1": pt[1], "w1_ci": c95w,
                                                  "w1_ci90": c90w, "le2_p": pboot(bs[:, 0]), "w1_p": pboot(bs[:, 1]),
                                                  "w1_equiv": bool(c90w[0] > -.25 and c90w[1] < .25)}
                L.append(f"| {lab} | {b} | {s} | {len(keys)} | {fci(pt[0], c95g, 2)} | {fci(pt[1], c95w, 2)} | "
                         f"[{fmt(c90w[0], 2)}, {fmt(c90w[1], 2)}] |")
    L.append("")


def verdicts(L, J):
    """Holm over the twelve trace-only - both-phase tests (two measures x two ages x three runs); W1 equivalence to alpha 0."""
    sp = J["speech"]
    lab = TESTS[0][0]
    tests = [(b, m, s) for b in BINS for m in ("le2", "w1") for s in SEEDS if f"{lab} s{s}" in sp[b]]
    adj = holm([sp[b][f"{lab} s{s}"][f"{m}_p"] for b, m, s in tests]) if tests else []
    J["holm"] = {f"{b} {m} s{s}": a for (b, m, s), a in zip(tests, adj)}
    L += [f"## Holm over the {len(tests)} tests of {lab}", "", "| age | measure | run | diff | p | Holm p |", "|---|---|---|---|---|---|"]
    for (b, m, s), a in zip(tests, adj):
        r = sp[b][f"{lab} s{s}"]
        L.append(f"| {b} | {'|≤2 gap|' if m == 'le2' else 'W1'} | {s} | {fmt(r[m], 2)} | {r[f'{m}_p']:.3f} | {a:.3f} |")
    L += ["", "W1 equivalence of trace-only steering to alpha 0 (90% interval within ±.25 tokens):", ""]
    for b in BINS:
        for s in SEEDS:
            r = sp[b].get(f"{TESTS[1][0]} s{s}")
            if r:
                L.append(f"- {b} run {s}: {'yes' if r['w1_equiv'] else 'no'}")
    L.append("")


def main():
    if os.environ.get("REVIEW_FROZEN"):   # read every ToM-test arm from the snapshot saxe/_frozen_1113 (freeze_snapshot.py)
        for d in BOOK.values():
            for s, run in d.items():
                d[s] = f"_frozen_1113/{FROZEN_ALIAS.get(run, run)}"
    for a in sys.argv[1:]:
        k, v = a.split("=", 1); arm, s = k.rsplit(" s", 1); BOOK.setdefault(arm, {})[s] = v
    meta = RB.battery_meta(); kids = RB.load_kids(meta)
    J = {}
    L = ["# ToM test and talk at ages 4 and 5–6 (Tables 1, 14, 15)", "", "## ToM test (T0 item sets)", ""]
    booklet(meta, kids, L, J)
    L += ["## Talk", ""]
    speech(L, J)
    verdicts(L, J)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{STEM}.json").write_text(json.dumps(J, indent=1, default=str))
    (OUT / f"{STEM}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
