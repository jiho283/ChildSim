#!/usr/bin/env python3
"""Calibration tables of Appendix F, read from the calibration and schedule files that run/03_steer.sh writes to data/steer/.

  Table 28  age-4 calibration curves: false-belief accuracy on the calibration stories at each alpha, for every placement,
            run and random direction (parentheses: not a candidate, i.e. control below .45 or non-answers above .35)
  Table 29  strengths used: alpha per run and age, the layer-24 norm of the run's direction, and the accuracy at that alpha
            (* interpolated alpha, accuracy re-measured; † fallback cell, lowest candidate accuracy on the grid;
            ‡ interpolated alpha, not re-measured)
  Table 31  calibration column: false-belief (true-belief) accuracy of the unsteered model, trace-only steering and
            answer-only steering at alpha 8 / 16 / 24 (run 1, age 4)
  Table 32  layer sweep (run 1, age 4): ||r_l|| / ||h_l||, the scale c_l, the three scaled alphas, the accuracies
  Table 34  calibration rows of the text intervention: no steering, sentences L1-L3 (picked one marked), trace-only steering

  python scripts/paper/calib_tables.py          (childsim env: torch reads the direction norms)
  -> data/generated/eng/paper/review_cpu/calib_tables.{json,md}
"""
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/steer"
OUT = ROOT / "data/generated/eng/paper/review_cpu"
RUNS = [1, 2, 3]
NM = {1: "27b_at4own", 2: "27b_at4nokl_s2own", 3: "27b_at4nokl_s3own"}     # steering key of each run (run/common.sh)
A0 = {1: "27b_at4nokl", 2: "27b_at4nokl_s2", 3: "27b_at4nokl_s3"}           # its unsteered calibration key
TAG = {1: "s0", 2: "s2", 3: "s3"}                                           # run tag of the re-measured cells (run/03 step 7)
DRAWS_T = [3010, 3011, 3012, 3013]                                          # further random draws, trace only (run 1, age 4)
DRAWS_B = [3010, 3011, 3012]                                                # further random draws, both phases (run 1)
COLS = [0, 8, 10, 12, 14, 16, 17, 18, 20, 24, 30, 40]


def load(name):
    p = D / name
    return json.loads(p.read_text()) if p.exists() else None


def f2(x):
    s = f"{x:.2f}"
    return s[1:] if s.startswith("0.") else s


def candidate(r):
    return r["control_reality"] >= .45 and r["fb"]["none"] <= .35


def cells(calib, b):
    """{alpha: record} at age b"""
    return {float(k.split("|")[0]): r for k, r in (calib or {}).items() if k.split("|")[1] == b}


def norm24(r):
    v = torch.load(D / f"reality_vectors_{NM[r]}.pt", map_location="cpu", weights_only=False)["v"]
    return float(v[24].float().norm())


# --------------------------------------------------------------------------- Table 28
def curves(J, L):
    base1 = cells(load(f"calib_lc{NM[1]}TP_L24.json"), "4")[0.0]
    groups = [("Trace only (ChildSim)", [(f"Run {r}", f"calib_lc{NM[r]}TP_L24.json") for r in RUNS]),
              ("Both phases", [(f"Run {r}", f"calib_lc{NM[r]}P_L24.json") for r in RUNS]),
              ("Answer only", [("Run 1", f"calib_lc{NM[1]}AP_L24.json")]),
              ("Random direction, trace only", [(f"Run {r}", f"calib_lc{NM[r]}RTP_L24.json") for r in RUNS]
               + [(f"Run 1, further draw {i + 1}", f"calib_lc{NM[1]}R{d}T-L24.json") for i, d in enumerate(DRAWS_T)]),
              ("Random direction, both phases", [(f"Run {r}", f"calib_lc{NM[r]}RP_L24.json") for r in RUNS]
               + [(f"Run 1, further draw {i + 1}", f"calib_lc{NM[1]}R{d}P_L24.json") for i, d in enumerate(DRAWS_B)])]
    L += ["## Table 28. Age-4 calibration curves (false-belief accuracy; parentheses: not a candidate)", "",
          "| | " + " | ".join(str(c) for c in COLS) + " | other α |", "|---" * (len(COLS) + 2) + "|"]
    J["curves"] = {}
    for g, rows in groups:
        L.append(f"| *{g}* |" + " |" * (len(COLS) + 1))
        for lab, fn in rows:
            c = cells(load(fn), "4")
            if not c:
                L.append(f"| {lab} | missing {fn} |"); continue
            c.setdefault(0.0, base1)                  # further draws on run 1 share run 1's unsteered point
            fmt = {a: (f2(r["fb"]["belief"]) if candidate(r) else f"({f2(r['fb']['belief'])})") for a, r in c.items()}
            J["curves"][f"{g} | {lab}"] = {str(a): {"fb": r["fb"]["belief"], "tb": r["tb"]["belief"], "none": r["fb"]["none"],
                                                    "control": r["control_reality"], "candidate": candidate(r)} for a, r in c.items()}
            other = [f"{a:g}: {v}" for a, v in sorted(fmt.items()) if a not in COLS]
            L.append(f"| {lab} | " + " | ".join(fmt.get(float(a), "") for a in COLS) + f" | {', '.join(other)} |")
    L.append("")


# --------------------------------------------------------------------------- Table 29
def strengths(J, L):
    nr = {r: norm24(r) for r in RUNS}
    J["norm_r_L24"] = {str(r): nr[r] for r in RUNS}

    def cell(sched_name, b, meas_tag=None, goal=False):
        s = (load(sched_name) or {}).get("schedule", {}).get(b)
        if s is None:
            return None, "---"
        a = s["alpha"]
        if a == 0:
            return a, "α 0"
        meas = load(f"calib_lcmeas_{meas_tag}_{b}-L24.json") if meas_tag else None
        if meas:
            acc = f2(meas[f"{a:g}|{b}"]["fb"]["belief"]) + "*"
        elif "interpolated" in s:
            acc = "‡"
        else:
            acc = f2(s["fb_pass"] if s.get("fb_pass") is not None else s["fb_min"]) + "†"
        if goal:
            acc += f" ({f2(s['fb_pass'])})"
        return a, acc

    rows = [("Trace only (ChildSim)", [(str(r), f"schedule_lc{NM[r]}TP_wl78.json", f"T{TAG[r]}", False) for r in RUNS]),
            ("Both phases", [(str(r), f"schedule_lc{NM[r]}P_wl78.json", f"B{TAG[r]}", False) for r in RUNS]),
            ("Both phases, matched (goal in parentheses)", [(str(r), f"schedule_lc{NM[r]}MP_wl78.json", f"M{TAG[r]}", True)
                                                            for r in (2, 3)]),
            ("Answer only", [("1", f"schedule_lc{NM[1]}AP_wl78.json", None, False)]),
            ("Random direction, trace only", [(str(r), f"schedule_lc{NM[r]}RTP_wl78.json", None, False) for r in RUNS]
             + [(f"1, further draw {i + 1}", f"schedule_lc{NM[1]}R{d}TP_wl78.json", None, False) for i, d in enumerate(DRAWS_T)]),
            ("Random direction, both phases", [(str(r), f"schedule_lc{NM[r]}RP_wl78.json", None, False) for r in RUNS]
             + [(f"1, further draw {i + 1}", f"schedule_lc{NM[1]}R{d}P_wl78.json", None, False) for i, d in enumerate(DRAWS_B)])]
    L += ["## Table 29. Strengths used (* re-measured at the interpolated α; † fallback cell; ‡ interpolated, not re-measured)", "",
          "| system | run | ‖r‖ at layer 24 | α at 4 | accuracy at 4 | α at 5–6 | accuracy at 5–6 |", "|---|---|---|---|---|---|---|"]
    J["strengths"] = {}
    for g, rr in rows:
        for run, fn, tag, goal in rr:
            r = int(run[0])
            a4, c4 = cell(fn, "4", tag, goal)
            a5, c5 = cell(fn, "5-6", tag, goal)
            J["strengths"][f"{g} | {run}"] = {"alpha_4": a4, "acc_4": c4, "alpha_5-6": a5, "acc_5-6": c5}
            L.append(f"| {g} | {run} | {nr[r]:.2f} | {'---' if a4 is None else f'{a4:g}'} | {c4} | "
                     f"{'---' if a5 is None else f'{a5:g}'} | {c5} |")
    old = {}
    for r in RUNS:
        s = load(f"schedule_lc{NM[r]}TP_wl78.json")["schedule"]
        old[str(r)] = {b: s[b]["fb_pass"] for b in ("7-8", "9-10")}
    J["unsteered_7-8_9-10"] = old
    L += ["", "Unsteered accuracy at 7–8 / 9–10 (alpha 0 there for every system): "
          + "; ".join(f"run {r} {f2(v['7-8'])} / {f2(v['9-10'])}" for r, v in old.items()), ""]


# --------------------------------------------------------------------------- Table 31
def answer_only(J, L):
    tp, ap = cells(load(f"calib_lc{NM[1]}TP_L24.json"), "4"), cells(load(f"calib_lc{NM[1]}AP_L24.json"), "4")
    s = load(f"schedule_lc{NM[1]}TP_wl78.json")["schedule"]["4"]
    meas = load(f"calib_lcmeas_T{TAG[1]}_4-L24.json")[f"{s['alpha']:g}|4"]
    rows = [("No steering", tp[0.0]), (f"Trace only, α {s['alpha']:g}", meas)] + [(f"Answer only, α {a}", ap[float(a)]) for a in (8, 16, 24)]
    J["answer_only_calib"] = {lab: {"fb": r["fb"]["belief"], "tb": r["tb"]["belief"]} for lab, r in rows}
    L += ["## Table 31. Calibration column: false-belief accuracy (true-belief accuracy), run 1, age 4", "",
          "| system | calibration |", "|---|---|"]
    L += [f"| {lab} | {f2(r['fb']['belief'])} ({f2(r['tb']['belief'])}) |" for lab, r in rows]
    L.append("")


# --------------------------------------------------------------------------- Table 32
def layers(J, L):
    ln = load("layer_norms_rev27b_at4own.json")
    L += ["## Table 32. Layer sweep, run 1, age 4 (brackets: not a candidate)", "",
          "| layer | ‖r_l‖ / ‖h_l‖ | c_l | α | trace only | answer only |", "|---|---|---|---|---|---|"]
    J["layers"] = {}
    for lay in (12, 16, 24, 32, 40):
        c = ln[str(lay)]["c"]
        alphas = [12, 16, 24] if lay == 24 else [round(c * x, 2) for x in (12, 16, 24)]
        if lay == 24:
            src = {"trace": cells(load(f"calib_lc{NM[1]}TP_L24.json"), "4"), "answer": cells(load(f"calib_lc{NM[1]}AP_L24.json"), "4")}
        else:
            src = {ph: cells(load(f"calib_rev_lsw_L{lay}_{ph}_L{lay}.json"), "4") for ph in ("trace", "answer")}
        out = {}
        for ph, cc in src.items():
            v = []
            for a in alphas:
                r = cc[float(a)]
                t = f"{f2(r['fb']['belief'])} ({f2(r['tb']['belief'])})"
                v.append(t if candidate(r) else f"[{t}]")
            out[ph] = v
        J["layers"][str(lay)] = {"r": ln[str(lay)]["v"], "h": ln[str(lay)]["h"], "c": c, "alphas": alphas, **out}
        L.append(f"| {lay} | {ln[str(lay)]['v']:.2f} / {ln[str(lay)]['h']:.1f} | {'1' if lay == 24 else f2(c)} | "
                 + " / ".join(f"{a:g}" if lay == 24 else f"{a:.2f}" for a in alphas)
                 + f" | {' / '.join(out['trace'])} | {' / '.join(out['answer'])} |")
    L.append("")


# --------------------------------------------------------------------------- Table 34
def text(J, L):
    J["text"] = {}
    L += ["## Table 34. Text intervention, calibration rows (picked sentence in bold)", ""]
    for b, tgt in (("4", .43), ("5-6", .69)):
        L += [f"**Age {b}** (target {tgt:.2f})", "", "| | run 1 | run 2 | run 3 |", "|---|---|---|---|"]
        rows = {"no steering": {}, "L1": {}, "L2": {}, "L3": {}, "trace only": {}}
        for r in RUNS:
            pick = load(f"trace_text_pick_{NM[r]}.json")[b]
            rows["no steering"][r] = f2(load(f"calib_lc{A0[r]}a0-L24.json")[f"0.0|{b}"]["fb"]["belief"])
            for lv in ("L1", "L2", "L3"):
                c = load(f"calib_lctx{lv}_{NM[r]}-L24.json")[f"0.0|{b}"]
                rows[lv][r] = (f"**{f2(c['fb']['belief'])}**" if lv == pick else f2(c["fb"]["belief"]))
                if lv == pick:
                    J["text"][f"{b} run {r} picked"] = {"level": lv, "fb": c["fb"]["belief"], "reality": c["fb"]["reality"],
                                                       "tb": c["tb"]["belief"], "control": c["control_reality"]}
            s = load(f"schedule_lc{NM[r]}TP_wl78.json")["schedule"][b]
            meas = load(f"calib_lcmeas_T{TAG[r]}_{b}-L24.json")
            rows["trace only"][r] = f2(meas[f"{s['alpha']:g}|{b}"]["fb"]["belief"] if meas else s["fb_pass"])
        ab = load(f"calib_lctxability_{NM[1]}-L24.json")
        for lab, v in rows.items():
            L.append(f"| calibration, {lab} | " + " | ".join(v[r] for r in RUNS) + " |")
            J["text"][f"{b} {lab}"] = v
        if ab:
            L.append(f"| calibration, ability lines (run 1) | {f2(ab[f'0.0|{b}']['fb']['belief'])} | | |")
        L.append("")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    J, L = {}, ["# Calibration tables (Appendix F), from data/steer/", ""]
    curves(J, L); strengths(J, L); answer_only(J, L); layers(J, L); text(J, L)
    (OUT / "calib_tables.json").write_text(json.dumps(J, indent=1, ensure_ascii=False))
    (OUT / "calib_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
