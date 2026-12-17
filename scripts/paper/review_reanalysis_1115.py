#!/usr/bin/env python3
"""Talk differences with a child-clustered bootstrap next to the opening bootstrap (Table 15: W1 and |<=2 gap|,
trace-only minus both phases and minus no steering, per run, ages 4 and 5-6), and the age-4 norm group from stats.json
(review_booklet_stats.py).

  ~/anaconda3/bin/python scripts/paper/review_reanalysis_1115.py [--B 2000]
  -> data/generated/eng/paper/review_cpu/reanalysis_1115.{md,json}
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_booklet_stats as RB  # noqa: E402
import review_replay_stats as RR  # noqa: E402
import review_short_cpu as RS  # noqa: E402

OUT = RB.OUT
BINS = ["4", "5-6"]
RUNS = ["0", "2", "3"]
G = ROOT / "data/generated/eng"


def f3(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else RB.f(x)


def ci(v, lo=.025):
    v = np.sort(np.asarray(v)); v = v[~np.isnan(v)]
    return [float(v[int(lo * len(v))]), float(v[int((1 - lo) * len(v)) - 1])]


def load_slots(d, b):
    f = G / d / f"replay_{b}.jsonl"
    if not f.exists():
        return None
    by = {}
    for line in f.open():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("slot_id"):
            continue
        t = r["tokens"] if not isinstance(r["tokens"], str) else eval(r["tokens"])  # noqa: S307 (own files)
        e = by.setdefault(RR.slot_key(r), {"gen": [], "gold": r["gold"].split(), "child": r.get("child_id") or r.get("source_file"),
                                          "trace": r.get("think_trace") or "", "utt": ""})
        e["gen"] += t; e["utt"] += " " + (r.get("utterance") or " ".join(t))
    return by


def talk_cluster(B, rng, L, J):
    J["talk_cluster"] = {}
    L += ["## Talk differences: opening bootstrap vs child-clustered bootstrap (95% CI)", "",
          "Negative = first arm closer to the children. Clusters = children (all of a child's slots resampled together).", "",
          "| comparison | age | run | slots | children | W1 diff | slot CI | child CI | |≤2| diff | slot CI | child CI |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab, (x, y) in (("trace-only − both phases", ("trace-only", "both-phase")), ("trace-only − no steering", ("trace-only", "alpha 0"))):
        for b in BINS:
            for s in RUNS:
                X, Y = load_slots(RS.SPEECH[x][s], b), load_slots(RS.SPEECH[y][s], b)
                keys = sorted(set(X) & set(Y))
                xl = np.array([len(X[k]["gen"]) for k in keys]); yl = np.array([len(Y[k]["gen"]) for k in keys])
                cl = np.array([len(X[k]["gold"]) for k in keys]); ch = np.array([X[k]["child"] for k in keys])

                def d(idx):
                    gx = abs((xl[idx] <= 2).mean() - (cl[idx] <= 2).mean()); gy = abs((yl[idx] <= 2).mean() - (cl[idx] <= 2).mean())
                    return RR.w1(xl[idx], cl[idx]) - RR.w1(yl[idx], cl[idx]), gx - gy
                pt = d(np.arange(len(keys)))
                bs_s = np.array([d(rng.integers(0, len(keys), len(keys))) for _ in range(B)])
                kids = np.unique(ch); members = {c: np.flatnonzero(ch == c) for c in kids}
                bs_c = np.array([d(np.concatenate([members[c] for c in rng.choice(kids, len(kids))])) for _ in range(B)])
                row = {"n": len(keys), "children": int(len(kids)), "w1": pt[0], "w1_slot": ci(bs_s[:, 0]), "w1_child": ci(bs_c[:, 0]),
                       "le2": pt[1], "le2_slot": ci(bs_s[:, 1]), "le2_child": ci(bs_c[:, 1])}
                J["talk_cluster"][f"{lab} {b} {s}"] = row
                c = lambda v: f"[{RB.sg(v[0], 2)}, {RB.sg(v[1], 2)}]"  # noqa: E731
                L.append(f"| {lab} | {b} | {s} | {row['n']} | {row['children']} | {RB.sg(pt[0], 2)} | {c(row['w1_slot'])} | {c(row['w1_child'])} | "
                         f"{RB.sg(pt[1], 2)} | {c(row['le2_slot'])} | {c(row['le2_child'])} |")
    L.append("")


# --------------------------------------------------------------------------- age-4 norm group
def age4(L, J):
    S = json.loads((OUT / "stats.json").read_text())["age4_only"]
    J["age4_only"] = {"children_all": S["child_mean_all"], "children_3y6_3y11": S["child_mean_3"], "children_4y0_4y11": S["child_mean_4"],
                      "n_3": S["n_children_3"], "n_4": S["n_children_4"], "fb_other_4y": S["child_fb_other"]}
    L += ["## Age-4 norm group", "",
          f"- all (Table 1): {f3(S['child_mean_all'])}; 3;6–3;11 ({S['n_children_3']} children): {f3(S['child_mean_3'])}; "
          f"4;0–4;11 ({S['n_children_4']} children): {f3(S['child_mean_4'])}, false belief {f3(S['child_fb_other'][0])}, other items {f3(S['child_fb_other'][1])}", ""]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000); a = ap.parse_args()
    rng = np.random.default_rng(0); J = {}
    L = ["# Child-clustered talk bootstrap and the age-4 norm group", ""]
    talk_cluster(a.B, rng, L, J); age4(L, J)
    (OUT / "reanalysis_1115.json").write_text(json.dumps(J, indent=1, default=str))
    (OUT / "reanalysis_1115.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
