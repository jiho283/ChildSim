#!/usr/bin/env python3
"""Talk on the conversation openings: the shared helpers of the talk tables (load, Arm, stats, w1, rho) and, run as a
script, per-run levels at every age for the systems of Appendix C.2 and Table 13 (older ages): tokens per turn, |delta|
(mean per-opening length difference to the real child), share of turns of <= 2 tokens and its gap to the children, W1
between the turn-length distributions and core-vocabulary rho; mean +- SD over training runs.

  python scripts/paper/review_replay_stats.py  -> data/generated/eng/paper/review_cpu/{replay.json,replay.md}
"""
import ast, json, sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from replay_score import slot_key  # noqa: E402
import replay_vocab as rv  # noqa: E402

G = ROOT / "data/generated/eng"
OUT = ROOT / "data/generated/eng/paper/review_cpu"
BINS = ["4", "5-6", "7-8", "9-10"]
# system -> run label -> talk folder under data/generated/eng
ARMS = {"Gemini ability": {"-": "exp7/gemini-3.8-flash/teacher"},
        "unsteered": {"s0": "steer/q27_27b_at4nokl_hf", "s2": "steer/hf_27b_at4nokl_s2", "s3": "steer/hf_27b_at4nokl_s3"},
        "both-phase": {"s0": "steer/q27_27b_at4own_steered"},
        "training to fail": {f"s{s}": f"steer/hf_27b_at4g78_s{s}" for s in "023"}}


def load(d, b):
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
        t = r["tokens"] if not isinstance(r["tokens"], str) else ast.literal_eval(r["tokens"])
        e = by.setdefault(slot_key(r), {"gen": [], "gold": r["gold"].split()})
        e["gen"] += t
    return by


class Arm:
    """per slot: model length, child length, core-word counts and normalised token totals (both sides)"""

    def __init__(self, slots, keys, core):
        idx = {w: i for i, w in enumerate(core)}
        self.keys = keys
        n = len(keys)
        self.ml, self.cl = np.zeros(n), np.zeros(n)
        self.mc, self.cc = np.zeros((n, len(core))), np.zeros((n, len(core)))
        self.mt, self.ct = np.zeros(n), np.zeros(n)
        for i, k in enumerate(keys):
            s = slots[k]
            self.ml[i], self.cl[i] = len(s["gen"]), len(s["gold"])
            for side, C, T in (("gen", self.mc, self.mt), ("gold", self.cc, self.ct)):
                ws = [w for w in map(rv.norm_tok, s[side]) if w]
                T[i] = len(ws)
                for w in ws:
                    if w in idx:
                        C[i, idx[w]] += 1


def rho(C, T, rows, C2, T2, rows2):
    a = C[rows].sum(0) / max(T[rows].sum(), 1)
    b = C2[rows2].sum(0) / max(T2[rows2].sum(), 1)
    return float(spearmanr(a, b)[0])


def w1(x, y):
    q = np.linspace(0, 1, 201)[1:-1]
    return float(np.mean(np.abs(np.quantile(x, q) - np.quantile(y, q))))


def stats(a, rows=None):
    r = np.arange(len(a.keys)) if rows is None else rows
    ml, cl = a.ml[r], a.cl[r]
    return {"n": int(len(r)), "tok": float(ml.mean()), "child_tok": float(cl.mean()), "absd": float(np.abs(ml - cl).mean()),
            "le2": float((ml <= 2).mean()), "child_le2": float((cl <= 2).mean()),
            "le2_gap": float((ml <= 2).mean() - (cl <= 2).mean()), "w1": w1(ml, cl),
            "core_rho": rho(a.mc, a.mt, r, a.cc, a.ct, r)}


def f(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{abs(x):.{d}f}"
    s = s[1:] if s.startswith("0.") else s
    return ("−" if x < 0 else "") + s


def sg(x, d=2):
    s = f"{abs(x):.{d}f}"
    return ("+" if x >= 0 else "−") + (s[1:] if s.startswith("0.") else s)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    core = rv.child_core(BINS)
    J, L = {}, ["# Talk levels per system and run", "",
                "W1 = distance between the model's and the children's turn-length distributions (tokens). |Δ| = mean per-opening "
                "length difference to the real child. ≤2 gap = model − child share of turns of at most two tokens.", ""]
    for b in BINS:
        L += [f"## Age {b}", "", "| system | run | openings | tokens (child) | |Δ| | ≤2 gap | W1 | core ρ |", "|---|---|---|---|---|---|---|---|"]
        J[b] = {}
        for lab, runs in ARMS.items():
            for run, d in runs.items():
                s = load(d, b)
                if not s:
                    continue
                st = stats(Arm(s, sorted(s), core[b]))
                J[b][f"{lab} {run}"] = st
                L.append(f"| {lab} | {run} | {st['n']} | {f(st['tok'])} ({f(st['child_tok'])}) | {f(st['absd'])} | {sg(st['le2_gap'])} | "
                         f"{f(st['w1'])} | {f(st['core_rho'])} |")
        L += ["", "| system | runs | ≤2 gap | W1 | core ρ |", "|---|---|---|---|---|"]
        for lab, runs in ARMS.items():
            v = [J[b][f"{lab} {run}"] for run in runs if f"{lab} {run}" in J[b]]
            if len(v) > 1:
                ms = {k: (float(np.mean([x[k] for x in v])), float(np.std([x[k] for x in v], ddof=1))) for k in ("le2_gap", "w1", "core_rho")}
                L.append(f"| {lab} | {len(v)} | {sg(ms['le2_gap'][0])} ± {f(ms['le2_gap'][1])} | {f(ms['w1'][0])} ± {f(ms['w1'][1])} | "
                         f"{f(ms['core_rho'][0])} ± {f(ms['core_rho'][1])} |")
        L.append("")
    (OUT / "replay.json").write_text(json.dumps(J, indent=1))
    (OUT / "replay.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
