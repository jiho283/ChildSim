#!/usr/bin/env python3
"""Paired-replay (speech) statistics for the ARR reviewer requests, CPU only, from existing generations.
Its helpers (load, Arm, stats, w1, rho) are shared by the other talk tables.

Per system and age, on the same TEST replay slots as Table 1:
  tokens, |Δ| (per-slot length difference), ≤2tok gap (model − child), W1 = Wasserstein distance between the model's and
  the children's turn-length distributions (not rewarded by shortening every turn, unlike |Δ|), core ρ (Table 1's core
  vocabulary rank correlation).
References that a perfect simulator would score:
  shuffled child  = the real child's turn from another slot of the same age (matches the distribution, ignores context):
                    its |Δ| is the context-free reference; a system below it uses the context.
  core ρ, half-matched = ρ(model on half A, child on half B) next to ρ(child half A, child half B), 200 random halves;
                    a perfect simulator would equal the child-child value (Table 1's ".72–.83 ceiling" compared a full
                    model sample with half child samples, which is why models exceeded it).
Paired slot bootstrap (1,000) of r − X on |Δ|, |≤2tok gap|, W1 and core ρ, per age and averaged over ages 4–8.

  python scripts/paper/review_replay_stats.py  -> data/generated/eng/paper/review_cpu/{replay.json,replay.md}
"""
import ast, json, sys
from collections import Counter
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
ARMS = {
    "Gemini age": "exp7/gemini-3.8-flash/baseline_scene", "GPT age": "exp7/gpt-5.6-luna/baseline_scene",
    "Gemini ability": "exp7/gemini-3.8-flash/teacher", "GPT ability": "exp7/gpt-5.6-luna/teacher",
    "unsteered s0": "steer/q27_27b_at4nokl_hf", "unsteered s2": "steer/hf_27b_at4nokl_s2", "unsteered s3": "steer/hf_27b_at4nokl_s3",
    "r s0": "steer/q27_27b_at4own_steered", "r s2": "steer/q27_27b_at4nokl_s2own_steered",
    "r s3": "steer/q27_27b_at4nokl_s3own_steered",
    "trace-only s0": "steer/q27_27b_at4ownT_steered", "trace-only s2": "steer/q27_27b_at4nokl_s2ownT_steered",
    "trace-only s3": "steer/hfT_27b_at4nokl_s3ownT",
}
PAIRS = ([(f"r {s}", f"unsteered {s}") for s in ("s0", "s2", "s3")] + [(f"trace-only {s}", f"r {s}") for s in ("s0", "s2", "s3")]
         + [(f"trace-only {s}", f"unsteered {s}") for s in ("s0", "s2", "s3")]
         + [(f"r {s}", x) for s in ("s0", "s2", "s3") for x in ("Gemini ability", "GPT ability")])
B = 1000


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


def ci(v):
    v = np.sort(np.asarray(v)); return [float(v[int(.025 * len(v))]), float(v[int(.975 * len(v)) - 1])]


def main():
    global B
    B = int(sys.argv[1]) if len(sys.argv) > 1 else B
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    core = rv.child_core(BINS)
    raw = {lab: {b: load(d, b) for b in BINS} for lab, d in ARMS.items()}
    J, L = {"levels": {}, "refs": {}, "boot": {}}, [
        "# Paired replay (speech) for the reviewer requests (CPU, existing generations)", "",
        "Same TEST slots as Table 1. W1 = distance between the model's and the children's turn-length distributions "
        "(tokens). ≤2 gap = model − child share of turns of at most two tokens.", ""]
    arms = {b: {} for b in BINS}
    for b in BINS:
        for lab in ARMS:
            s = raw[lab][b]
            if s:
                arms[b][lab] = Arm(s, sorted(s), core[b])

    # ---------------- 1. levels + references
    L += ["## 1. Levels by age, with what a perfect simulator would score", ""]
    for b in BINS:
        ref = arms[b]["r s0"] if "r s0" in arms[b] else next(iter(arms[b].values()))
        cl = ref.cl
        sh = [float(np.abs(cl - rng.permutation(cl)).mean()) for _ in range(50)]
        half = {"child": []}
        n = len(ref.keys)
        for _ in range(200):
            p = rng.permutation(n); A, Bh = p[: n // 2], p[n // 2:]
            half["child"].append(rho(ref.cc, ref.ct, A, ref.cc, ref.ct, Bh))
        J["refs"][b] = {"shuffled_child_absd": float(np.mean(sh)), "child_tok": float(cl.mean()),
                        "child_le2": float((cl <= 2).mean()), "child_half_rho": float(np.mean(half["child"]))}
        L += [f"**Age {b}** — real child: {f(cl.mean())} tokens, ≤2tok {f((cl <= 2).mean())}; shuffled-child |Δ| "
              f"{f(np.mean(sh))}; child-half vs child-half core ρ {f(np.mean(half['child']))}", "",
              "| system | slots | tokens | |Δ| | ≤2tok | ≤2 gap | W1 | core ρ | core ρ, half vs child half |",
              "|---|---|---|---|---|---|---|---|---|"]
        J["levels"][b] = {}
        for lab, a in arms[b].items():
            st = stats(a)
            n = len(a.keys); hv = []
            for _ in range(200):
                p = rng.permutation(n); A, Bh = p[: n // 2], p[n // 2:]
                hv.append(rho(a.mc, a.mt, A, a.cc, a.ct, Bh))
            st["half_rho"] = float(np.mean(hv))
            J["levels"][b][lab] = st
            L.append(f"| {lab} | {st['n']} | {f(st['tok'])} | {f(st['absd'])} | {f(st['le2'])} | {sg(st['le2_gap'])} | "
                     f"{f(st['w1'])} | {f(st['core_rho'])} | {f(st['half_rho'])} |")
        L.append("")

    # ---------------- 2. age gradient
    L += ["## 2. Age gradient in speech (same slots per age; children's change from 4 to 9–10)", "",
          "| system | tokens 4 → 9–10 | change | ≤2tok 4 → 9–10 | change |", "|---|---|---|---|---|"]
    c4, c9 = J["refs"]["4"], J["refs"]["9-10"]
    L.append(f"| real child | {f(c4['child_tok'])} → {f(c9['child_tok'])} | {sg(c9['child_tok'] - c4['child_tok'])} | "
             f"{f(c4['child_le2'])} → {f(c9['child_le2'])} | {sg(c9['child_le2'] - c4['child_le2'])} |")
    for lab in ARMS:
        if lab in J["levels"]["4"] and lab in J["levels"]["9-10"]:
            a4, a9 = J["levels"]["4"][lab], J["levels"]["9-10"][lab]
            L.append(f"| {lab} | {f(a4['tok'])} → {f(a9['tok'])} | {sg(a9['tok'] - a4['tok'])} | "
                     f"{f(a4['le2'])} → {f(a9['le2'])} | {sg(a9['le2'] - a4['le2'])} |")
    L.append("")

    # ---------------- 3. paired bootstrap
    L += ["## 3. Paired slot bootstrap, r − X (1,000 resamples, slots both systems answered)", "",
          "|Δ|, |≤2 gap| and W1: negative = r closer to the child. core ρ: positive = r closer. ✱ = 95% CI excludes 0. "
          "4–8 = mean of the three per-age differences.", ""]
    keys = ("absd", "le2abs", "w1", "core_rho")
    draws = {}
    for p in PAIRS:
        for b in BINS:
            if p[0] not in arms[b] or p[1] not in arms[b]:
                continue
            A, X = arms[b][p[0]], arms[b][p[1]]
            pa, px = {k: i for i, k in enumerate(A.keys)}, {k: i for i, k in enumerate(X.keys)}
            common = sorted(set(pa) & set(px))
            ia, ix = np.array([pa[k] for k in common]), np.array([px[k] for k in common])
            v = {k: [] for k in keys}
            for _ in range(B):
                sm = rng.integers(0, len(common), len(common))
                sa, sx = stats(A, ia[sm]), stats(X, ix[sm])
                v["absd"].append(sa["absd"] - sx["absd"]); v["w1"].append(sa["w1"] - sx["w1"])
                v["le2abs"].append(abs(sa["le2_gap"]) - abs(sx["le2_gap"])); v["core_rho"].append(sa["core_rho"] - sx["core_rho"])
            draws[(p, b)] = {k: np.array(x) for k, x in v.items()}
    for key, title in zip(keys, ("|Δ|", "|≤2 gap|", "W1", "core ρ")):
        d = 3 if key in ("core_rho", "le2abs") else 2
        L += [f"**{title}**", "", "| r − X | 4 | 5–6 | 7–8 | 9–10 | 4–8 |", "|---|---|---|---|---|---|"]
        for p in PAIRS:
            cells, vals = [], {}
            for b in BINS:
                if (p, b) not in draws:
                    cells.append("—"); continue
                v = draws[(p, b)][key]; vals[b] = v; c = ci(v)
                cells.append(f"{sg(float(v.mean()), d)} [{sg(c[0], d)}, {sg(c[1], d)}]" + (" ✱" if c[0] > 0 or c[1] < 0 else ""))
                J["boot"].setdefault(key, {}).setdefault(f"{p[0]} − {p[1]}", {})[b] = {"mean": float(v.mean()), "ci": c}
            if all(b in vals for b in ("4", "5-6", "7-8")):
                avg = np.mean([vals[b] for b in ("4", "5-6", "7-8")], axis=0); c = ci(avg)
                cells.append(f"{sg(float(avg.mean()), d)} [{sg(c[0], d)}, {sg(c[1], d)}]" + (" ✱" if c[0] > 0 or c[1] < 0 else ""))
                J["boot"][key][f"{p[0]} − {p[1]}"]["4-8"] = {"mean": float(avg.mean()), "ci": c}
            else:
                cells.append("—")
            L.append(f"| {p[0]} − {p[1]} | " + " | ".join(cells) + " |")
        L.append("")

    (OUT / "replay.json").write_text(json.dumps(J, indent=1))
    (OUT / "replay.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
