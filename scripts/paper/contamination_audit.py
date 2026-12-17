#!/usr/bin/env python3
"""Table 6: does any generated training or calibration text copy or paraphrase the ToM test (the Saxe booklet)?

Every synthetic set used to train or calibrate (Gemini/GPT-written) is compared, unit by unit (a narration or a question),
with every Saxe T0 text unit: longest shared word n-gram, word 5-gram containment, and TF-IDF cosine (word 1-2 grams).
Reported: per set, the distribution of each unit's nearest Saxe unit, plus the top pairs for inspection. A reference row
compares Saxe booklet 1 with booklet 2 (same authors, same style, different stories) = what 'same genre, not a copy'
looks like on these scales.

  ~/anaconda3/bin/python scripts/paper/contamination_audit.py  -> data/generated/eng/paper/contamination_audit.md
"""
import json, re, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
W = re.compile(r"[a-z]+(?:'[a-z]+)?")


def units_saxe():
    d = json.loads((ROOT / "data/probes/saxe_booklet.json").read_text())
    out = {"B1": [], "B2": []}
    for bk in d["booklets"]:
        for st in bk["stories"]:
            for s in st["steps"]:
                t = s.get("text") or s.get("question") or ""
                if len(W.findall(t.lower())) >= 4:
                    out[bk["id"]].append(t)
    return out


def units_steps(f, keys=("narrate", "ask")):
    out = []
    for e in json.loads(Path(f).read_text()):
        for s in e.get("steps", []):
            for k in keys:
                if s.get(k) and len(W.findall(s[k].lower())) >= 4:
                    out.append(s[k])
    return out


def units_stories(f):
    out = []
    for s in json.loads(Path(f).read_text()):
        for k in ("story", "question"):
            if s.get(k):
                out.append(s[k])
    return out


def units_fb(f):
    d = json.loads(Path(f).read_text()); out = []
    for part in ("vector", "calib"):
        for p in d[part]:
            for side in ("fb", "tb"):
                s = p.get(side) or {}
                for k in ("story", "question", "control"):
                    if s.get(k):
                        out.append(s[k])
    return out


def ngr(t, n):
    w = W.findall(t.lower()); return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def longest_shared(a, b):
    wa, wb = W.findall(a.lower()), W.findall(b.lower())
    best = 0
    for n in range(min(len(wa), len(wb)), 0, -1):
        if ngr(a, n) & ngr(b, n):
            return n
    return best


def main():
    sx = units_saxe(); saxe = sx["B1"] + sx["B2"]
    K = ROOT / "data/steer/kl"
    sets = {"long_calib (GPT, calibration)": units_steps(ROOT / "data/steer/long_calib.json"),
            "episodes (Gemini, train + calib)": units_steps(K / "episodes.json"),
            "episodes_cov (Gemini, A4/AT4 train)": units_steps(K / "episodes_cov.json"),
            "two-option stories (Gemini, story rows)": units_stories(K / "stories.json"),
            "fb_stories (vector + short calibration)": units_fb(ROOT / "data/steer/fb_stories.json"),
            "REFERENCE: Saxe B2 vs B1": sx["B2"]}
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(saxe + [u for v in sets.values() for u in v])
    L = ["# Contamination audit: synthetic training / calibration text vs held-out Saxe", "",
         "Per unit (narration or question), its NEAREST Saxe unit. Saxe units: %d." % len(saxe), "",
         "| set | units | TF-IDF cos to nearest Saxe: median / p99 / max | share >= .5 | same, units >= 8 words: p99 / max / share >= .5 | longest shared word n-gram: median / max | units sharing a word 8-gram |",
         "|---|---|---|---|---|---|---|"]
    eights = []
    tops = []
    for name, U in sets.items():
        ref = sx["B1"] if name.startswith("REFERENCE") else saxe
        A, Bm = vec.transform(U), vec.transform(ref)
        C = (A @ Bm.T).toarray(); nn = C.max(1); arg = C.argmax(1)
        ls = [longest_shared(u, ref[j]) for u, j in zip(U, arg)]
        lg = np.array([len(W.findall(u.lower())) >= 8 for u in U]); nl = nn[lg]
        eights += [(name, u, ref[j]) for u, j, x in zip(U, arg, ls) if x >= 8]
        L.append(f"| {name} | {len(U)} | {np.median(nn):.2f} / {np.percentile(nn, 99):.2f} / {nn.max():.2f} | {np.mean(nn >= .5):.3f} | "
                 f"{np.percentile(nl, 99):.2f} / {nl.max():.2f} / {np.mean(nl >= .5):.3f} | "
                 f"{int(np.median(ls))} / {max(ls)} | {sum(x >= 8 for x in ls)} |")
        for i in np.argsort(-nn)[:3]:
            tops.append((name, nn[i], U[i], ref[arg[i]]))
    L += ["", "## Units sharing a word 8-gram with Saxe", ""] + [f"- **{n}**: “{u[:200]}” ↔ “{r[:200]}”" for n, u, r in eights]
    L += ["", "## Closest pairs (top 3 per set)", ""]
    for name, c, u, r in tops:
        L.append(f"- **{name}** cos {c:.2f}: “{u[:160]}” ↔ Saxe “{r[:160]}”")
    out = ROOT / "data/generated/eng/paper/contamination_audit.md"
    out.write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
