#!/usr/bin/env python3
"""Table 6: does any generated ToM training text copy the ToM test (the Saxe booklet)?

Every generated episode set is compared, unit by unit (a narration or a question), with the ToM test's T0 text units:
each unit is paired with its nearest test unit by TF-IDF cosine (word 1-2 grams), and the longest word n-gram the two
share is counted. Reported per set: units, median / max of that longest shared n-gram, the units that share a word
8-gram (listed). A reference row compares booklet 2 of the test with booklet 1 (same authors, same style, different
stories) = what 'same genre, not a copy' looks like on this scale.

  python scripts/paper/contamination_audit.py  -> data/generated/eng/paper/contamination_audit.md
"""
import json, re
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
    sets = {"episodes, set 1 (episodes.json)": units_steps(K / "episodes.json"),
            "episodes, set 2 (episodes_cov.json)": units_steps(K / "episodes_cov.json"),
            "two-option stories (stories.json)": units_stories(K / "stories.json"),
            "REFERENCE: Saxe B2 vs B1": sx["B2"]}
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(saxe + [u for v in sets.values() for u in v])
    L = ["# Word overlap of the generated ToM data with the ToM test (Table 6)", "",
         "Per unit (narration or question), the longest word n-gram it shares with its nearest test unit (TF-IDF cosine). "
         "Test units: %d." % len(saxe), "",
         "| set | units | longest shared word n-gram: median / max | units sharing a word 8-gram |", "|---|---|---|---|"]
    eights = []
    for name, U in sets.items():
        ref = sx["B1"] if name.startswith("REFERENCE") else saxe
        arg = (vec.transform(U) @ vec.transform(ref).T).toarray().argmax(1)
        ls = [longest_shared(u, ref[j]) for u, j in zip(U, arg)]
        eights += [(name, u, ref[j]) for u, j, x in zip(U, arg, ls) if x >= 8]
        L.append(f"| {name} | {len(U)} | {int(np.median(ls))} / {max(ls)} | {sum(x >= 8 for x in ls)} |")
    L += ["", "## Units sharing a word 8-gram with the test", ""] + [f"- **{n}**: “{u[:200]}” ↔ “{r[:200]}”" for n, u, r in eights]
    out = ROOT / "data/generated/eng/paper/contamination_audit.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
