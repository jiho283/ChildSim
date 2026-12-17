#!/usr/bin/env python3
"""Clause density on paired replay (reviewer request: speech beyond length -- school-age growth is in clause density and
subordination, Nippold). CPU only, existing generations, the same slots as review_replay_stats.py.

Both sides get the same text treatment, because CHILDES turns carry no punctuation and model turns do: tokens lowercased,
punctuation and CHAT placeholders (xxx / yyy / www) dropped (replay_vocab.norm_tok), the turn joined into one string and parsed
with spaCy en_core_web_sm. A clause is a VERB / AUX head with dependency ROOT, conj, ccomp, xcomp, advcl, relcl, acl, csubj or
csubjpass; the last six are subordinate. Per system and age: clauses per turn, share of turns with >= 1 subordinate clause,
subordinate clauses per 100 tokens, each next to the real child in the same slots, and a paired slot bootstrap (1,000) of the
subordinate-turn share gap (model - child).

  python scripts/paper/review_clause_stats.py  -> data/generated/eng/paper/review_cpu/{clauses.md,clauses.json}
"""
import json, sys
from pathlib import Path

import numpy as np
import spacy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/paper"))
import review_replay_stats as RR  # noqa: E402
import replay_vocab as rv  # noqa: E402

OUT = ROOT / "data/generated/eng/paper/review_cpu"
BINS = ["4", "5-6", "7-8", "9-10"]
ARMS = {**RR.ARMS,
        "r s0 trace-only": "steer/q27_27b_at4ownT_steered", "r s2 trace-only": "steer/q27_27b_at4nokl_s2ownT_steered",
        "rand 3000 trace-only": "steer/q27_27b_at4ownRT_steered",
        # 2026-11-10: confirmatory seed 3, alpha-0 seeds 2 / 3, both-phase matched to the trace-only calibration FB, prompting
        "r s3 trace-only": "steer/hfT_27b_at4nokl_s3ownT", "alpha0 s2": "steer/hf_27b_at4nokl_s2", "alpha0 s3": "steer/hf_27b_at4nokl_s3",
        "matched both-phase s2": "steer/hfM_27b_at4nokl_s2ownM", "matched both-phase s3": "steer/hfM_27b_at4nokl_s3ownM",
        "answer-only s0": "steer/hfA_27b_at4ownA", "base age prompt": "steer/hf_27b_base_age", "base ability prompt": "steer/hf_27b_base_ability",
        "child-style ability prompt": "steer/hf_27b_at4nokl_s0_ability"}
CLAUSE = {"ROOT", "conj", "ccomp", "xcomp", "advcl", "relcl", "acl", "csubj", "csubjpass"}
SUB = CLAUSE - {"ROOT", "conj"}


def clean(toks):
    return [w for w in map(rv.norm_tok, toks) if w and w not in ("xxx", "yyy", "www")]


def counts(nlp, texts):
    out = []
    for doc in nlp.pipe(texts, batch_size=256):
        c = s = 0
        for t in doc:
            if t.pos_ in ("VERB", "AUX") and t.dep_ in CLAUSE:
                c += 1; s += t.dep_ in SUB
        out.append((c, s, len(doc)))
    return np.array(out, dtype=float).reshape(-1, 3)


def summ(a):
    c, s, n = a[:, 0], a[:, 1], a[:, 2]
    return {"clauses_per_turn": float(c.mean()), "sub_turn_share": float((s > 0).mean()),
            "sub_per_100tok": float(100 * s.sum() / max(n.sum(), 1))}


def main():
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    rng = np.random.default_rng(0)
    J, child = {}, {}
    L = ["# Clause density on paired replay", "",
         "Same slots as Table 1; both sides lowercased, punctuation removed, parsed with spaCy en_core_web_sm. Clause = VERB/AUX head "
         "(ROOT, conj, ccomp, xcomp, advcl, relcl, acl, csubj); subordinate = the last six. Gap = model − child in the same slots; "
         "CI = paired slot bootstrap of the subordinate-turn share gap.", ""]
    for b in BINS:
        L += [f"**Age {b}**", "", "| system | slots | clauses / turn | turns with a subordinate clause | subordinate / 100 tokens | "
              "sub-turn gap [95% CI] |", "|---|---|---|---|---|---|"]
        J[b] = {}
        for lab, d in ARMS.items():
            s = RR.load(d, b)
            if not s:
                continue
            keys = sorted(s)
            g = counts(nlp, [" ".join(clean(s[k]["gen"])) for k in keys])
            if b not in child:
                child[b] = {k: v for k, v in zip(keys, counts(nlp, [" ".join(clean(s[k]["gold"])) for k in keys]))}
            missing = [k for k in keys if k not in child[b]]
            if missing:
                for k, v in zip(missing, counts(nlp, [" ".join(clean(s[k]["gold"])) for k in missing])):
                    child[b][k] = v
            c = np.array([child[b][k] for k in keys])
            gm, cm = summ(g), summ(c)
            dd = (g[:, 1] > 0).astype(float) - (c[:, 1] > 0).astype(float)
            bs = np.sort([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(1000)])
            J[b][lab] = {"model": gm, "child": cm, "sub_turn_gap": float(dd.mean()), "ci": [float(bs[25]), float(bs[974])], "n": len(keys)}
            if "real child" not in J[b]:
                J[b]["real child"] = {"model": cm}
                L.append(f"| real child | {len(keys)} | {cm['clauses_per_turn']:.2f} | {cm['sub_turn_share']:.3f} | {cm['sub_per_100tok']:.2f} | — |")
            L.append(f"| {lab} | {len(keys)} | {gm['clauses_per_turn']:.2f} | {gm['sub_turn_share']:.3f} | {gm['sub_per_100tok']:.2f} | "
                     f"{dd.mean():+.3f} [{bs[25]:+.3f}, {bs[974]:+.3f}] |")
        L.append("")
    L += ["## Age gradient (4 → 9–10, same slots per age)", "", "| system | clauses / turn | sub-turn share | sub / 100 tok |", "|---|---|---|---|"]
    for lab in ["real child"] + list(ARMS):
        if lab in J["4"] and lab in J["9-10"]:
            a, z = J["4"][lab]["model"], J["9-10"][lab]["model"]
            L.append(f"| {lab} | {a['clauses_per_turn']:.2f} → {z['clauses_per_turn']:.2f} | {a['sub_turn_share']:.3f} → {z['sub_turn_share']:.3f} | "
                     f"{a['sub_per_100tok']:.2f} → {z['sub_per_100tok']:.2f} |")
    (OUT / "clauses.json").write_text(json.dumps(J, indent=1))
    (OUT / "clauses.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
