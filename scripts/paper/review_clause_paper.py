#!/usr/bin/env python3
"""Subordination gap (the "sub." column of Tables 13 and 14): model minus children share of turns with at least one
subordinate clause, on the same openings, per system and training run at all four ages; mean +- SD over runs.

Both sides get the same text treatment, because CHILDES turns carry no punctuation and model turns do: tokens lower-cased,
punctuation and CHAT placeholders (xxx / yyy / www) dropped (replay_vocab.norm_tok), the turn joined into one string and
parsed with spaCy en_core_web_sm. A clause is subordinate when a VERB or AUX heads a ccomp, xcomp, advcl, relcl, acl,
csubj or csubjpass dependency.

  python scripts/paper/review_clause_paper.py   (childsim env: spaCy)
  -> data/generated/eng/paper/review_cpu/clauses_paper_1212.{md,json}
"""
import json, sys
from pathlib import Path
import numpy as np
import spacy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import review_replay_stats as RR  # noqa: E402

OUT = RR.OUT
BINS = ["4", "5-6", "7-8", "9-10"]
SUB = {"ccomp", "xcomp", "advcl", "relcl", "acl", "csubj", "csubjpass"}
# system -> training seed -> talk folder under data/generated/eng (the rows of Tables 13 and 14)
ARMS = {"alpha 0": {"0": "steer/q27_27b_at4nokl_hf", "2": "steer/hf_27b_at4nokl_s2", "3": "steer/hf_27b_at4nokl_s3"},
        "both-phase": {"0": "steer/q27_27b_at4own_steered", "2": "steer/q27_27b_at4nokl_s2own_steered", "3": "steer/q27_27b_at4nokl_s3own_steered"},
        "trace-only": {"0": "steer/q27_27b_at4ownT_steered", "2": "steer/q27_27b_at4nokl_s2ownT_steered", "3": "steer/hfT_27b_at4nokl_s3ownT"},
        "trace-only random": {"0": "steer/q27_27b_at4ownRT_steered", "2": "steer/hfT_27b_at4nokl_s2ownRT", "3": "steer/hfT_27b_at4nokl_s3ownRT"},
        "matched both-phase": {"2": "steer/hfM_27b_at4nokl_s2ownM", "3": "steer/hfM_27b_at4nokl_s3ownM"},
        "answer-only": {"0": "steer/hfA_27b_at4ownA"},
        "text in trace": {"0": "steer/hfX_27b_at4own", "2": "steer/hfX_27b_at4nokl_s2own", "3": "steer/hfX_27b_at4nokl_s3own"},
        "AT4g": {s: f"steer/hf_27b_at4g78_s{s}" for s in "023"},
        "Gemini age prompt": {"0": "exp7/gemini-3.8-flash/baseline_scene"}, "GPT age prompt": {"0": "exp7/gpt-5.6-luna/baseline_scene"},
        "Gemini ability prompt": {"0": "exp7/gemini-3.8-flash/teacher"}, "GPT ability prompt": {"0": "exp7/gpt-5.6-luna/teacher"},
        "base age prompt": {"0": "steer/hf_27b_base_age"}, "base ability prompt": {"0": "steer/hf_27b_base_ability"},
        "child-style ability prompt": {"0": "steer/hf_27b_at4nokl_s0_ability"}}
STEM = "clauses_paper_1212"


def clean(toks):
    return [w for w in map(RR.rv.norm_tok, toks) if w and w not in ("xxx", "yyy", "www")]


def has_sub(nlp, texts):
    """per text: True if a VERB / AUX heads a subordinate-clause dependency"""
    return np.array([any(t.pos_ in ("VERB", "AUX") and t.dep_ in SUB for t in doc) for doc in nlp.pipe(texts, batch_size=256)], dtype=bool)


def main():
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    J = {}
    L = ["# Subordination gap (Tables 13, 14)", "", "model − child share of turns with a subordinate clause, same openings.", ""]
    for b in BINS:
        J[b] = {}; child = {}
        L += [f"## Age {b}", "", "| arm | seed | n | model share | child share | gap |", "|---|---|---|---|---|---|"]
        for a, dd in ARMS.items():
            for s, d in dd.items():
                sl = RR.load(d, b)
                if not sl:
                    continue
                keys = sorted(sl)
                g = has_sub(nlp, [" ".join(clean(sl[k]["gen"])) for k in keys])
                miss = [k for k in keys if k not in child]
                for k, v in zip(miss, has_sub(nlp, [" ".join(clean(sl[k]["gold"])) for k in miss])):
                    child[k] = v
                c = np.array([child[k] for k in keys])
                gm, cm = float(g.mean()), float(c.mean())
                J[b][f"{a} s{s}"] = {"arm": a, "seed": s, "n": len(keys), "model": gm, "child": cm, "gap": gm - cm}
                L.append(f"| {a} | {s} | {len(keys)} | {gm:.3f} | {cm:.3f} | {gm - cm:+.3f} |")
        L.append("")
    L += ["## Per arm: mean ± SD over runs", "", "| arm | " + " | ".join(BINS) + " |", "|---|" + "---|" * len(BINS)]
    for a in ARMS:
        row = []
        for b in BINS:
            v = [x["gap"] for x in J[b].values() if x["arm"] == a]
            row.append("—" if not v else (f"{np.mean(v):+.3f}" if len(v) == 1 else f"{np.mean(v):+.3f} ± {np.std(v, ddof=1):.3f}"))
        L.append(f"| {a} | " + " | ".join(row) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{STEM}.json").write_text(json.dumps(J, indent=1))
    (OUT / f"{STEM}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[-(len(ARMS) + 2):]))


if __name__ == "__main__":
    main()
