#!/usr/bin/env python3
"""Training to fail by age: the ToM episodes answered the way a child OF THAT AGE answers (paper Appendix G).

at4_graded.py annotate tags every question of the 900 episodes with a construct code and a child-typical wrong answer
(plus wrong reasons for "why?" follow-ups); at4_graded.py assemble then calls assemble() here, which samples per episode
and age which questions this child passes:
  * one latent ability u per child; construct c is passed iff u < p(c, age), with probability EPS a question is decided
    by a fresh draw instead; the abilities of each age are stratified over the episodes (at4_graded.py --iid: i.i.d.);
  * the pass rates p(c, age) come from the literature (TARGET1: Peterson, Wellman & Slaughter 2012 / Wellman & Liu,
    second-order belief an author estimate; TARGET2: author estimates, see below), never from the ToM test;
  * controls, true belief, desire-based emotion, the child's own preference and moral judgement with knowledge are
    always answered correctly; a failed "why?" gets a non-answer with probability NONANSWER_WHY, otherwise a wrong reason.

  traces  Gemini writes the child's inner thoughts before each answer of every TRAIN (episode, age)
          -> data/steer/agegraded/<--traces-out>
  build   CHILDES subset + one replay-format row per question -> --dst, the slot list (data/steer/kl/<--subset-out>)
          and the trace corpus data/train_sft/rationale/<--trace-name>/eng/
File arguments (--assembled, --traces-out, --subset-out) are file names inside those folders, not paths.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/steer/agegraded"
BINS = ["4", "5-6", "7-8", "9-10"]
EPS = 0.10                      # per-question chance that a construct is re-drawn independently of the child's ability
NONANSWER_WHY = {"4": .15, "5-6": .10, "7-8": .05, "9-10": .03}   # author assumption: a failed "why?" is sometimes no reason at all
GRADED1 = ["DD", "DB", "KA", "LFB", "CFB", "HE", "SO"]
GRADED2 = ["BE", "MOR", "SAR", "LIE", "ME", "PE"]
GRADED = GRADED1 + GRADED2
ALWAYS = ["TB", "DE", "CTRL", "PREF", "MTB"]
# Pass rates by bin 4 / 5-6 / 7-8 / 9-10 for GRADED1: the Wellman & Liu scale rates of typically developing children
# (Peterson, Wellman & Slaughter 2012 groups); SO is an author estimate. at4_graded.py --targets overrides cells.
TARGET1 = {"DD": {"4": 0.9565, "5-6": 0.875, "7-8": 0.97, "9-10": 1.0},
           "DB": {"4": 0.8261, "5-6": 0.9375, "7-8": 0.97, "9-10": 1.0},
           "KA": {"4": 0.7391, "5-6": 1.0, "7-8": 1.0, "9-10": 1.0},
           "CFB": {"4": 0.4348, "5-6": 0.6875, "7-8": 0.85, "9-10": 1.0},
           "LFB": {"4": 0.4348, "5-6": 0.6875, "7-8": 0.85, "9-10": 1.0},
           "HE": {"4": 0.2174, "5-6": 0.5, "7-8": 0.65, "9-10": 0.7931},
           "SO": {"4": 0.08, "5-6": 0.35, "7-8": 0.65, "9-10": 0.85}}
# TARGET2: constructs of the standard ToM literature beyond the Wellman & Liu scale, by bin 4 / 5-6 / 7-8 / 9-10.
# SAR is MEASURED (Peterson, Wellman & Slaughter 2012 Table 1, TD: .04 / .50 / .41 at
# mean age 4.75 / 6.96 / 8.77, the same groups the W&L targets come from), made monotone by pooling the two older groups
# (isotonic, n-weighted: 20/45 = .44). The other five are AUTHOR ESTIMATES that encode only what the cited work establishes
# qualitatively -- the construct's order relative to first-order false belief and the age window of the shift:
#   BE  belief-based emotion lags false belief by about a year (Harris et al. 1989; de Rosnay, Pons, Harris & Morrell 2004)
#   MOR intent over outcome for accidental harm, shifts between 4 and 8 (Killen et al. 2011; Cushman et al. 2013; Baird & Astington 2004)
#   LIE the prosocial reason for a white lie (Talwar & Lee 2002, 2007; Broomfield, Robinson & Robinson 2002)
#   ME  two emotions at once from one event, 5-10 (Harter & Buddin 1987; Larsen, To & Fireman 2007)
#   PE  emotion from a remembered past event rather than the present situation (Lagattuta & Wellman 2001; Lagattuta, Wellman & Flavell 1997)
TARGET2 = {"BE": {"4": .25, "5-6": .55, "7-8": .80, "9-10": .92},
           "MOR": {"4": .30, "5-6": .55, "7-8": .75, "9-10": .88},
           "SAR": {"4": .04, "5-6": .44, "7-8": .44, "9-10": .44},
           "LIE": {"4": .30, "5-6": .55, "7-8": .75, "9-10": .88},
           "ME": {"4": .05, "5-6": .20, "7-8": .45, "9-10": .70},
           "PE": {"4": .40, "5-6": .65, "7-8": .85, "9-10": .92}}
LABELS = {
    "DD": "diverse desires -- first the child is asked what THEY like; later: which will the character (who likes the OTHER thing) choose? "
          "wrong = the thing the child said they like",
    "DB": "diverse beliefs -- nobody knows where something is; the character THINKS it is in one place; where will the character look? "
          "wrong = the other place (where the child would look / where it really turns out to be)",
    "KA": "knowledge access -- a closed container; the character never looked inside and was not told: does the character know what is "
          "inside, yes or no? wrong = 'yes' (the listener knows, so they assume the character does too)",
    "LFB": "location false belief -- object moved while the character was away and did not see; where will the character look first? "
           "wrong = where the object really is now",
    "CFB": "contents false belief -- a familiar box holds something unexpected; what does a character who never looked think is inside? "
           "wrong = what is really inside",
    "HE": "hidden emotion -- the character feels bad but hides it so others won't tease them; how does the character LOOK on the outside? "
          "wrong = the emotion they really feel",
    "SO": "second-order belief -- what does A think that B thinks (B secretly saw something A does not know B saw)? "
          "wrong = what B really saw / the first-order answer",
    "TB": "true belief -- the character SAW the object being moved; where will they look? (no wrong answer needed)",
    "DE": "desire-based emotion -- the character gets or does not get what they wanted; how do they feel? (no wrong answer needed)",
    "CTRL": "control -- answerable from the facts alone: where is it really now / where did it start / what happened first (no wrong answer needed)",
    "PREF": "the CHILD's own preference: which do YOU like better, X or Y? (answer: pick one; no wrong answer)",
    "BE": "belief-based emotion -- the character WRONGLY thinks something good (or bad) is about to happen; how do they feel BEFORE they "
          "find out? wrong = the feeling that fits what is REALLY there (e.g. 'sad' because the box really has rocks, though she thinks it has candy)",
    "MOR": "moral judgment about intent -- someone causes harm by ACCIDENT without knowing (or tried to help and it went wrong); "
           "is that naughty? / who is naughtier? wrong = judging by the bad outcome ('yes, naughty, because the cup broke')",
    "SAR": "sarcasm -- someone says the opposite of what they mean in a clearly bad situation ('Oh great, just what I wanted' when it "
           "rains on the picnic); did they really mean it / what did they mean? wrong = the literal meaning ('yes, she likes the rain')",
    "LIE": "white lie -- someone says something untrue to be kind (says they love a gift they do not like); why did they say that? "
           "wrong = the literal reason ('because she loves it') or 'she is being bad'",
    "ME": "mixed emotions -- one event makes the character feel two different things at once (excited to move but sad to leave a friend); "
          "how do they feel? wrong = only one of the two feelings",
    "PE": "emotion from a PAST experience -- something bad (or good) happened with a person, place or thing earlier; later it looks harmless "
          "(or scary) now; how does the character feel NOW? wrong = the feeling that fits only how it looks now",
    "MTB": "moral judgment with knowledge -- the character KNEW and did something unkind on purpose; is that naughty? (no wrong answer needed)",
}

META = re.compile(r"\b(the child|child picked|picked in|the opposite|the other one|the one (?:the|you) |did not pick|didn't pick)\b", re.I)


TARGET_OVERRIDE: dict = {}   # construct -> {bin: rate}; set by at4_graded.py --targets (data/steer/targets_wl_78.json)


def targets():
    T = {c: dict(v) for c, v in {**TARGET1, **TARGET2}.items()}
    for c, bins in TARGET_OVERRIDE.items():
        T[c].update(bins)
    return T


def assemble(eps, seed=0, all_correct=False, reasons=None, reason_w=None, strat=True):
    """Per episode x age. all_correct=True is the control arm: the SAME episodes, every answer correct at every age.
    reasons: for WHY steps that carry "wrong_reasons" -- "diverse" draws the kind from reason_w[age], "reality" always
    takes R (the same random stream in both modes, so pass/fail is identical and only the reason text differs).
    strat=True: the abilities of each age are STRATIFIED over the episodes (u_k = (pi(k) + U) / N for a random permutation
    pi); strat=False draws them i.i.d. (only the `ability` field differs when all_correct=True)."""
    T = targets(); rng = random.Random(seed); out = []
    U = {}
    if strat:
        srng = random.Random(f"strat:{seed}")
        for b in BINS:
            perm = list(range(len(eps))); srng.shuffle(perm)
            U[b] = [(perm[k] + srng.random()) / len(eps) for k in range(len(eps))]
    for ei, e in enumerate(eps):
        for b in BINS:
            u = rng.random(); passed = {}
            if strat:
                u = U[b][ei]
            steps = []
            for i, s in enumerate(e["steps"]):
                if "narrate" in s:
                    steps.append(s); continue
                t = s["type"]
                if t in GRADED:
                    uu = rng.random() if rng.random() < EPS else u
                    passed[i] = all_correct or uu < T[t][b]
                    ans = s["correct"] if passed[i] else s["wrong"]
                    steps.append({"ask": s["ask"], "type": t, "answer": ans, "pass": passed[i]})
                elif t == "WHY":
                    ok = passed.get(s["of"], True)
                    kind = None
                    if not ok and rng.random() < NONANSWER_WHY[b]:
                        ans = rng.choice(["I don't know.", "Because.", "Just because.", "I dunno."])
                    elif not ok and reasons and s.get("wrong_reasons"):
                        wr = s["wrong_reasons"]; ks = list(wr)
                        kind = rng.choices(ks, weights=[reason_w[b].get(k, 0) + 1e-6 for k in ks])[0]
                        if reasons == "reality" and "R" in wr:
                            kind = "R"
                        ans = wr[kind]
                    else:
                        ans = s["correct"] if ok else s["wrong"]
                    steps.append({"ask": s["ask"], "type": t, "answer": ans, "pass": ok, "of": s["of"], **({"reason_kind": kind} if kind else {})})
                else:                         # TB, DE, CTRL, PREF (the annotated episodes fix the child's pick), MTB
                    steps.append({"ask": s["ask"], "type": t, "answer": s["correct"], "pass": True})
            # ability = 1 - u: high = passes more (construct c is passed iff u < p(c, age))
            out.append({"id": f"{e['id']}|{b}", "episode": e["id"], "split": e["split"], "age_bin": b, "ability": round(1 - u, 3), "steps": steps})
    return out


def report(res):
    T = targets(); acc = defaultdict(list)
    for r in res:
        for s in r["steps"]:
            if s.get("type") in GRADED:
                acc[(s["type"], r["age_bin"])].append(s["pass"])
    print("realised pass rate (n) vs target:")
    for c in GRADED:
        print(f"  {c:4s} " + "  ".join(f"{b}: {sum(acc[(c, b)]) / max(1, len(acc[(c, b)])):.2f}({len(acc[(c, b)])})/{T[c][b]:.2f}" for b in BINS))


AGE = {"4": "4-year-old", "5-6": "5- or 6-year-old", "7-8": "7- or 8-year-old", "9-10": "9- or 10-year-old"}


def cmd_traces(a):
    """Per assembled (episode, age), Gemini writes the child's inner thoughts before EACH answer, leading to
    exactly the answer that child gave -- including the wrong ones, which get the reasoning a child that age has for them
    ("I know it's really in the wagon"). Never told which answers are wrong; never says right or wrong."""
    from generate import build_backend
    be, _ = build_backend("gemini", temperature=0.7)
    R = [r for r in json.loads((OUT / a.assembled).read_text()) if r["split"] == "train"]
    f = OUT / a.traces_out
    res = json.loads(f.read_text()) if f.exists() else {}
    todo = [r for r in R if not any(k.startswith(r["id"] + "|") for k in res)]

    def one(r):
        lines, qs = [], []
        for j, s in enumerate(r["steps"]):
            if "narrate" in s:
                lines.append(f"STORY: {s['narrate']}")
            else:
                lines.append(f"Q{j}: {s['ask']}\nANSWER{j}: {s['answer']}"); qs.append(j)
        b = r["age_bin"]
        prompt = (f"A {AGE[b]} is listening to this story and answering the questions.\n\n" + "\n".join(lines) +
                  f"\n\nFor EACH question, write this child's own inner thoughts just before giving that answer: first person, the words and "
                  f"short sentences a {AGE[b]} uses, at most 40 words, thinking that leads to exactly the answer the child gave. If the answer "
                  "follows where something really is or what the child knows rather than what the character knows, write the thoughts a child "
                  "who answers that way has (for example, \"I know it's in the wagon, so he goes to the wagon\"). If the answer is 'I don't know' "
                  "or 'because', the thoughts are unsure. Do not say whether any answer is right or wrong. Do not mention being tested, roles or "
                  'AI. Output JSON only: an object mapping each question number to its thoughts, e.g. {"' + str(qs[0]) + '": "..."}.')
        for _ in range(3):
            try:
                txt = be.complete("You write materials for developmental psychology studies.", [{"role": "user", "content": prompt}], 3000)
                d = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
                return {f"{r['id']}|{j}": str(d.get(str(j), "")).strip() for j in qs}
            except Exception as ex:  # noqa: BLE001
                print(f"[ag-traces] retry {r['id']}: {ex}", flush=True)
        return {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for i, d in enumerate(ex.map(one, todo)):
            res.update(d)
            if i % 200 == 199:
                f.write_text(json.dumps(res, ensure_ascii=False))
    f.write_text(json.dumps(res, ensure_ascii=False))
    import statistics
    print("[ag-traces]", len(res), "empty", sum(not v for v in res.values()), "median words",
          statistics.median(len(v.split()) for v in res.values() if v))


def cmd_build(a):
    """Training corpus: the CHILDES subset (data/steer/kl/subset.json) + one replay-format row per question of every TRAIN
    (episode, age), the answer being THAT child's answer -> --dst, + the slot list, + the trace corpus (the 9B GOLD CHILDES
    shards + these traces) -> data/train_sft/rationale/<trace_name>/."""
    import os, shutil
    SFT = ROOT / "data/train_sft"; KL = ROOT / "data/steer/kl"
    R = [r for r in json.loads((OUT / a.assembled).read_text()) if r["split"] == "train"]
    T = json.loads((OUT / a.traces_out).read_text()) if (OUT / a.traces_out).exists() else {}
    dst = ROOT / a.dst
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "sft/eng").mkdir(parents=True)
    os.symlink(SFT / "dev", dst / "dev")
    for f in SFT.iterdir():
        if f.is_file():
            os.symlink(f, dst / f.name)
    by_bin = defaultdict(list); trows = []
    for r in R:
        ctx, pending = [], []
        for j, s in enumerate(r["steps"]):
            if "narrate" in s:
                pending.append(s["narrate"]); continue
            ctx.append({"role": "adult", "text": " ".join(pending + [s["ask"]]), "n_utts": 1}); pending = []
            gold = s["answer"]; sid = f"ag:{r['episode']}:{r['age_bin']}:{j}"
            by_bin[r["age_bin"]].append(json.dumps({
                "slot_id": sid, "language": "eng", "file": "synthetic/agegraded_episodes", "corpus": "ToMEpisodes",
                "age_months": None, "age_bin": r["age_bin"], "age_source": "synthetic", "target_speaker": "CHI",
                "child_uid": f"ag::{r['episode']}:{r['age_bin']}", "context": list(ctx), "activity": "language_test",
                "activity_source": "synthetic", "prompt_role": "adult", "peer_turns": 0, "peer_tokens": 0, "gold": gold,
                "gold_n_tokens": len(gold.split()), "gold_n_utts": 1, "gold_utts": [gold], "n_context_turns": len(ctx),
                "tom_kind": s["type"], "tom_pass": s["pass"]}, ensure_ascii=False))
            trows.append({"slot_id": sid, "trace": T.get(f"{r['id']}|{j}", "")})
            ctx.append({"role": "child", "text": gold, "n_utts": 1})
    stats = {}
    for f in sorted((SFT / "sft/eng").glob("*.jsonl")):
        extra = by_bin.get(f.stem, [])
        (dst / "sft/eng" / f.name).write_text(f.read_text(encoding="utf-8").rstrip("\n") + "\n" + "".join(x + "\n" for x in extra), encoding="utf-8")
        stats[f.stem] = len(extra)
    sub = json.loads((KL / "subset.json").read_text())
    new = [json.loads(x)["slot_id"] for v in by_bin.values() for x in v]
    (KL / a.subset_out).write_text(json.dumps(sub + new))
    gd = SFT / "rationale" / a.trace_name / "eng"
    if gd.parent.exists():
        shutil.rmtree(gd.parent)
    gd.mkdir(parents=True)
    for f in sorted((SFT / "rationale/gold_neutral/eng").glob("*.jsonl")):
        os.symlink(f, gd / f.name)
    (gd / "episodes.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in trows) + "\n")
    print(f"[ag-build] {a.dst}: episode rows per bin {stats} | subset {len(sub)} -> {len(sub) + len(new)} | traces {len(trows)}, "
          f"empty {sum(not x['trace'] for x in trows)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["traces", "build"])
    ap.add_argument("--assembled", default="at4g78_assembled.json", help="assembled file under data/steer/agegraded")
    ap.add_argument("--traces-out", default="at4g78_traces.json", help="traces/build: trace file under data/steer/agegraded")
    ap.add_argument("--dst", default="data/train_sft_at4g78", help="build: corpus dir")
    ap.add_argument("--subset-out", default="subset_at4g78.json", help="build: slot list under data/steer/kl")
    ap.add_argument("--trace-name", default="gold_at4g78", help="build: rationale dir name")
    a = ap.parse_args()
    {"traces": cmd_traces, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
