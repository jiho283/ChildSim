#!/usr/bin/env python3
"""Age-graded ToM episodes: the rehearsal episodes, but answered the way a child OF THAT AGE answers.

The AT recipe's Gemini episodes (episode_data.py) answer every question correctly and copy the same answers into every
age bin, so the trained model keeps its competence and stays FLAT across requested ages (unsteered Saxe .82-.84); the
whole age gradient then comes from external steering. Here the age gradient is put into the data itself.

Three design rules, each from an earlier failure:
  1. RATES COME FROM THE LITERATURE, NOT FROM GEMINI. Asked to "answer like a 5-year-old", an LLM gives ceiling or floor
     (Exp 2 / teacher-prompt validation). Gemini writes, per question, BOTH the correct answer and the construct's
     child-typical wrong answer; whether a given child gives one or the other is sampled here from Wellman & Liu /
     Peterson 2012 per-age pass rates (multi_steer.TARGET; second-order = author estimate).
  2. ONE CHILD, ONE ABILITY. Each (episode, age) draws a single latent u ~ U(0,1); construct c is passed iff u < p(c, age)
     (comonotone coupling: exact per-construct marginals AND a consistent child -- one who passes a harder construct passes
     the easier ones), with a small per-question noise EPS. Independent per-question sampling would make every child
     incoherent and teach no construct order.
  3. FAIL THE INFERENCE, NOT THE STORY. Controls (where is it really / what happened first), true belief, desire-based
     emotion and the child's own preference are answered correctly at every age, so the data shows a child who follows
     the story and gets the mental-state inference wrong -- the selectivity a random direction lacks (chain Q).
Error types are the literature's: reality / own-knowledge for false belief and knowledge access, own preference for
diverse desires, own belief for diverse beliefs, the felt emotion for hidden emotion, the first-order answer for
second-order belief. Narration never confirms or corrects an answer. Saxe items, rates and transcripts are not used.

  write     -> data/steer/agegraded/episodes.json   (Gemini; each question tagged + correct/wrong answer [+ reasons])
  assemble  -> data/steer/agegraded/assembled.json  (per episode x age: sampled ability, answers, pass/fail per question)
  inspect   print assembled episodes and realised pass rates vs targets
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
for p in ("scripts", "scripts/train", "scripts/steer"):
    sys.path.insert(0, str(ROOT / p))
OUT = ROOT / "data/steer/agegraded"
BINS = ["4", "5-6", "7-8", "9-10"]
EPS = 0.10                      # per-question chance that a construct is re-drawn independently of the child's ability
NONANSWER_WHY = {"4": .15, "5-6": .10, "7-8": .05, "9-10": .03}   # author assumption: a failed "why?" is sometimes no reason at all
GRADED1 = ["DD", "DB", "KA", "LFB", "CFB", "HE", "SO"]
# v2 (2026-10-05): constructs of the standard ToM literature that v1 never asks. Chosen by COVERAGE (the same construct list the
# AT4 coverage episodes use, episode_data.KINDS_COV, plus sarcasm and white lies), never from Saxe items or Saxe rates.
GRADED2 = ["BE", "MOR", "SAR", "LIE", "ME", "PE"]
GRADED = GRADED1 + GRADED2
ALWAYS = ["TB", "DE", "CTRL", "PREF", "MTB"]
# Pass rates by bin 4 / 5-6 / 7-8 / 9-10. SAR is MEASURED (Peterson, Wellman & Slaughter 2012 Table 1, TD: .04 / .50 / .41 at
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
SETTINGS = ["a classroom", "a park", "a birthday party", "a kitchen", "a zoo", "a farm", "a beach", "a library", "a bedroom",
            "a soccer game", "a grocery store", "a campsite", "a museum", "a playground", "a bus ride", "grandma's house",
            "a bakery", "a garden", "a swimming pool", "a train station", "a pet shop", "a snowy yard"]
PROMPT = """Write {k} different episodes for a children's theory-of-mind study, read aloud by a friendly adult to a child.
Each episode is ONE story told in 3-6 short narration steps, with 5-8 questions spread through it (not all at the end).
Question types to use (each episode: at least {nmain} of these main types: {main}; plus at least one CTRL and, where natural, PREF, TB or DE):
{labels}
Rules:
- Tag every question with exactly one type code: {codes}, or WHY.
- WHY = a "Why?" / "How do you know?" follow-up right after a main-type question; give "of": the index (0-based, among the
  steps) of the question it follows. Add a WHY after at least two main-type questions.
- Choice questions name both options ("... the basket or the box?").
- For main types give "correct" (what a child who understands says) and "wrong" (the specific wrong answer a younger child
  typically gives for that type, as described above). For WHY give "correct" (a short reason that leads to the correct
  answer, e.g. "because she didn't see him move it") and "wrong" (the reason a child who gave the wrong answer gives, e.g.
  "because that's where it is"). For TB, DE, CTRL, PREF give only "correct". PREF "correct" is ONE of the two options
  (the child's pick), never both.
- All answers in a young child's words: a few words, simple grammar.
- Narration NEVER says whether the child's answer was right, never reveals the answer, and never asks the child to change it.
- DD needs a PREF question earlier in the same episode about the same two things X and Y. The narration then says the
  character likes X. DD "correct" = X and DD "wrong" = Y, written as the concrete words (never "the one the child picked",
  "the other one", "the opposite"). For that PREF, "correct" = Y (the child's pick is set to the thing the character does not like).
Settings: {settings}. Vary names, objects, wording and length a lot.
Output JSON only: a list of {k} objects {{"steps": [{{"narrate": "..."}} or {{"ask": "...", "type": "<code>", "correct": "...", "wrong": "...", "of": <int, WHY only>}}, ...]}}."""


META = re.compile(r"\b(the child|child picked|picked in|the opposite|the other one|the one (?:the|you) |did not pick|didn't pick)\b", re.I)


TARGET_OVERRIDE: dict = {}   # construct -> {bin: rate}; set by at4_graded.py --targets (2026-11-09: data/steer/targets_wl_78.json)


def targets():
    from multi_steer import TARGET
    T = {c: dict(v) for c, v in {**TARGET, **TARGET2}.items()}
    for c, bins in TARGET_OVERRIDE.items():
        T[c].update(bins)
    return T


def cmd_write(a):
    from generate import build_backend
    be, _ = build_backend("gemini", temperature=1.0)

    def ok_steps(st):
        out = []
        for i, s in enumerate(st):
            if not isinstance(s, dict):
                return None
            if s.get("narrate"):
                out.append({"narrate": s["narrate"].strip()}); continue
            t = s.get("type"); q = s.get("ask")
            if not q or t not in GRADED + ALWAYS + ["WHY"] or not s.get("correct"):
                return None
            x = {"ask": q.strip(), "type": t, "correct": str(s["correct"]).strip()}
            if META.search(x["correct"]) or META.search(str(s.get("wrong", ""))):
                return None                      # a placeholder ("the one the child picked") instead of an answer
            if t in GRADED or t == "WHY":
                if not s.get("wrong"):
                    return None
                x["wrong"] = str(s["wrong"]).strip()
            if t == "WHY":
                of = s.get("of")
                if not isinstance(of, int) or not (0 <= of < i) or st[of].get("type") not in GRADED:
                    return None
                x["of"] = of
            out.append(x)
        return out

    def one(k):
        rng = random.Random(f"agegraded:{k}" if a.set == "v1" else f"agegraded-{a.set}:{k}")
        # weighted draw without replacement: second-order belief, hidden emotion and knowledge access come back from Gemini
        # malformed more often (pilot: SO 3 kept of 30 episodes), so they are offered more often
        w = {"SO": 3, "HE": 2, "KA": 2}; pool = list(GRADED2 if a.set == "v2" else GRADED1); main = []
        while len(main) < 4:
            c = rng.choices(pool, weights=[w.get(x, 1) for x in pool])[0]; main.append(c); pool.remove(c)
        always = ALWAYS if a.set == "v2" else [x for x in ALWAYS if x != "MTB"]
        labels = "\n".join(f"  {c}: {LABELS[c]}" for c in main + always)
        p = PROMPT.format(k=3, nmain=3, main=", ".join(main), labels=labels, settings=", ".join(rng.sample(SETTINGS, 3)),
                          codes=", ".join(main + always))
        for _ in range(3):
            try:
                txt = be.complete("You write materials for developmental psychology studies.", [{"role": "user", "content": p}], 8000)
                xs = json.loads(re.search(r"\[.*\]", txt, re.S).group(0)); out = []
                for i, x in enumerate(xs):
                    st = ok_steps(x.get("steps", []))
                    if st and sum(s.get("type") in GRADED for s in st) >= 2:
                        out.append({"id": f"ag{k}_{i}" if a.set == "v1" else f"ag{a.set}_{k}_{i}", "batch": k, "split": "heldout" if k % 10 == 9 else "train", "steps": st})
                return out, len(xs)
            except Exception as e:  # noqa: BLE001
                print(f"[ag-write] {k} retry: {e}", flush=True)
        return [], 0
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / a.out
    res = json.loads(f.read_text()) if f.exists() and a.append else []
    have = {e["batch"] for e in res}
    todo = [k for k in range(a.start, a.start + a.n // 3) if k not in have]
    asked = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        for r, n in ex.map(one, todo):
            res += r; asked += n
    f.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    n_q = defaultdict(int)
    for e in res:
        for s in e["steps"]:
            if "ask" in s:
                n_q[s["type"]] += 1
    print(f"[ag-write] {len(res)} episodes kept ({asked} written this run), questions by type {dict(n_q)}")


def _options(q):
    """'... X or Y?' -> [X, Y] (the two named options of a choice question), else []."""
    m = re.search(r"(?:,|:)?\s*([^,?:]+?)\s+or\s+([^?]+)\?*\s*$", q.strip())
    if not m:
        return []
    a, b = m.group(1).strip(), m.group(2).strip()
    a = re.sub(r"^(?:do you like|which (?:one |\w+ )?do you like (?:better|best|more)?(?: to \w+)?|like better|better|best)\s*,?\s*", "", a, flags=re.I)
    return [x.strip(" .") for x in (a, b) if x.strip(" .")]


def _pref_answer(e, i, s, rng):
    """The child's own pick. Linked to a later DD on the same two things -> the thing the character does NOT like
    (= that DD's wrong answer), which is what makes the DD question a diverse-desires question at all."""
    for t in e["steps"][i + 1:]:
        if t.get("type") == "DD":
            w = t["wrong"].lower(); opts = _options(s["ask"])
            if any(o.lower() in w or w.strip(" .!the") in o.lower() for o in opts) or not opts:
                return t["wrong"]
    c = s["correct"]
    if re.search(r"\bor\b|\[or:", c):
        opts = _options(s["ask"]) or [x.strip(" []") for x in re.split(r"\bor\b|\[or:", c) if x.strip(" []")]
        return rng.choice(opts) if opts else c
    return c


def assemble(eps, seed=0, all_correct=False, all_wrong=False, reasons=None, reason_w=None, strat=False, mono=False):
    """Per episode x age. all_correct=True is the control arm: the SAME episodes, every answer correct at every age.
    all_wrong=True gives every graded answer (and its why) the child-typical WRONG version -- only so that a wrong-path trace
    exists for every question, which the DPO pairs need (dpo.py); never trained on as SFT data.
    reasons: for WHY steps that carry "wrong_reasons" (at4_graded.py) -- "diverse" draws the kind from reason_w[age],
    "reality" always takes R. Episodes with "fixed_pref" keep their written PREF answer. Without these fields the random
    stream is unchanged (v1 / v2 assemblies reproduce exactly).
    strat=True: the per-child abilities of each age are STRATIFIED over the episodes (u_k = (pi(k) + U) / N for a random
    permutation pi) instead of i.i.d. -- the effective sample of a construct is the number of episodes that ask it, so i.i.d.
    draws can miss a target by several SE on one construct (AT4 episodes, 4-year-old location FB: .60 vs .43).
    mono=True: ONE child rank per episode shared by its four ages (and its per-question EPS noise too), so an older child passes
    every question a younger child passed on the same story -- the i.i.d.-per-age draw gives 28% of AT4 questions an age
    inversion. Per-age marginals are unchanged (same stratified u_k at every age); only the within-story age contrast changes."""
    T = targets(); rng = random.Random(seed); out = []
    U = {}
    if strat:
        srng = random.Random(f"strat:{seed}")
        for b in BINS:
            perm = list(range(len(eps))); srng.shuffle(perm)
            U[b] = [(perm[k] + srng.random()) / len(eps) for k in range(len(eps))]
            if mono:
                U = {bb: U[b] for bb in BINS}; break
    elif mono:
        mrng = random.Random(f"mono:{seed}")
        U = dict.fromkeys(BINS, [mrng.random() for _ in eps])
    for ei, e in enumerate(eps):
        if mono:                          # per-question noise shared across the four ages of this story
            nrng = random.Random(f"mono-eps:{seed}:{ei}")
            noise = {i: (nrng.random() < EPS, nrng.random()) for i in range(len(e["steps"]))}
        for b in BINS:
            u = rng.random(); passed = {}
            if strat or mono:
                u = U[b][ei]
            steps = []
            for i, s in enumerate(e["steps"]):
                if "narrate" in s:
                    steps.append(s); continue
                t = s["type"]
                if t in GRADED:
                    uu = rng.random() if rng.random() < EPS else u
                    if mono:
                        uu = noise[i][1] if noise[i][0] else u
                    passed[i] = False if all_wrong else (all_correct or uu < T[t][b])
                    ans = s["correct"] if passed[i] else s["wrong"]
                    steps.append({"ask": s["ask"], "type": t, "answer": ans, "pass": passed[i]})
                elif t == "WHY":
                    ok = passed.get(s["of"], True)
                    kind = None
                    if not ok and not all_wrong and rng.random() < NONANSWER_WHY[b]:
                        ans = rng.choice(["I don't know.", "Because.", "Just because.", "I dunno."])
                    elif not ok and reasons and s.get("wrong_reasons"):
                        wr = s["wrong_reasons"]; ks = list(wr)
                        # always draw (same random stream in both modes -> identical pass/fail; only the reason text differs)
                        kind = rng.choices(ks, weights=[reason_w[b].get(k, 0) + 1e-6 for k in ks])[0]
                        if reasons == "reality" and "R" in wr:
                            kind = "R"
                        ans = wr[kind]
                    else:
                        ans = s["correct"] if ok else s["wrong"]
                    steps.append({"ask": s["ask"], "type": t, "answer": ans, "pass": ok, "of": s["of"], **({"reason_kind": kind} if kind else {})})
                elif t == "PREF":
                    steps.append({"ask": s["ask"], "type": t, "answer": s["correct"] if e.get("fixed_pref") else _pref_answer(e, i, s, rng), "pass": True})
                else:
                    steps.append({"ask": s["ask"], "type": t, "answer": s["correct"], "pass": True})
            # ability = 1 - u: high = passes more (construct c is passed iff u < p(c, age))
            out.append({"id": f"{e['id']}|{b}", "episode": e["id"], "split": e["split"], "age_bin": b, "ability": round(1 - u, 3), "steps": steps})
    return out


def cmd_assemble(a):
    eps = json.loads((OUT / a.episodes).read_text())
    res = assemble(eps, a.seed, a.all_correct, a.all_wrong)
    (OUT / a.assembled).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    report(res)


def report(res):
    T = targets(); acc = defaultdict(list)
    for r in res:
        for s in r["steps"]:
            if s.get("type") in GRADED:
                acc[(s["type"], r["age_bin"])].append(s["pass"])
    print("realised pass rate (n) vs target:")
    for c in GRADED:
        print(f"  {c:4s} " + "  ".join(f"{b}: {sum(acc[(c, b)]) / max(1, len(acc[(c, b)])):.2f}({len(acc[(c, b)])})/{T[c][b]:.2f}" for b in BINS))


def cmd_inspect(a):
    res = json.loads((OUT / a.assembled).read_text())
    report(res)
    by = defaultdict(dict)
    for r in res:
        by[r["episode"]][r["age_bin"]] = r
    for eid in list(by)[: a.k]:
        print(f"\n===== {eid}")
        rows = by[eid]
        for i, s in enumerate(rows["4"]["steps"]):
            if "narrate" in s:
                print(f"  [N] {s['narrate']}")
            else:
                ans = " | ".join(f"{b}{'' if rows[b]['steps'][i]['pass'] else '✗'}: {rows[b]['steps'][i]['answer']}" for b in BINS)
                print(f"  [{s['type']}] {s['ask']}\n        {ans}")
        print("  ability: " + " ".join(f"{b}={rows[b]['ability']}" for b in BINS))


AGE = {"4": "4-year-old", "5-6": "5- or 6-year-old", "7-8": "7- or 8-year-old", "9-10": "9- or 10-year-old"}


def cmd_traces(a):
    """Reasoning-arm data: per assembled (episode, age), Gemini writes the child's inner thoughts before EACH answer, leading to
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
    """Training corpus: the 30k CHILDES slots every AT arm trains on (data/steer/kl/subset.json) + one replay-format row per
    question of every TRAIN (episode, age), the answer being THAT child's answer (age-graded) -> --dst, + the slot list, +
    the trace corpus (GOLD CHILDES shards + these traces) -> data/train_sft/rationale/<trace_name>/."""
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


def cmd_addeps(a):
    """Add all-correct rehearsal episodes (episode_data.py format, e.g. the AT4 coverage set) to a built age-graded corpus:
    --base-dst corpus + --add-episodes TRAIN rows (every bin, same answer) -> --dst; subset and trace dir likewise extended."""
    import os, shutil
    SFT = ROOT / "data/train_sft"; KL = ROOT / "data/steer/kl"
    eps = [e for f in a.add_episodes for e in json.loads((KL / f).read_text()) if e["split"] == "train"]
    T = {}
    for f in a.add_traces:
        T.update(json.loads((KL / f).read_text()))
    base, dst = ROOT / a.base_dst, ROOT / a.dst
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "sft/eng").mkdir(parents=True)
    os.symlink(SFT / "dev", dst / "dev")
    for f in SFT.iterdir():
        if f.is_file():
            os.symlink(f, dst / f.name)
    new, trows, stats = [], [], {}
    for f in sorted((base / "sft/eng").glob("*.jsonl")):
        b = f.stem; extra = []
        if b in BINS:
            for e in eps:
                ctx, pending = [], []
                for j, s in enumerate(e["steps"]):
                    if s.get("narrate"):
                        pending.append(s["narrate"].strip()); continue
                    ctx.append({"role": "adult", "text": " ".join(pending + [s["ask"].strip()]), "n_utts": 1}); pending = []
                    gold = s["answer"].strip(); sid = f"ep:{e['id']}:{b}:{j}"
                    extra.append(json.dumps({"slot_id": sid, "language": "eng", "file": "synthetic/tom_episodes", "corpus": "ToMEpisodes",
                                             "age_months": None, "age_bin": b, "age_source": "synthetic", "target_speaker": "CHI",
                                             "child_uid": f"ep::{e['id']}", "context": list(ctx), "activity": "language_test",
                                             "activity_source": "synthetic", "prompt_role": "adult", "peer_turns": 0, "peer_tokens": 0,
                                             "gold": gold, "gold_n_tokens": len(gold.split()), "gold_n_utts": 1, "gold_utts": [gold],
                                             "n_context_turns": len(ctx), "tom_kind": s.get("kind")}, ensure_ascii=False))
                    new.append(sid); trows.append({"slot_id": sid, "trace": T.get(f"{e['id']}|{b}|{j}", "")})
                    ctx.append({"role": "child", "text": gold, "n_utts": 1})
        (dst / "sft/eng" / f.name).write_text(f.read_text(encoding="utf-8").rstrip("\n") + "\n" + "".join(x + "\n" for x in extra), encoding="utf-8")
        stats[b] = len(extra)
    sub = json.loads((KL / a.base_subset).read_text())
    (KL / a.subset_out).write_text(json.dumps(sub + new))
    gd = SFT / "rationale" / a.trace_name / "eng"
    if gd.parent.exists():
        shutil.rmtree(gd.parent)
    gd.mkdir(parents=True)
    for f in sorted((SFT / "rationale/gold_neutral/eng").glob("*.jsonl")):
        os.symlink(f, gd / f.name)
    old = (SFT / "rationale" / a.base_trace / "eng/episodes.jsonl").read_text(encoding="utf-8").rstrip("\n")
    (gd / "episodes.jsonl").write_text(old + "\n" + "\n".join(json.dumps(x, ensure_ascii=False) for x in trows) + "\n")
    print(f"[ag-addeps] {a.dst}: added rows per bin {stats} | subset {len(sub)} -> {len(sub) + len(new)} | added traces {len(trows)}, "
          f"empty {sum(not x['trace'] for x in trows)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["write", "assemble", "inspect", "traces", "build", "addeps"])
    ap.add_argument("--set", choices=["v1", "v2"], default="v1", help="write: v1 constructs or the v2 coverage constructs")
    ap.add_argument("--base-dst", default="data/train_sft_ag", help="addeps: built age-graded corpus to extend")
    ap.add_argument("--base-subset", default="subset_ag.json")
    ap.add_argument("--base-trace", default="gold_ag")
    ap.add_argument("--add-episodes", nargs="+", default=["episodes_cov.json"], help="addeps: episode_data files under data/steer/kl")
    ap.add_argument("--add-traces", nargs="+", default=["episode_traces_cov.json"])
    ap.add_argument("--n", type=int, default=30, help="write: episodes to request (3 per Gemini call)")
    ap.add_argument("--start", type=int, default=0, help="write: first batch index")
    ap.add_argument("--append", action="store_true", help="write: add to an existing file, skipping batches already there")
    ap.add_argument("--out", default="episodes.json")
    ap.add_argument("--episodes", default="episodes.json")
    ap.add_argument("--assembled", default="assembled.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=4, help="inspect: episodes to print")
    ap.add_argument("--all-correct", action="store_true", help="assemble: control arm, every answer correct at every age")
    ap.add_argument("--all-wrong", action="store_true", help="assemble: every graded answer wrong (wrong-path traces for DPO only)")
    ap.add_argument("--traces-out", default="traces.json", help="traces/build: trace file under data/steer/agegraded")
    ap.add_argument("--dst", default="data/train_sft_ag", help="build: corpus dir")
    ap.add_argument("--subset-out", default="subset_ag.json", help="build: slot list under data/steer/kl")
    ap.add_argument("--trace-name", default="gold_ag", help="build: rationale dir name")
    a = ap.parse_args()
    {"write": cmd_write, "assemble": cmd_assemble, "inspect": cmd_inspect, "traces": cmd_traces, "build": cmd_build, "addeps": cmd_addeps}[a.cmd](a)


if __name__ == "__main__":
    main()
