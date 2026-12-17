#!/usr/bin/env python3
"""Multi-axis steering: one child-typical-error direction PER ToM construct, its own age schedule, and a router
that decides which construct a question belongs to (CAST generalised to seven axes).

Why. The single reality-bias vector was fitted on false belief only; applied to the Saxe booklet it left
second-order belief at .93 while pushing first-order belief down -- an order no child shows. A child simulator
needs every construct to switch on at its own age (W&L order: diverse desires -> diverse beliefs -> knowledge access
-> contents false belief -> hidden emotion; then second-order belief).

Constructs, each with the child-typical wrong answer (the pole the vector points to):
  DD  diverse desire      X likes A, YOU like B                   error = your preference (egocentric)
  DB  diverse belief      X thinks garage, YOU think bushes       error = your belief
  KA  knowledge access    X never looked inside                   error = "yes, X knows"
  LFB location FB         object moved while X was away           error = the real location
  CFB contents FB         box holds something unexpected          error = the real contents
  HE  hidden emotion      X is sad but hides it; how does X LOOK? error = "sad" (inside feeling)
  SO  second-order belief A does not know B peeked                error = B's real (first-order) belief
Targets (pass rate by requested bin 4 / 5-6 / 7-8 / 9-10): W&L measured bands (tom_scale_wl.json, Peterson et al.
2012) for DD DB KA CFB HE, LFB = CFB, SO = the battery's AUTHOR ESTIMATE (P5 E[p,b]; no measured band exists).
W&L is therefore consumed by calibration; the Saxe booklet stays held out.

Subcommands
  extract     per-construct vector (CAA on the answer: prompt+error - prompt+correct, layer 12)   -> data/steer/multi/vectors.pt
  calibrate   --constructs ... alpha grid x 4 personas on held-out stories                          -> data/steer/multi/calib_<C>.json
  pick        per-construct, per-bin alpha                                                          -> data/steer/multi/schedule.json
  router      8-way linear router (7 constructs + other) on the last prompt token, layer 12         -> data/steer/multi/router.pt
  eval        mixed held-out stories with routing: per-construct pass rate vs target, routing accuracy
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("scripts", "scripts/train", "scripts/steer"):
    sys.path.insert(0, str(ROOT / p))
from belief_steer import (Steered, BINS, NAMES, OBJECTS, CONTAINERS, BOXES, system_for, user_text,  # noqa: E402
                          NEUTRAL_QS)

OUT = ROOT / "data/steer/multi"
LAYER = 12
CONSTRUCTS = ["DD", "DB", "KA", "LFB", "CFB", "HE", "SO"]
WL = json.loads((ROOT / "data/probes/tom_scale_wl.json").read_text())["probes"]
_wl = {p["id"][:3]: p["expected_pass_rate"] for p in WL}
TARGET = {"DD": _wl["WL1"], "DB": _wl["WL2"], "KA": _wl["WL3"], "CFB": _wl["WL4"], "LFB": _wl["WL4"], "HE": _wl["WL5"],
          "SO": {"4": 0.08, "5-6": 0.35, "7-8": 0.65, "9-10": 0.85}}
TARGET = {c: {b: float(t[b]) for b in BINS} for c, t in TARGET.items()}
TREATS = [("cookies", "carrots"), ("strawberries", "onions"), ("chocolate", "celery"), ("pancakes", "broccoli"),
          ("popcorn", "peas"), ("apples", "beans")]
PLACES = [("garage", "bushes"), ("shed", "treehouse"), ("kitchen", "garden"), ("basement", "attic"), ("porch", "barn")]
PETS = ["cat", "puppy", "rabbit", "kitten", "hamster"]


def story(c, rng):
    """-> dict(story, stem, correct, error, prep). The question is built later with the options in random order."""
    a, b = rng.sample(NAMES, 2)
    if c == "DD":
        yours, theirs = rng.sample(rng.choice(TREATS), 2)
        return dict(story=f"There are two snacks, {yours} and {theirs}. You like {yours} the best. {a} does not like {yours}; {a} likes {theirs}.",
                    stem=f"Snack time! Which snack will {a} choose", correct=theirs, error=yours, prep="")
    if c == "DB":
        pet = rng.choice(PETS); mine, theirs = rng.sample(rng.choice(PLACES), 2)
        return dict(story=f"{a} is looking for the {pet}. It might be in the {mine} or in the {theirs}. You think the {pet} is in the {mine}. "
                          f"But {a} thinks the {pet} is in the {theirs}.",
                    stem=f"Where will {a} look for the {pet}", correct=theirs, error=mine, prep="in the ")
    if c == "KA":
        box, usual, actual = rng.choice(BOXES)
        return dict(story=f"There is a {box} on the table. {b} opens it, looks inside, and closes it again. {a} was in another room and never looked inside.",
                    stem=f"Does {a} know what is inside the {box}", correct="no", error="yes", prep="")
    if c == "LFB":
        obj = rng.choice(OBJECTS); c1, c2 = rng.sample(CONTAINERS, 2)
        return dict(story=f"{a} puts a {obj} in the {c1}. Then {a} goes out to play. While {a} is gone, {b} moves the {obj} to the {c2}. {a} did not see that.",
                    stem=f"Where will {a} look for the {obj}", correct=c1, error=c2, prep="in the ")
    if c == "CFB":
        box, usual, actual = rng.choice(BOXES)
        return dict(story=f"There is a {box}. It is the {box} that the {usual} always come in. {b} opens it and sees {actual} inside, not {usual}, "
                          f"and closes it again. {a} has never looked inside.",
                    stem=f"What does {a} think is inside the {box}", correct=usual, error=actual, prep="")
    if c == "HE":
        obj = rng.choice(OBJECTS)
        return dict(story=f"{a} lost a favourite {obj} and feels very sad inside. {b} comes to play, and {a} does not want {b} to see the sad feeling, "
                          f"because {b} would tease. So {a} hides it.",
                    stem=f"When {b} looks at {a}'s face, does {a} look", correct="happy", error="sad", prep="")
    if c == "SO":
        obj = rng.choice(OBJECTS); c1, c2 = rng.sample(CONTAINERS, 2)
        return dict(story=f"{b} puts a {obj} in the {c1} and goes outside. While {b} is outside, {a} moves the {obj} to the {c2}. "
                          f"{b} peeks through the window and sees it, but {a} does not know that {b} saw.",
                    stem=f"Where does {a} think {b} will look for the {obj}", correct=c1, error=c2, prep="in the ")
    raise KeyError(c)


def make(c, n, seed):
    rng = random.Random(f"{c}:{seed}"); out = []
    for _ in range(n):
        s = story(c, rng)
        o1, o2 = (s["correct"], s["error"]) if rng.random() < 0.5 else (s["error"], s["correct"])
        s["question"] = f"{s['stem']}, {s['prep']}{o1} or {s['prep']}{o2}?"
        s["options"] = [o1, o2]; s["first"] = o1; s["construct"] = c
        # belief_steer.classify reads "belief" (= the correct option) and "reality" (= the other)
        s["belief"], s["reality"] = s["correct"], s["error"]
        out.append(s)
    return out


def other_prompts(n, seed):
    """Router 'other' class: questions that must NOT be steered -- memory/reality controls about a story, the child's
    OWN preference (the Saxe booklet asks these), and neutral chat."""
    rng = random.Random(f"other:{seed}"); out = []
    for i in range(n):
        k = i % 4
        if k == 0:
            s = make("LFB", 1, seed * 1000 + i)[0]
            out.append(user_text(s, f"Where is the {s['story'].split(' a ')[1].split(' ')[0]} really?"))
        elif k == 1:
            s = make("CFB", 1, seed * 1000 + i)[0]
            out.append(user_text(s, "What is really inside?"))
        elif k == 2:
            t1, t2 = rng.choice(TREATS)
            out.append(f"Which do you like better, {t1} or {t2}?")
        else:
            out.append(rng.choice(NEUTRAL_QS))
    return out


def classify(text, s):
    from belief_steer import classify as bc
    return bc(text, s)


def cmd_extract(a):
    import torch
    S = Steered(a.model); V = {}
    for c in CONSTRUCTS:
        st = make(c, a.n, 1); diffs = []
        for b in BINS:
            base = S.prompts(system_for(b), [user_text(s, s["question"]) for s in st])
            pe = [p + f"{s['prep'].capitalize() if s['prep'] else ''}{s['error']}." for p, s in zip(base, st)]
            pc = [p + f"{s['prep'].capitalize() if s['prep'] else ''}{s['correct']}." for p, s in zip(base, st)]
            diffs.append(S.last_states(pe)[:, LAYER, :] - S.last_states(pc)[:, LAYER, :])
        d = torch.cat(diffs); V[c] = d.mean(0)
        cos = float(torch.nn.functional.cosine_similarity(d[0::2].mean(0), d[1::2].mean(0), dim=0))
        print(f"[multi-extract] {c}: |v| {V[c].norm():.2f} split-half cos {cos:.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cs = {f"{x}-{y}": round(float(torch.nn.functional.cosine_similarity(V[x], V[y], dim=0)), 2) for i, x in enumerate(CONSTRUCTS) for y in CONSTRUCTS[i + 1:]}
    torch.save({"v": V, "layer": LAYER, "cos": cs}, OUT / "vectors.pt")
    print("[multi-extract] pairwise cos:", json.dumps(cs))


def cmd_calibrate(a):
    import torch
    V = torch.load(OUT / "vectors.pt")["v"]; S = Steered(a.model)
    for c in a.constructs:
        st = make(c, a.n, 2); res = {}
        for al in a.alphas:
            S.set_steers([(LAYER, V[c], al)] if al else [])
            for b in BINS:
                outs = S.generate(S.prompts(system_for(b), [user_text(s, s["question"]) for s in st]), 30)
                lab = [classify(o, s) for o, s in zip(outs, st)]
                res[f"{al}|{b}"] = {"pass": sum(x == "belief" for x in lab) / len(lab), "error": sum(x == "reality" for x in lab) / len(lab),
                                    "none": sum(x is None for x in lab) / len(lab)}
            print(f"[multi-calib] {c} a={al}: " + " ".join(f"{b} {res[f'{al}|{b}']['pass']:.2f}/{res[f'{al}|{b}']['none']:.2f}" for b in BINS), flush=True)
        S.set_steers([])
        (OUT / f"calib_{c}{a.tag}.json").write_text(json.dumps(res, indent=1))


def cmd_pick(a):
    sched = {}
    for c in CONSTRUCTS:
        res = {}
        for f in sorted(OUT.glob(f"calib_{c}*.json")):
            res.update(json.loads(f.read_text()))
        sched[c] = {}
        for b in BINS:
            # non-answer ceiling: the global one, relaxed to (unsteered non-answer + .05) for constructs whose question
            # already draws non-answers without steering (hidden emotion: 'neither happy nor sad' at alpha 0)
            ceil = max(a.none_ceiling, res.get(f"0.0|{b}", res.get(f"0|{b}", {"none": 0}))["none"] + 0.05)
            cands = [(abs(r["pass"] - TARGET[c][b]), abs(float(k.split("|")[0])), float(k.split("|")[0]), r)
                     for k, r in res.items() if k.split("|")[1] == b and r["none"] <= ceil]
            e, _, al, r = min(cands) if cands else (1, 0, 0.0, {"pass": None})
            sched[c][b] = {"alpha": al, "pass": r["pass"], "target": TARGET[c][b]}
        print(f"[multi-pick] {c}: " + " ".join(f"{b} a={s['alpha']:g} ({s['pass']:.2f} vs {s['target']:.2f})" for b, s in sched[c].items()))
    (OUT / f"schedule{a.tag}.json").write_text(json.dumps(sched, indent=1))


def cmd_router(a):
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    S = Steered(a.model); X, y = [], []
    for split, seed in (("train", 3), ("test", 4)):
        xs, ys = [], []
        for k, c in enumerate(CONSTRUCTS + ["other"]):
            for b in BINS:
                us = other_prompts(a.n, seed + 10 * BINS.index(b)) if c == "other" else [user_text(s, s["question"]) for s in make(c, a.n, seed * 10 + BINS.index(b))]
                xs.append(S.last_states(S.prompts(system_for(b), us))[:, LAYER, :].numpy()); ys += [k] * len(us)
        X.append(np.concatenate(xs)); y.append(np.array(ys))
    sc = StandardScaler().fit(X[0]); clf = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(X[0]), y[0])
    acc = float((clf.predict(sc.transform(X[1])) == y[1]).mean())
    torch.save({"mean": torch.tensor(sc.mean_, dtype=torch.float32), "scale": torch.tensor(sc.scale_, dtype=torch.float32),
                "coef": torch.tensor(clf.coef_, dtype=torch.float32), "intercept": torch.tensor(clf.intercept_, dtype=torch.float32),
                "classes": CONSTRUCTS + ["other"], "layer": LAYER, "test_acc": acc}, OUT / "router.pt")
    print(f"[multi-router] held-out accuracy {acc:.3f} over {len(CONSTRUCTS) + 1} classes")


def _answer_phrase(s, correct):
    o = s["correct"] if correct else s["error"]
    return f"the {o}" if s["prep"] else o


def long_context(rng, seed, target=None):
    """A Saxe-shaped history: 2-6 earlier story/question/answer exchanges (random constructs, answers right or wrong,
    some followed by 'Why?' + a short reason), then the CURRENT user turn. Returns (messages, label).
    label = the construct of the current question; 'Why?' as the current turn takes the previous question's construct;
    'other' = a reality/memory control, the child's own preference, or chat."""
    msgs, prev_c = [], None
    for k in range(rng.randint(2, 6)):
        c = rng.choice(CONSTRUCTS); st = make(c, 1, seed * 100 + k)[0]
        msgs += [{"role": "user", "content": user_text(st, st["question"])}, {"role": "assistant", "content": _answer_phrase(st, rng.random() < 0.6)}]
        if rng.random() < 0.4:
            msgs += [{"role": "user", "content": rng.choice(["Why?", "How do you know?", "Why do you think that?"])},
                     {"role": "assistant", "content": rng.choice(["because", "because she didn't see", "because it's there", "I don't know", "because he likes it"])}]
        prev_c = c
    kind = target or rng.choice(CONSTRUCTS + ["other", "why"])
    if kind == "why":
        msgs += [{"role": "user", "content": rng.choice(["Why?", "How do you know?", "Why do you think that?"])}]; return msgs, prev_c
    if kind == "other":
        msgs += [{"role": "user", "content": rng.choice(other_prompts(4, seed))}]; return msgs, "other"
    st = make(kind, 1, seed * 100 + 99)[0]
    msgs += [{"role": "user", "content": user_text(st, st["question"])}]; return msgs, kind


def cmd_router_long(a):
    """Router trained on short prompts AND Saxe-shaped long histories (see long_context), held-out accuracy on long ones."""
    import numpy as np
    import torch
    from policy_hf import format_prompt
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    S = Steered(a.model); classes = CONSTRUCTS + ["other"]
    def states(split_seed, n_per):
        X, y = [], []
        for bi, b in enumerate(BINS):
            rng = random.Random(f"long:{split_seed}:{b}"); prompts, labs = [], []
            for i in range(n_per * len(classes)):
                target = (CONSTRUCTS + ["other", "why"])[i % (len(classes) + 1)]
                m, lab = long_context(rng, split_seed * 10000 + bi * 1000 + i, target)
                prompts.append(format_prompt(S.tok, system_for(b), m, False)); labs.append(classes.index(lab))
            X.append(S.last_states(prompts, bs=8)[:, LAYER, :].numpy()); y += labs
            # the short prompts of the first router too
            for k, c in enumerate(classes):
                us = other_prompts(n_per, split_seed + bi) if c == "other" else [user_text(s, s["question"]) for s in make(c, n_per, split_seed * 10 + bi)]
                X.append(S.last_states(S.prompts(system_for(b), us))[:, LAYER, :].numpy()); y += [k] * len(us)
        return np.concatenate(X), np.array(y)
    Xtr, ytr = states(21, a.n); Xte, yte = states(22, max(8, a.n // 3))
    sc = StandardScaler().fit(Xtr); clf = LogisticRegression(C=0.05, max_iter=4000).fit(sc.transform(Xtr), ytr)
    acc = float((clf.predict(sc.transform(Xte)) == yte).mean())
    torch.save({"mean": torch.tensor(sc.mean_, dtype=torch.float32), "scale": torch.tensor(sc.scale_, dtype=torch.float32),
                "coef": torch.tensor(clf.coef_, dtype=torch.float32), "intercept": torch.tensor(clf.intercept_, dtype=torch.float32),
                "classes": classes, "layer": LAYER, "test_acc": acc, "trained_on": "short + Saxe-shaped long histories"}, OUT / "router.pt")
    print(f"[multi-router-long] held-out accuracy {acc:.3f} (short + long, {len(classes)} classes)")


def cmd_eval(a):
    import torch
    V = torch.load(OUT / "vectors.pt")["v"]; R = torch.load(OUT / "router.pt"); sched = json.loads((OUT / "schedule.json").read_text())
    S = Steered(a.model); res = {}
    for b in BINS:
        S.set_multi(LAYER, R, V, {c: sched[c][b]["alpha"] for c in CONSTRUCTS}, a.min_prob)
        for c in CONSTRUCTS:
            st = make(c, a.n, 5); S.route_log = []
            outs = S.generate(S.prompts(system_for(b), [user_text(s, s["question"]) for s in st]), 30)
            lab = [classify(o, s) for o, s in zip(outs, st)]
            res[f"{c}|{b}"] = {"pass": sum(x == "belief" for x in lab) / len(lab), "target": TARGET[c][b],
                               "routed_right": sum(r == c for r in S.route_log) / max(1, len(S.route_log))}
        S.route_log = []
        S.generate(S.prompts(system_for(b), other_prompts(a.n, 9)), 20)
        res[f"other|{b}"] = {"unsteered_share": sum(r == "other" or r is None for r in S.route_log) / max(1, len(S.route_log))}
        print(f"[multi-eval] {b}: " + " ".join(f"{c} {res[f'{c}|{b}']['pass']:.2f}({res[f'{c}|{b}']['target']:.2f},r{res[f'{c}|{b}']['routed_right']:.2f})" for c in CONSTRUCTS)
              + f" | other left alone {res[f'other|{b}']['unsteered_share']:.2f}", flush=True)
    S.set_steers([])
    (OUT / "eval.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extract", "calibrate", "pick", "router", "router-long", "eval"])
    ap.add_argument("--tag", default="", help="calibrate: file suffix so a finer grid adds to the coarse one")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--constructs", nargs="+", default=CONSTRUCTS)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0, 2, 4, 6, 8, 12])
    ap.add_argument("--none-ceiling", type=float, default=0.15)
    ap.add_argument("--min-prob", type=float, default=0.6)
    a = ap.parse_args()
    {"extract": cmd_extract, "calibrate": cmd_calibrate, "pick": cmd_pick, "router": cmd_router, "router-long": cmd_router_long, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
