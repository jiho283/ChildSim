#!/usr/bin/env python3
"""Human evaluation, step 2: rating items from the re-generated windows (build_slots.py) + a private answer key.

  task 1  (part 1) context (the window's real history, up to the last 6 turns) + two candidate next turns: the real child's
          and the simulator's, order randomized. The rater is told the child's age.      "Which reply is the real child's?"
  task 2  (part 2) the window's span with its four child turns (from the real child or from the simulator, re-generated
          turn by turn from the real history) and the real adult turns between them.     "Is this child 4-6 or 7-10?"
          The adult turns are identical for every source, so they cue age equally for real and simulated children.
  task 4  (additional part) the child's first 10 utterances of two free conversations continued from the same opening at
          two requested ages, adult turns omitted, in the A/B order the LLM age judge saw (age_judge.py chatpairs; the
          order is recovered from its cache). Shown as generated.                          "Which child is older?"
  task 5  (part 3) a ToM-test story passage, a choice question and its why-question, the simulator's answers at two
          requested ages (rep against rep): 4 vs 9-10, 5-6 vs 9-10 and 4 vs 5-6.           "Which child is older?"
Real and simulated text in tasks 1-2 is normalized the same way (lowercase, CHAT codes removed, punctuation dropped except
apostrophes, one utterance per line); polish_items.py then adds capitals and punctuation to every line alike.
Traces are never shown. Each item carries an opaque `g` tag (its window / opening / story passage) so a rater sees each
piece of content at most once, and an opaque `cell` tag (a hash of simulator x age, or "check") for even sampling per
condition. Attention checks are instructed-response items (the question line names the button to press). A pair whose two
sides are the same words is dropped. The key (which side is real or older, source, age) goes to key.json, never into the page.
Random streams: seed 0 for the task-1 sides, seed 5 for task 5; the item lists are in id order (ids are hashes).

  python scripts/human_eval/build_items.py   -> data/human_eval/items.json (page data)  +  data/human_eval/key.json
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HE = ROOT / "data/human_eval"
BINS = ["4", "5-6", "7-8", "9-10"]
AGE_TXT = {"4": "4 years old", "5-6": "5 or 6 years old", "7-8": "7 or 8 years old", "9-10": "9 or 10 years old"}
BLOCK = {"4": "4-6", "5-6": "4-6", "7-8": "7-10", "9-10": "7-10"}
# simulator -> its re-generated window turns (one replay file per age): trace-only steering of run 1 at 4 and 5-6
# (schedule_lc27b_at4ownTP_wl78), unsteered at 7-8 and 9-10
ARMS = {"27b_ownT": "data/generated/eng/steer/he_27b_ownT_c{b}/replay_{b}.jsonl"}
TASK1_BINS = ["4", "7-8", "9-10"]
AGE_ARM = "27b_ownT78"            # task 4: freechat/agechat_27b_ownT78, the same simulator
# Attention checks: an ordinary-looking item (real text, or the unrated unsteered model for task 4) whose question line says
# which button to press. `check` names the button (page_template T keys); the key stores that choice as the expected answer.
CHECK_ARM = "27b_un"
# task 5: the ToM-test answers of the same simulator. One unit = a story passage, a choice question and its why-question; two
# requested ages answer it, rep r against rep r. Units are fixed by construct (false belief: location, expectation; moral
# judgement under false and true belief). 4 vs 9-10 and 4 vs 5-6 come from booklet B2 (the only one given at 4), 5-6 vs 9-10
# from B1. 4 vs 5-6 reuses the B2 units of 4 vs 9-10, so a rater may meet a passage twice, once per cell; each side carries
# `u` tags (story, question, age, rep) and the plan never gives one rater the same generated answer twice.
SAXE_RUN = "data/generated/eng/saxe/HE_BALT_27b_at4own"   # trace-only run 1 at 4 and 5-6 + the unsteered run at 9-10
SAXE_ARM = "27b_ownT"
SAXE_PAIRS = {("4", "9-10"): "B2", ("5-6", "9-10"): "B1", ("4", "5-6"): "B2"}
# (story, group = one story passage, a rater sees each at most once; narration steps before q1; q1; narration between; q2)
SAXE_UNITS = [
    ("B2_snacks", "diana", [21], 22, [23], 24), ("B2_snacks", "allie", [28], 29, [30], 31),
    ("B2_snacks", "allie", [28, 30, 32], 34, [], 35), ("B2_snacks", "luke", [39], 41, [], 42),
    ("B2_snacks", "melanie", [73, 75, 78], 80, [], 81),
    ("B1_books", "madison", [17], 18, [19], 20), ("B1_books", "ethan", [24], 25, [26], 27),
    ("B1_books", "ethan", [24, 26, 28], 30, [], 31), ("B1_books", "william", [35], 36, [], 37),
    ("B1_park", "hide", [9], 11, [12], 13), ("B1_park", "cookie", [15], 16, [], 17), ("B1_park", "cookie", [15, 18], 20, [], 21),
    ("B1_park", "bottle", [29], 30, [], 31), ("B1_park", "truck", [42], 43, [], 44),
]


def norm(text: str) -> list[str]:
    out = []
    for u in re.split(r"\n+|(?<=[.!?])\s+", text):
        u = u.lower().replace("\u2019", "'").replace("\u2018", "'")   # curly apostrophes (GPT writes I\u2019m) -> ' or they become "i m"
        u = re.sub(r"\[[^\]]*\]|<|>|\+[./!?\"^<,+]*|\b(xxx|yyy|www)\b|@\w+", " ", u)
        u = re.sub(r"&[-+=~]?", "", u)
        u = re.sub(r"[^a-z0-9' ]+", " ", u)
        u = re.sub(r"\s+", " ", u).strip()
        if u:
            out.append(u)
    return out or ["..."]


def load(path: str, b: str) -> dict:
    p = ROOT / path.format(b=b)
    per = {}
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line); per.setdefault(r["slot_id"], []).append(r["utterance"])
    return {k: "\n".join(v) for k, v in per.items()}


def iid(*parts) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


def conv_pairs():
    """Task 4: the LLM age judge's own conversation pairs, in the A/B order it saw (recovered from its prompt cache)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import age_judge as AJ
    cache = {}
    for line in (AJ.OUT / "cache_gemini.jsonl").read_text().splitlines():
        r = json.loads(line); cache[r["k"]] = r["o"]
    seen = lambda p: cache.get(hashlib.sha1(p.encode()).hexdigest())  # noqa: E731
    fmt = lambda us: "\n".join(f"- {u}" for u in us)  # noqa: E731
    conv = {}
    for line in (ROOT / f"data/generated/eng/freechat/agechat_{AGE_ARM}/convs.jsonl").read_text().splitlines():
        c = json.loads(line)
        conv.setdefault(c["slot_id"], {})[c["bin"]] = [u for t in c["turns"][c["start"]:] if t["role"] == "child" for u in AJ.utts(t["text"])][:10]
    t4, key = [], {}
    for i, y in enumerate(BINS):
        for o in BINS[i + 1:]:
            for sid, by in sorted(conv.items()):
                if y not in by or o not in by:
                    continue
                for x, z in ((y, o), (o, y)):          # A = x, B = z
                    if seen(AJ.P_CPAIR.format(a=fmt(by[x]), b=fmt(by[z]))) is not None:
                        break
                else:
                    continue
                i4 = iid("t4", "27b_ownT", sid, y, o)
                t4.append({"id": i4, "cell": iid("c4", "27b_ownT", y, o), "g": iid("g", sid), "A": by[x], "B": by[z]})
                key[i4] = {"task": 4, "source": "27b_ownT", "pair": f"{y}|{o}", "older": "A" if BINS.index(x) > BINS.index(z) else "B", "slot": sid}
    # two instructed checks from the unrated unsteered model
    cs = [json.loads(l) for l in (ROOT / f"data/generated/eng/freechat/agechat_{CHECK_ARM}/convs.jsonl").read_text().splitlines()]
    for k, (want, btn) in enumerate((("A", "pickOA"), ("B", "pickOB"))):
        def pick(b):
            c = [c for c in cs if c["bin"] == b][k]
            return [u for t in c["turns"][c["start"]:] if t["role"] == "child" for u in AJ.utts(t["text"])][:10]
        i = iid("attn4", str(k))
        t4.append({"id": i, "cell": "check", "check": btn, "g": iid("g", "attn", "4", str(k)), "A": pick("4"), "B": pick("9-10")})
        key[i] = {"task": 4, "source": "attention", "older": want}
    return t4, key


def saxe_pairs(rng):
    """Task 5: a Saxe story passage + two questions, the simulator's answers at two requested ages -> "Which child is older?".
    The key keeps each side's Saxe score per question (tom), so pairs where only one child failed can be read apart."""
    book = json.loads((ROOT / "data/probes/saxe_booklet.json").read_text())
    steps = {s["id"]: s["steps"] for b in book["booklets"] for s in b["stories"]}
    ans = {}
    for line in (ROOT / SAXE_RUN / "scored_llm-gemini.jsonl").read_text().splitlines():
        r = json.loads(line); ans[(r["story"], r["target_bin"], r["rep"], r["qid"])] = r

    def text(st):
        s = st["text"]
        if st.get("options"):
            s = s.replace("{optA}", st["options"][0]).replace("{optB}", st["options"][1])
        assert "{" not in s, s                           # no preference- or grade-dependent text (grade would name the age)
        return s
    # exclamation marks -> full stops: the simulator writes "!" mostly at young ages, a typographic cue rather than theory of
    # mind; the words stay as generated
    calm = lambda a: re.sub(r"\.?\s*!+", ".", re.sub(r"\?!+", "?", a.strip()))     # "?!" -> "?", "!"/".!" -> "."
    t5, key = [], {}
    for (y, o), bk in SAXE_PAIRS.items():
        for story, grp, pre, q1, mid, q2 in SAXE_UNITS:
            if not story.startswith(bk):
                continue
            S = steps[story]
            for rep in range(8):
                got = {b: [ans.get((story, b, rep, S[q]["qid"])) for q in (q1, q2)] for b in (y, o)}
                if not all(r and r["response"].strip() for b in got for r in got[b]):
                    continue
                x, z = (y, o) if rng.random() < .5 else (o, y)          # A = x, B = z
                i = iid("t5", story, S[q2]["qid"], y, o, str(rep))
                g = iid("g", story, grp) if (y, o) != ("4", "5-6") else iid("g", story, grp, "4|5-6")
                t5.append({"id": i, "cell": iid("c5", SAXE_ARM, y, o), "g": g, "u": [iid("u", story, str(q1), b, str(rep)) for b in (y, o)],
                           "story": [text(S[j]) for j in pre], "q1": text(S[q1]), "mid": [text(S[j]) for j in mid], "q2": text(S[q2]),
                           "A": [calm(r["response"]) for r in got[x]], "B": [calm(r["response"]) for r in got[z]]})
                key[i] = {"task": 5, "source": SAXE_ARM, "pair": f"{y}|{o}", "older": "A" if BINS.index(x) > BINS.index(z) else "B",
                          "unit": f"{story}:{S[q2]['qid']}", "concept": S[q2]["concept"], "rep": rep,
                          "tom": {"A": [r["score"] for r in got[x]], "B": [r["score"] for r in got[z]]}}
    return t5, key


def main():
    rng = random.Random(0)
    slots = json.loads((HE / "slots.json").read_text())["eng"]
    windows = json.loads((HE / "windows.json").read_text())
    gold = {s["slot_id"]: s for b in BINS for s in slots[b]}
    gen = {a: {} for a in ARMS}
    for a, path in ARMS.items():
        for b in BINS:
            gen[a].update(load(path, b))
    t1, t2, key, missing = [], [], {}, {}
    role = {"adult": "Adult", "child": "Child", "peer": "Other child"}
    for w, info in windows.items():
        b, ps = info["bin"], info["pseudo"]
        final = gold[ps[-1]]
        real_turns = [norm(gold[p]["gold"]) for p in ps]
        # task 2 span: from the turn before the window's first child turn to its last child turn; the adult turns are the
        # real ones, the child turns come from the source being rated
        fc = final["context"]
        cidx = [i for i in [j for j, t in enumerate(fc) if t["role"] == "child"][-3:] if i >= 1]
        start = max(0, cidx[0] - 1) if cidx else max(0, len(fc) - 1)
        # task 1 context = exactly the span the clarity screen judged (build_slots.excerpt), never a shorter cut of it
        ctx = [{"who": role.get(t["role"], "Adult"), "lines": norm(t["text"])} for t in fc[min(max(0, len(fc) - 6), start):]]

        def span(child_lines):
            out, n = [], 0
            for j in range(start, len(fc)):
                if j in cidx:
                    out.append({"who": "Child", "lines": child_lines[n]}); n += 1
                else:
                    out.append({"who": role.get(fc[j]["role"], "Adult"), "lines": norm(fc[j]["text"])})
            out.append({"who": "Child", "lines": child_lines[n]})
            return out
        i = iid("t2", w, "real")
        t2.append({"id": i, "cell": iid("c2", "real", b), "g": iid("g", w), "turns": span(real_turns)}); key[i] = {"task": 2, "source": "real", "bin": b, "block": BLOCK[b], "window": w}
        for a in ARMS:
            if not all(p in gen[a] for p in ps):
                missing[a] = missing.get(a, 0) + 1
                continue
            i = iid("t2", w, a)
            t2.append({"id": i, "cell": iid("c2", a, b), "g": iid("g", w), "turns": span([norm(gen[a][p]) for p in ps])})
            key[i] = {"task": 2, "source": a, "bin": b, "block": BLOCK[b], "window": w}
            if b in TASK1_BINS:
                real_first = rng.random() < .5
                A, B = (real_turns[-1], norm(gen[a][ps[-1]])) if real_first else (norm(gen[a][ps[-1]]), real_turns[-1])
                i = iid("t1", w, a)
                t1.append({"id": i, "cell": iid("c1", a, b), "g": iid("g", w), "age": AGE_TXT[b], "context": ctx, "A": A, "B": B})
                key[i] = {"task": 1, "source": a, "bin": b, "real": "A" if real_first else "B", "window": w}
    w56 = [x for x, v in windows.items() if v["bin"] == "5-6"]  # instructed checks on real 5-6 talk (5-6 has no task-1 pairs)
    for k, (want, btn) in enumerate((("A", "pickA"), ("B", "pickB"))):
        fin, other = gold[windows[w56[k]]["pseudo"][-1]], gold[windows[w56[k + 2]]["pseudo"][-1]]
        ctx = [{"who": role.get(t["role"], "Adult"), "lines": norm(t["text"])} for t in fin["context"][-6:]]
        A, B = (norm(fin["gold"]), norm(other["gold"])) if want == "A" else (norm(other["gold"]), norm(fin["gold"]))
        i = iid("attn1", str(k)); t1.append({"id": i, "cell": "check", "check": btn, "g": iid("g", w56[k]), "age": AGE_TXT["5-6"], "context": ctx, "A": A, "B": B})
        key[i] = {"task": 1, "source": "attention", "bin": "5-6", "real": want}
    for k, (want, btn) in enumerate((("7-10", "old"), ("4-6", "young"))):
        fin = gold[windows[w56[k + 4]]["pseudo"][-1]]
        turns = [{"who": role.get(t["role"], "Adult"), "lines": norm(t["text"])} for t in fin["context"][-6:]] + [{"who": "Child", "lines": norm(fin["gold"])}]
        i = iid("attn2", str(k)); t2.append({"id": i, "cell": "check", "check": btn, "g": iid("g", w56[k + 4]), "turns": turns})
        key[i] = {"task": 2, "source": "attention", "block": want}
    t4, k4 = conv_pairs()
    key.update(k4)
    r5 = random.Random(5)
    t5, k5 = saxe_pairs(r5)
    key.update(k5)
    # a pair whose two sides are the same words (the simulator said exactly what the real child said, or both requested ages
    # gave one answer) cannot be answered -- dropped
    words = lambda side: re.sub(r"[^a-z' ]", " ", " ".join(side).lower()).split()  # noqa: E731
    same = {it["id"] for t in (t1, t4, t5) for it in t if it["cell"] != "check" and words(it["A"]) == words(it["B"])}
    t1, t2, t4, t5 = (sorted((it for it in t if it["id"] not in same), key=lambda it: it["id"]) for t in (t1, t2, t4, t5))
    for i in same:
        del key[i]
    HE.mkdir(parents=True, exist_ok=True)
    (HE / "items.json").write_text(json.dumps({"task1": t1, "task2": t2, "task4": t4, "task5": t5}, ensure_ascii=False))
    (HE / "key.json").write_text(json.dumps(key, indent=1))
    print(f"task 1: {len(t1)} pairs | task 2: {len(t2)} excerpts | task 4: {len(t4)} conversation pairs "
          f"| task 5: {len(t5)} ToM story pairs | missing windows per arm: {missing or 'none'} | dropped (both sides the same): {len(same)}")


if __name__ == "__main__":
    main()
