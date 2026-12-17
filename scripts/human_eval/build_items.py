#!/usr/bin/env python3
"""Human evaluation, step 2: rating items from the re-generated windows (build_slots.py) + a private answer key.

  task 1  context (the window's real history, last 6 turns) + two candidate next turns: the real child's and one
          simulator's, order randomized. The rater is told the child's age.        "Which reply is the real child's?"
  task 2  the window's span with its four child turns (from the real child or from one simulator, re-generated turn by turn
          from the real history) and the real adult turns between them.                "Is this child 4-6 or 7-10?"
          The adult turns are identical for every source, so they cue age equally for real and simulated children; the
          comparison is the simulator's 7-10 share against the real children's at the same age.
Both sides are normalized the same way, or raters would spot CHILDES transcription instead of children: lowercase, CHAT
codes removed (xxx/yyy/www, &-um -> um, +..., [...]), punctuation dropped except apostrophes, one utterance per line.
  task 3  the LLM age-judge test 1 pairs (age_judge.py questions): one open question, the simulator's answers at two
          requested ages, "Which child is older?"  -- every bin pair, not only 4 vs 7-10 (user 2026-10-23)
  task 4  the LLM age-judge test 2 pairs (age_judge.py chatpairs): the child's first 10 utterances of two free
          conversations continued from the same start at two requested ages, parent turns omitted. "Which child is older?"
          Tasks 3-4 reuse the LLM judge's exact pairs in the exact A/B order it saw, and the key records the LLM's answer
          per item, so humans and the LLM can be compared item by item. Their text is shown as generated (both sides are
          simulator output, so no style difference to normalize away).
  task 5  ToM stories (user 2026-11-07): a Saxe booklet passage, a choice question and its why-question, the simulator's
          answers at two requested ages (its pre-registered Saxe run, rep against rep). "Which child is older?" -- 4 vs 9-10
          and 5-6 vs 9-10. Real children's answers do not exist as text (the norms are pass rates), so this is a contrast
          between two simulated ages, like tasks 3-4. The LLM's answer is filled into the key by llm_rate.py.
Traces are never shown. Each item carries an opaque `g` tag (its window / question / conversation opening) so the page shows one rater each piece of
content at most once -- the same window under two simulators would reveal the real reply, which is the one they share --
and an opaque `cell` tag (a hash of simulator x age, or "check") so the page can
sample every condition evenly per rater without the page source naming the condition. Attention checks: task 1 pairs whose 'simulated' reply is an assistant answer; task 2 excerpts
of plain adult talk (expected: 7-10). The key (which side is real, arm, bin) goes to key.json, never into the page.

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
# simulator -> where its re-generated window turns are (one replay file per age bin)
# user 2026-10-23: only the best 27B and 9B simulators; the SFT and prompted-GPT arms were dropped. The 9B arm is its own direction
# (both phases), the same setting tasks 3-4 use, so all four tasks rate one 9B simulator
# 2026-11-07 (user): regenerated with the paper's headline simulator only -- the 27B voice model with its own reality direction on
# both phases (schedule lc27b_at4ownP_, the BALR_27b_at4own setting). The 10-23 material (9b_own + voice27b_trace) is kept in
# data/human_eval/v1_1023/.
# 2026-11-11 (user, before any human answer): regenerated again with the short paper's headline simulator -- the same model with
# its own reality direction in the reasoning trace only, schedule lc27b_at4ownTP_wl78 (α 16.35 / 11.69 / 0 / 0; chain_he27_trace.sh).
# 7-8 and 9-10 run at α 0, so their windows are the unsteered draw. The 11-08 both-phase material is kept in data/human_eval/v6_1111_pre_trace/.
ARMS = {"27b_ownT": "data/generated/eng/steer/he_27b_ownT_c{b}/replay_{b}.jsonl"}
TASK1_BINS = ["4", "7-8", "9-10"]
# tasks 3-4: the arm the LLM age judge saw -- the same simulator as tasks 1-2
AGE_ARMS = {"27b_ownT": "27b_ownT78"}       # ageq_/agechat_27b_ownT78: 4, 5-6 from the 10-22 trace-only runs (same α), 7-8, 9-10 unsteered
N_Q = 20                                                 # task 3 pairs per (arm, bin pair); task 4 uses all 20 conversations
# the headline pair (user 2026-10-23: 4 vs 9-10 is the representative contrast) gets twice the items, and raters see twice
# as many of them (`per` on the item; the page reads it per cell), so each item is still rated as often as any other
HEADLINE = ("4", "9-10"); N_Q_HEAD, PER_HEAD = 40, 4
# Attention checks (2026-10-23, user): INSTRUCTED-response items -- an ordinary-looking item (real text, or an unrated
# unsteered 27B arm for tasks 3-4) whose question line says which button to press. They plant no idea of what a simulated
# reply looks like (the earlier assistant-style replies did) and they are the kind Prolific accepts as grounds for rejection.
# `check` names the button (page_template T keys); the key stores that choice as the expected answer.
CHECK_ARM = "27b_un"
# task 5 (user 2026-11-07: ToM content in the age-guessing parts) -- the Saxe booklet answers of the same headline simulator
# (BALR_27b_at4own, pre-registered, already run; nothing is re-generated or selected). One unit = a story passage, a choice
# question and its why-question; two requested ages answer it, rep r against rep r (no picking among draws). Units are fixed
# here by construct (false belief: location, expectation; moral judgement under false and true belief), never by result.
# 4 vs 9-10 comes from booklet B2 (the only one given at 4), 5-6 vs 9-10 from B1, so the two cells never compete for one story.
SAXE_RUN = "data/generated/eng/saxe/HE_BALT_27b_at4own"   # trace-only BALT_27b_at4own at 4 and 5-6 + the α 0 run at 9-10
SAXE_ARM = "27b_ownT"
SAXE_PAIRS = {("4", "9-10"): "B2", ("5-6", "9-10"): "B1", ("4", "5-6"): "B2"}
# 4 vs 5-6 (2026-11-11, user, before any human answer): the two steered ages against each other -- does the difference in
# steering strength read as an age difference? The 4-year-old version of B2 is shorter, and its only false-belief units that the
# 5-6 version also has are the B2 units above, which 4 vs 9-10 already uses. So this cell reuses them, and a rater may meet a
# passage twice, once per cell (user: allowed for this cell only). Each side carries `u` tags (story, question, age, rep): the
# plan never gives one rater the same generated answer twice, so the 4-year-old reply a rater saw against 9-10 is not shown again.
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


def age_pairs(rng):
    """Tasks 3-4: the LLM judge's own pairs. Its A/B order was drawn from a shared RNG across all its arms, so each pair's order
    is recovered from its prompt cache: whichever order is cached is the one it saw (and its answer comes with it)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import age_judge as AJ
    cache = {}
    for line in (AJ.OUT / "cache_gemini.jsonl").read_text().splitlines():
        r = json.loads(line); cache[r["k"]] = r["o"]
    seen = lambda p: cache.get(hashlib.sha1(p.encode()).hexdigest())
    qs = {s["slot_id"]: s for s in json.loads((ROOT / "data/probes/age_questions.json").read_text())["eng"]["Q"]}
    t3, t4, key = [], [], {}
    for arm, lab in AGE_ARMS.items():
        R = {}
        for b in BINS:
            p = ROOT / f"data/generated/eng/steer/ageq_{lab}/replay_{b}.jsonl"
            per = {}
            for line in p.read_text().splitlines():
                r = json.loads(line); per.setdefault(r["slot_id"], []).append(r["utterance"])
            for sid, us in per.items():
                R.setdefault(sid, {})[b] = " ".join(us)
        conv = {}
        for line in (ROOT / f"data/generated/eng/freechat/agechat_{lab}/convs.jsonl").read_text().splitlines():
            c = json.loads(line)
            conv.setdefault(c["slot_id"], {})[c["bin"]] = [u for t in c["turns"][c["start"]:] if t["role"] == "child" for u in AJ.utts(t["text"])][:10]
        fmt = lambda us: "\n".join(f"- {u}" for u in us)
        for i, y in enumerate(BINS):
            for o in BINS[i + 1:]:
                sids = sorted(x for x in R if len(R[x]) == 4)
                rng.shuffle(sids)
                got = 0
                for sid in sids:
                    for x, z in ((y, o), (o, y)):          # A = x, B = z
                        out = seen(AJ.P_QPAIR.format(q=qs[sid]["question"], a=R[sid][x], b=R[sid][z]))
                        if out is not None:
                            break
                    if out is None:
                        continue
                    i3 = iid("t3", arm, sid, y, o)
                    t3.append({"id": i3, "cell": iid("c3", arm, y, o), "g": iid("g", qs[sid]["question"]), **({"per": PER_HEAD} if (y, o) == HEADLINE else {}), "question": qs[sid]["question"],
                               "A": [u for u in R[sid][x].split("\n") if u.strip()], "B": [u for u in R[sid][z].split("\n") if u.strip()]})
                    m = re.search(r"\b([AB])\b", out.upper())
                    key[i3] = {"task": 3, "source": arm, "pair": f"{y}|{o}", "older": "A" if BINS.index(x) > BINS.index(z) else "B",
                               "llm": m.group(1) if m else None, "slot": sid, "category": qs[sid]["category"]}
                    got += 1
                    if got == (N_Q_HEAD if (y, o) == HEADLINE else N_Q):
                        break
                for sid, by in sorted(conv.items()):
                    if y not in by or o not in by:
                        continue
                    for x, z in ((y, o), (o, y)):
                        out = seen(AJ.P_CPAIR.format(a=fmt(by[x]), b=fmt(by[z])))
                        if out is not None:
                            break
                    if out is None:
                        continue
                    i4 = iid("t4", arm, sid, y, o)
                    t4.append({"id": i4, "cell": iid("c4", arm, y, o), "g": iid("g", sid), "A": by[x], "B": by[z]})
                    m = re.search(r"\b([AB])\b", out.upper())
                    key[i4] = {"task": 4, "source": arm, "pair": f"{y}|{o}", "older": "A" if BINS.index(x) > BINS.index(z) else "B",
                               "llm": m.group(1) if m else None, "slot": sid}
    # two instructed checks per task from the unrated unsteered arm. Their g is their own (2026-11-08): sharing the question's /
    # opening's tag kept every real item on that content from ever being shown (3 + 12 items), and here nothing leaks -- the
    # check's answers come from an arm no item is about. Tasks 1-2 checks keep the window tag: there the text IS the real reply.
    for task, src in ((3, "ageq"), (4, "agechat")):
        for k, (want, btn) in enumerate((("A", "pickOA"), ("B", "pickOB"))):
            i = iid(f"attn{task}", str(k))
            if task == 3:
                R = {}
                for b in ("4", "9-10"):
                    for line in (ROOT / f"data/generated/eng/steer/ageq_{CHECK_ARM}/replay_{b}.jsonl").read_text().splitlines():
                        r = json.loads(line); R.setdefault(r["slot_id"], {}).setdefault(b, []).append(r["utterance"])
                sid = sorted(x for x in R if len(R[x]) == 2)[k]
                t3.append({"id": i, "cell": "check", "check": btn, "g": iid("g", "attn", str(task), str(k)), "question": qs[sid]["question"], "A": R[sid]["4"], "B": R[sid]["9-10"]})
            else:
                cs = [json.loads(l) for l in (ROOT / f"data/generated/eng/freechat/agechat_{CHECK_ARM}/convs.jsonl").read_text().splitlines()]
                pick = lambda b: [u for t in [c for c in cs if c["bin"] == b][k]["turns"][[c for c in cs if c["bin"] == b][k]["start"]:]
                                  if t["role"] == "child" for u in AJ.utts(t["text"])][:10]
                t4.append({"id": i, "cell": "check", "check": btn, "g": iid("g", "attn", str(task), str(k)),
                           "A": pick("4"), "B": pick("9-10")})
            key[i] = {"task": task, "source": "attention", "older": want}
    return t3, t4, key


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
    # exclamation marks -> full stops (user 2026-11-08): the simulator writes "!" mostly at young ages (5-6: 10% of answers,
    # 9-10: 1%), a typographic cue rather than theory of mind; the words stay as generated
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
                          "llm": None, "unit": f"{story}:{S[q2]['qid']}", "concept": S[q2]["concept"], "rep": rep,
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
        # task 2 span (user 2026-10-23: show the parent's side too): from the turn before the window's first child turn to
        # its last child turn; the adult turns are the real ones, the child turns come from the source being rated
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
    t3, t4, k34 = age_pairs(rng)
    key.update(k34)
    rng.shuffle(t1); rng.shuffle(t2); rng.shuffle(t3); rng.shuffle(t4)
    r5 = random.Random(5)                                # its own stream: tasks 1-4 stay exactly as they were built before task 5
    t5, k5 = saxe_pairs(r5)
    key.update(k5); r5.shuffle(t5)
    # a pair whose two sides are the same words (the simulator said exactly what the real child said, or both requested ages
    # gave one answer) cannot be answered -- dropped by that rule alone (2026-11-08, user: 3 items: task 1 x2, task 3 x1)
    words = lambda side: re.sub(r"[^a-z' ]", " ", " ".join(side).lower()).split()
    same = {it["id"] for t in (t1, t3, t4, t5) for it in t if it["cell"] != "check" and words(it["A"]) == words(it["B"])}
    t1, t3, t4, t5 = ([it for it in t if it["id"] not in same] for t in (t1, t3, t4, t5))
    for i in same:
        del key[i]
    # task 3 is left out of the study (2026-11-08, user, before any human answer): parts 3-5 all ask "which simulated child is
    # older?", and task 3 (one question, one answer) measured what task 4 (speech form, 10 utterances) and task 5 (a ToM
    # question and its answer) already measure. Still built above, so the random streams of the other tasks are unchanged.
    for it in t3:
        key.pop(it["id"], None)
    t3 = []
    (HE / "items.json").write_text(json.dumps({"task1": t1, "task2": t2, "task4": t4, "task5": t5}, ensure_ascii=False))
    (HE / "key.json").write_text(json.dumps(key, indent=1))
    print(f"task 1: {len(t1)} pairs | task 2: {len(t2)} excerpts | task 3: {len(t3)} question pairs | task 4: {len(t4)} conversation pairs "
          f"| task 5: {len(t5)} ToM story pairs | missing windows per arm: {missing or 'none'} | dropped (both sides the same): {len(same)}")


if __name__ == "__main__":
    main()
