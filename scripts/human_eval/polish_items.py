#!/usr/bin/env python3
"""Human evaluation, step 2b: restore capitalization + punctuation and add a context-aware literal Korean translation.

build_items.py strips every line to lowercase words (CHILDES has no punctuation in the merged turns, a simulator writes
full punctuation -- left alone, raters would spot transcription style instead of children). Here the SAME prompt then
restores capitals and punctuation for every line of an item, real and simulated alike, in one call per item: the two task-1
candidates are punctuated in the same call, next to the same context. The words may not change -- each restored line must
normalize back to its input (build_items.norm), or the line gets a fixed minimal touch (capital, I, full stop -- plain()) and is counted.
The Korean line is a literal translation read in the context of the excerpt (who speaks to whom, what "this"/"it" points
to), still keeping fragments, errors, repetitions and fillers as they are. It is shown under the English in the Korean UI
only; answers record the UI language, so raters who saw it can be analysed apart.

  GEMINI_ROUTE=gateway python scripts/human_eval/polish_items.py   -> rewrites data/human_eval/items.json in place
                                                                    (lines punctuated; parallel `ko` arrays; cache polish_cache.json)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/human_eval"))
from build_items import norm  # noqa: E402

HE = ROOT / "data/human_eval"
SYS = ("You prepare transcribed conversations between young children and adults for a reading study. Every line arrives in "
       "lowercase with no punctuation. For each numbered line return two things.\n"
       "en: the SAME words in the SAME order, only with capitalization (sentence starts, I, names, places, holidays) and "
       "punctuation (. , ? !) added as a careful transcriber would, judging questions and sentence breaks from the "
       "conversation. Never add, drop, change, merge or reorder a word, never fix grammar, keep apostrophes as given.\n"
       "ko: a literal translation into spoken Korean, read in context: use the conversation to get who is speaking to whom and "
       "what 'this', 'it', 'that one' refer to, and use plain banmal (adult to child and child to adult alike). Keep the speech "
       "exactly as incomplete, ungrammatical, repetitive or odd as the English (false starts, missing or wrong words, fillers "
       "um/uh -> 음/어, made-up words kept as sound); never smooth it, never add explanations; keep names as they are.\n"
       "Lines marked 'Reply A' and 'Reply B' are two alternative next turns for the same moment: treat each on its own, "
       "against the conversation before them, the same way. Lines marked 'Child A' and 'Child B' come from two different "
       "children (answering the same question, or each in their own conversation); if they already have punctuation, return "
       "them unchanged in en.\n"
       'Reply with JSON only: {"lines": [{"en": "...", "ko": "..."}, ...]} -- one entry per input line, same order.')
WHO_KO = {"Adult": "Adult", "Child": "Child", "Other child": "Other child"}


def segments(it, task):
    """[(label, list-of-lines, setter)] in display order."""
    segs = []
    if task == 5:                                        # a Saxe story read aloud + the simulator's answers: translated only
        segs.append(("Adult (reads a story)", it["story"], lambda en, ko: it.update(story_ko=ko)))
        segs.append(("Adult (question 1)", [it["q1"]], lambda en, ko: it.update(q1_ko=ko[0])))
        segs.append(("Adult (story, then question 2)", it["mid"] + [it["q2"]], lambda en, ko: it.update(mid_ko=ko[:-1], q2_ko=ko[-1])))
        for k in ("A", "B"):
            segs.append((f"Child {k} (a different child; answers to questions 1 and 2)", it[k], lambda en, ko, k=k: it.update({f"{k}_ko": ko})))
        return segs
    if task in (3, 4):                                   # simulator text on both sides: shown as generated, translated only
        if task == 3:
            segs.append(("Adult (question)", [it["question"]], lambda en, ko: it.update(question_ko=ko[0])))
        for k in ("A", "B"):
            segs.append((f"Child {k} (a different child)", it[k], lambda en, ko, k=k: it.update({f"{k}_ko": ko})))
        return segs
    turns = it["context"] if task == 1 else it["turns"]
    for t in turns:
        segs.append((t["who"], t["lines"], lambda en, ko, t=t: t.update(lines=en, ko=ko)))
    if task == 1:
        for k in ("A", "B"):
            segs.append((f"Child -- Reply {k}", it[k], lambda en, ko, k=k: it.update({k: en, f"{k}_ko": ko})))
    return segs


def words(x: str) -> str:
    """The word sequence, ignoring case, punctuation and apostrophes ('cause = cause, I'm = im)."""
    return " ".join(re.findall(r"[a-z0-9]+", " ".join(norm(x)).replace("'", "")))


def plain(ln: str) -> str:
    """Fallback when the model changed a word: the same deterministic touch for every source -- capital first letter, I, full stop."""
    s = re.sub(r"\bi\b", "I", re.sub(r"\bi'", "I'", ln))
    return (s[:1].upper() + s[1:] + ".") if s and s != "..." else s


def polish(be, it, task, cache):
    segs = segments(it, task)
    flat = [(lab, ln) for lab, lns, _ in segs for ln in lns]
    doc = "\n".join(f"{i + 1}. [{lab}] {ln}" for i, (lab, ln) in enumerate(flat))
    key = hashlib.sha1(doc.encode()).hexdigest()
    out = cache.get(key)
    for _ in range(3 if out is None else 0):
        try:
            o = be.complete(SYS, [{"role": "user", "content": doc}], max_tokens=8000)
            arr = json.loads(re.search(r"\{.*\}", o, re.S).group(0))["lines"]
            if len(arr) == len(flat):
                out = [{"en": str(a.get("en", "")), "ko": str(a.get("ko", ""))} for a in arr]
                if task in (3, 4, 5) or all(words(a["en"]) == words(ln) for a, (_, ln) in zip(out, flat)):
                    break
        except Exception:  # noqa: BLE001
            continue
    if out is None:
        return key, None, len(flat)
    bad, i = 0, 0
    for _, lns, setter in segs:
        en, ko = [], []
        for ln in lns:
            a = out[i]; i += 1
            ok = task in (3, 4, 5) or words(a["en"]) == words(ln)
            bad += not ok
            en.append(a["en"] if ok else plain(ln)); ko.append(a["ko"])
        setter(en, ko)
    return key, out, bad


def main():
    from generate import build_backend
    be, _ = build_backend("gemini", temperature=0.0)
    items = json.loads((HE / "items.json").read_text())
    cp = HE / "polish_cache.json"
    cache = json.loads(cp.read_text()) if cp.exists() else {}
    jobs = [(it, t) for t in (1, 2, 3, 4, 5) for it in items.get(f"task{t}", [])]
    fails = kept_lower = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for key, out, bad in ex.map(lambda j: polish(be, j[0], j[1], cache), jobs):
            if out is None:
                fails += 1
            else:
                cache[key] = out; kept_lower += bad
    cp.write_text(json.dumps(cache, ensure_ascii=False))
    (HE / "items.json").write_text(json.dumps(items, ensure_ascii=False))
    n = sum(len(t["lines"]) for it in items["task1"] for t in it["context"]) + sum(len(it["A"]) + len(it["B"]) for it in items["task1"]) \
        + sum(len(t["lines"]) for it in items["task2"] for t in it["turns"])     # tasks 1-2 only: 3-5 keep their English as generated
    print(f"{len(jobs)} items polished ({fails} failed, kept lowercase), {kept_lower} of {n} lines given the minimal touch (word check failed)")


if __name__ == "__main__":
    main()
