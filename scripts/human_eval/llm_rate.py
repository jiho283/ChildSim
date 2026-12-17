#!/usr/bin/env python3
"""LLM raters on the human-evaluation items: the same items, the same text, the instructions the page gives (in English).

Each judge answers every item once and is scored by score.py exactly like one human rater (export_llm_<judge>.json), so the
tables line up with the human ones. Tasks 3-4 use the LLM age judge's own prompts (age_judge.P_QPAIR / P_CPAIR) on the very
pairs it saw, so the Gemini answers there come straight from its cache and must reproduce the earlier age-judge result on
these items; GPT is new there. Tasks 1-2 and 5 are new for both. Instructed attention checks carry their instruction line.
Task 5 has no earlier LLM answer, so the Gemini run writes its answers into key.json ("llm") for score.py's human-vs-LLM rows.

  GEMINI_ROUTE=gateway python scripts/human_eval/llm_rate.py --judge gemini gpt
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import age_judge as AJ  # noqa: E402

HE = ROOT / "data/human_eval"
BTN = {"pickA": "Reply A is the real child", "pickB": "Reply B is the real child", "young": "4-6", "old": "7-10",
       "pickOA": "A", "pickOB": "B"}
P1 = ("You will read part of a conversation between an adult and a child who is {age}. Then you see two possible next "
      "replies from the child. One is what the real child said next; the other was written by a computer program. "
      "Which one did the real child say?\n\nThe conversation so far:\n{ctx}\n\nReply A:\n{a}\n\nReply B:\n{b}\n\n"
      "{check}Answer with one letter: A or B.")
P5 = ("An adult read the same short story to two children of different ages and asked them two questions about it. "
      "Judging only from how each child answers, which child is OLDER?\n\nStory:\n{story}\n\n1. {q1}\n{mid}2. {q2}\n\n"
      "Child A:\n1. {a1}\n2. {a2}\n\nChild B:\n1. {b1}\n2. {b2}\n\nAnswer with one letter: A or B.")
P2 = ("Below is a short piece of a conversation between a child and an adult. You are not told the child's age: decide "
      "whether the child is 4-6 or 7-10 years old.\n\n{conv}\n\n{check}Answer with exactly one of: 4-6, 7-10.")


def turns(ts):
    return "\n".join(f"{t['who']}: {' '.join(t['lines'])}" for t in ts)


def check_line(it):
    return f"Attention check: please choose \u201c{BTN[it['check']]}\u201d.\n" if it.get("check") else ""


def prompt(t, it):
    if t == 1:
        return P1.format(age=it["age"], ctx=turns(it["context"]), a=" ".join(it["A"]), b=" ".join(it["B"]), check=check_line(it))
    if t == 2:
        return P2.format(conv=turns(it["turns"]), check=check_line(it))
    if t == 5:
        return P5.format(story="\n".join(it["story"]), q1=it["q1"], mid="".join(m + "\n" for m in it["mid"]), q2=it["q2"],
                         a1=it["A"][0], a2=it["A"][1], b1=it["B"][0], b2=it["B"][1])
    if t == 3:
        p = AJ.P_QPAIR.format(q=it["question"], a=" ".join(it["A"]), b=" ".join(it["B"]))
    else:
        fmt = lambda us: "\n".join(f"- {u}" for u in us)
        p = AJ.P_CPAIR.format(a=fmt(it["A"]), b=fmt(it["B"]))
    return p.replace("Answer with one letter", check_line(it) + "Answer with one letter") if it.get("check") else p


def parse(t, o):
    if t == 2:
        m = re.search(r"7\s*-\s*10|4\s*-\s*6", o or "")
        return m.group(0).replace(" ", "") if m else None
    m = re.search(r"\b([AB])\b", (o or "").upper())
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", nargs="+", default=["gemini", "gpt"])
    ap.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    items = json.loads((HE / "items.json").read_text())
    jobs = [(t, it) for t in (1, 2, 3, 4, 5) for it in items.get(f"task{t}", [])]
    for jn in a.judge:
        J = AJ.Judge(jn, a.concurrency)
        outs = J.ask_many([prompt(t, it) for t, it in jobs])
        ans = [{"rater": f"llm-{jn}", "item": it["id"], "choice": parse(t, o)} for (t, it), o in zip(jobs, outs)]
        bad = sum(x["choice"] is None for x in ans)
        p = HE / f"export_llm_{jn}.json"
        p.write_text(json.dumps({"profiles": {f"llm-{jn}": {"role": f"LLM judge ({J.model})"}}, "answers": [x for x in ans if x["choice"]]}))
        if jn == "gemini":
            kp = HE / "key.json"; key = json.loads(kp.read_text())
            for (t, it), x in zip(jobs, ans):
                if t == 5:
                    key[it["id"]]["llm"] = x["choice"]
            kp.write_text(json.dumps(key, indent=1))
        print(f"\n===== {jn} ({J.model}): {len(ans)} items, {bad} unparsed =====", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/human_eval/score.py"), str(p), "--keep-all"], check=False)


if __name__ == "__main__":
    main()
