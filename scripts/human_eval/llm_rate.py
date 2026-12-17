#!/usr/bin/env python3
"""Prompts and answer parsing for the LLM judges on the human-evaluation items (used by judge_runs.py): the same items, the
same text and the instructions the page gives. Part 1 (task 1) and part 2 (task 2) use the raters' instructions; the age
comparison of conversations (task 4) uses the LLM age judge's prompt (age_judge.P_CPAIR); part 3 (task 5) is the story pair.
Instructed attention checks carry their instruction line.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import age_judge as AJ  # noqa: E402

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
    fmt = lambda us: "\n".join(f"- {u}" for u in us)  # noqa: E731
    p = AJ.P_CPAIR.format(a=fmt(it["A"]), b=fmt(it["B"]))
    return p.replace("Answer with one letter", check_line(it) + "Answer with one letter") if it.get("check") else p


def parse(t, o):
    if t == 2:
        m = re.search(r"7\s*-\s*10|4\s*-\s*6", o or "")
        return m.group(0).replace(" ", "") if m else None
    m = re.search(r"\b([AB])\b", (o or "").upper())
    return m.group(1) if m else None
