#!/usr/bin/env python3
"""Shared pieces of the rationale builders (build_rationale_corpus.py, build_gold_rationale_corpus.py,
build_gold_rationale_hf.py): the annotator system prompt, the answer-blind template of the rationale filter, trace
cleanup and the content-word overlap between a trace and the child's turn."""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import generate  # noqa: E402

STOP = set(("the a an of to in on at is are was were do does did you your my me it that this and or "
            "so but if what which who where when why how i he she they we them his her be been am not "
            "no yes well okay oh um uh mm hm just get got go going one some will can").split())

ANNOTATOR_SYSTEM = ("You are annotating a transcript of a real recorded conversation with a young "
                    "child. You write only what is asked for, nothing else -- no preamble, no "
                    "numbering, no explanation of your annotation.")
# The answer-blind candidate prompt of the rationale filter (paper Eq. 2): the annotator sees the conversation only and
# writes a FORWARD-looking first-person thought that leads to the child's next words. The candidates are written to
# data/train_sft/rationale/long_neutral/ (the folder name is kept: build_gold_rationale_corpus.py reads its reject flags).
FILTER_ARM = "long_neutral"
FILTER_TEMPLATE = ("<conversation>\n{convo}\n</conversation>\n\n"
                   "The child is about to say something next. Write the thought that MAKES them say it -- "
                   "what is going through their head that leads to their next words. Write it in the "
                   "child's own first person (I / my / me). Do NOT summarise or repeat what was already "
                   "said in the conversation above. "
                   "Five or six lines, step by step, in plain grown-up wording. One thought per line.")


def _clean(t: str) -> str:
    """Strip the annotator's own framing so the trace is only the thoughts."""
    t = generate.strip_reasoning(t).strip()
    lines = [l.strip().lstrip("-*0123456789. ").strip() for l in t.splitlines()]
    lines = [l for l in lines if l and not l.lower().startswith(("here", "the child is thinking",
                                                                "sure", "okay,"))]
    return "\n".join(lines)


def content_words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-zA-Z']+", (t or "").lower()) if w not in STOP and len(w) > 1}


def overlap(trace: str, gold: str) -> float:
    """Share of the gold turn's content words that already appear in the trace."""
    g = content_words(gold)
    return len(content_words(trace) & g) / len(g) if g else 0.0
