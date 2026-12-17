#!/usr/bin/env python3
"""Long calibration set for the per-age steering alpha on TRAINED models.

The one-turn calibration stories are too easy (alpha comes out too strong on long Saxe episodes, 5-8 over-lowered), and
the held-out Gemini episodes are the format the A-models were trained on (they resist steering there, alpha comes out far
too strong at 4). This set is long like a booklet and deliberately UNLIKE the training episodes: written by a different
model (GPT, not Gemini), 8-12 narration pages with several characters and unrelated events between the set-up and the
test, test questions phrased as plain "where will / what does X think" questions, explicit options and answer keys, and
no child-preference or "Why?" turns. Never shown a Saxe item; Saxe stays held out.

  python scripts/steer/long_calib.py write --n 80        -> data/steer/long_calib.json
then   belief_steer.py calibrate-ep --episodes long_calib.json ...   (same pick rule and W&L targets as before)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/steer/long_calib.json"
FB_TYPES = ["an object is MOVED to a new place while the main character is away (location false belief)",
            "a familiar container turns out to hold something unexpected, and a character who has not looked is asked what is "
            "inside (contents false belief)",
            "the main character is told something that later stops being true while they are not there (changed plan)"]
THEMES = ["a rainy afternoon at home", "a school trip", "a family picnic", "moving day", "a sleepover", "a sports day",
          "a visit to the dentist", "a holiday market", "a camping trip", "a cooking class", "a music lesson", "a lost-and-found",
          "a garden competition", "a puppet show", "a science fair", "a snow day", "a boat trip", "a hospital visit"]
PROMPT = """Write {k} long read-aloud stories for a children's study. Each story is told in 8-12 short narration pages with
three or more named characters, and includes things that happen in between (a snack, a phone call, a game, a little
argument) so the story feels like a real afternoon. Theme ideas: {themes}.

Each story must contain, at the points where they make sense:
- exactly ONE false-belief test about this situation: {fb}. Ask it plainly with two named options, e.g. "Where will Tom look
  for his kite, in the shed or under the bed?" or "What does Mia think is in the tin, buttons or cookies?". The correct
  answer is what the character BELIEVES.
- exactly ONE true-belief test: a DIFFERENT character who saw the change; same question form, correct answer = the real
  state.
- ONE reality question with two options about how things REALLY are now ("Where is the kite really, ...?").
- 2-4 other two-option questions about plain story facts (what someone ate, who arrived first).
Do NOT ask what the listener likes, do NOT ask "why", do not mention tests or pictures. Questions come between pages, not
all at the end. In every question both options appear in the question text, and the two options share no content word.
Output JSON only: a list of {k} objects {{"steps": [{{"narrate": "..."}} or {{"ask": "...", "kind": "fb"|"tb"|"ctrl"|"fact",
"options": ["...", "..."], "correct": "<one of the two options, verbatim>"}}, ...]}}."""


def valid(s):
    if "narrate" in s:
        return bool(s["narrate"].strip())
    o = s.get("options") or []
    return (len(o) == 2 and s.get("correct") in o and s.get("kind") in ("fb", "tb", "ctrl", "fact")
            and all(x.lower() in s["ask"].lower() for x in o))


def cmd_write(a):
    from generate import build_backend
    be, _ = build_backend("gpt", temperature=1.0)

    def one(k):
        rng = random.Random(f"longcal:{k}")
        p = PROMPT.format(k=2, themes=", ".join(rng.sample(THEMES, 3)), fb=FB_TYPES[k % len(FB_TYPES)])
        for _ in range(3):
            try:
                txt = be.complete("You write materials for developmental psychology studies.", [{"role": "user", "content": p}], 9000)
                xs = json.loads(re.search(r"\[.*\]", txt, re.S).group(0)); out = []
                for i, x in enumerate(xs):
                    st = [s for s in x.get("steps", []) if isinstance(s, dict) and valid(s)]
                    kinds = [s.get("kind") for s in st if "ask" in s]
                    if kinds.count("fb") == 1 and kinds.count("tb") >= 1 and "ctrl" in kinds and sum("narrate" in s for s in st) >= 6:
                        out.append({"id": f"lc{k}_{i}", "split": "heldout", "steps": st})
                return out
            except Exception as e:  # noqa: BLE001
                print(f"[long-calib] {k} retry: {e}", flush=True)
        return []
    with ThreadPoolExecutor(max_workers=12) as ex:
        res = [e for r in ex.map(one, range(a.n // 2)) for e in r]
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    nar = [sum("narrate" in s for s in e["steps"]) for e in res]
    print(f"[long-calib] {len(res)} stories, narration pages median {sorted(nar)[len(nar) // 2] if nar else 0}, "
          f"questions {sum(sum('ask' in s for s in e['steps']) for e in res)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["write"])
    ap.add_argument("--n", type=int, default=80)
    a = ap.parse_args()
    cmd_write(a)


if __name__ == "__main__":
    main()
