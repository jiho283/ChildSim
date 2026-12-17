#!/usr/bin/env python3
"""Age-graded AT4 episodes: the 900 rehearsal + coverage episodes AT4 trains on (episode_data.py), with the SAME stories and
correct answers, but each question answered the way a child OF THAT AGE answers -- plus varied wrong reasons.

Why: on Saxe the AG episode set caps unsteered competence at ~.72 at 7-10 even when every answer is correct (AC), while the
AT4 episode set reaches .84; the age-graded answers themselves gave the selectivity steering lacked (4-year-old FB down,
TB / controls kept). This puts the gradient on the episode set that already carries the level.

  annotate  Gemini, one call per episode: for every question, the construct code (agegraded_episodes codes; the AT4 `kind`
            labels are free text, 300+ spellings), the child-typical WRONG answer for graded codes, and for every "why?"
            follow-up of a graded question a wrong reason in up to five KINDS (below). Stories and correct answers untouched.
            -> data/steer/agegraded/at4_episodes.json  (agegraded_episodes format, ids at4_<id>)
  assemble  agegraded_episodes.assemble (one latent ability per child, literature rates) + the wrong reason drawn by kind:
            --reasons diverse (age-weighted mix) | reality (always the reality reason = what every earlier arm trained on)

Wrong-reason kinds. Every earlier arm's wrong reason was the reality one ("because that's where it is"), and its failed
explanations carry almost no mental-state language, whereas children who fail a belief question often still talk about
minds -- they explain a mistaken action by what the character wants, or attribute knowledge the character lacks
(Bartsch & Wellman 1989; Wimmer & Mayringer 1998; Wellman 1990). Kinds:
  R reality      what is really the case ("because the ball is in the box")
  D desire       what the character wants / likes ("because she wants her ball")
  M wrong mind   mental-state words, wrong content: knowledge or belief the character does not have ("because she knows it's in the box")
  P own view     the child's own perspective ("because I saw him move it")
  O other        a story detail that does not explain the answer ("because she was playing outside")
The age weights are an AUTHOR ASSUMPTION (the cited work gives the kinds and that mental-state explanations grow with age,
not shares); the Saxe children's error transcripts are never used.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("scripts", "scripts/train", "scripts/steer"):
    sys.path.insert(0, str(ROOT / p))
import agegraded_episodes as AG  # noqa: E402

KL = ROOT / "data/steer/kl"
OUT = AG.OUT
KINDS = ["R", "D", "M", "P", "O"]
REASON_W = {"4": {"R": .40, "D": .20, "M": .15, "P": .15, "O": .10},
            "5-6": {"R": .35, "D": .15, "M": .25, "P": .10, "O": .15},
            "7-8": {"R": .30, "D": .10, "M": .35, "P": .05, "O": .20},
            "9-10": {"R": .30, "D": .10, "M": .35, "P": .05, "O": .20}}
CODES = AG.GRADED + AG.ALWAYS + ["WHY"]
PROMPT = """Below is a story read aloud to a child, with questions and the CORRECT answers a child who understands gives.
For EVERY question (by its index i), output:
- "code": one of
{labels}
  WHY: a "Why?" / "How do you know?" / "explain" follow-up whose answer is a reason for the answer to an earlier question;
       give "of" = the index of that earlier question.
- for a graded code ({graded}): "wrong" = the specific wrong answer a younger child typically gives for that code (as described),
  in a young child's words, a few words; for a choice question it is the OTHER named option.
- for WHY following a graded question: "wrong_reasons" = reasons a child who gave that question's WRONG answer gives, one per
  kind where natural (leave a kind out if it does not fit):
    "R": what is really the case ("because the ball is in the box")
    "D": what the character wants or likes ("because she wants her ball")
    "M": uses mind words but with the wrong content -- knowledge or a belief the character does not have ("because she knows it's in the box")
    "P": the child's own view ("because I saw him move it")
    "O": a story detail that does not really explain it ("because she was playing outside")
  each a few words, a young child's words, and each must support the WRONG answer, not the correct one.
Never use placeholders like "the other one" or "the one the child picked". Do not change the story or the correct answers.
Story kind labels (hints, free text): shown in [brackets].

{story}

Output JSON only: a list of objects {{"i": <int>, "code": "...", "of": <int, WHY only>, "wrong": "...", "wrong_reasons": {{...}}}}."""


def load_at4():
    return [e for f in ("episodes.json", "episodes_cov.json") for e in json.loads((KL / f).read_text())]


def cmd_annotate(a):
    from generate import build_backend
    be, _ = build_backend("gemini", temperature=0.7)
    eps = load_at4()
    if a.limit:
        eps = random.Random(0).sample(eps, a.limit)
    labels = "\n".join(f"  {c}: {AG.LABELS[c]}" for c in AG.GRADED + AG.ALWAYS)

    def one(e):
        lines = []
        for i, s in enumerate(e["steps"]):
            lines.append(f"STORY: {s['narrate']}" if s.get("narrate") else f"Q{i} [{s.get('kind', '')}]: {s['ask']}\n  CORRECT: {s['answer']}")
        p = PROMPT.format(labels=labels, graded=", ".join(AG.GRADED), story="\n".join(lines))
        for _ in range(3):
            try:
                txt = be.complete("You write materials for developmental psychology studies.", [{"role": "user", "content": p}], 6000)
                ann = {int(x["i"]): x for x in json.loads(re.search(r"\[.*\]", txt, re.S).group(0))}
                steps = []
                for i, s in enumerate(e["steps"]):
                    if s.get("narrate"):
                        steps.append({"narrate": s["narrate"].strip()}); continue
                    x = ann.get(i, {}); c = x.get("code")
                    if c not in CODES:
                        c = "CTRL"                                    # unclassified -> answered correctly at every age
                    st = {"ask": s["ask"].strip(), "type": c, "correct": s["answer"].strip(), "kind": s.get("kind")}
                    if c in AG.GRADED:
                        w = str(x.get("wrong", "")).strip()
                        if not w or AG.META.search(w) or w.lower() == st["correct"].lower():
                            st["type"] = "CTRL"                       # no usable wrong answer -> keep it correct
                        else:
                            st["wrong"] = w
                    if c == "WHY":
                        of = x.get("of")
                        if not isinstance(of, int) or not (0 <= of < i) or steps[of].get("type") not in AG.GRADED:
                            st["type"] = "CTRL"                       # a why-question whose answer never changes
                        else:
                            st["of"] = of
                            wr = {k: str(v).strip() for k, v in (x.get("wrong_reasons") or {}).items()
                                  if k in KINDS and str(v).strip() and not AG.META.search(str(v))}
                            if not wr:
                                st["type"] = "CTRL"
                            else:
                                st["wrong_reasons"] = wr; st["wrong"] = wr.get("R") or next(iter(wr.values()))
                    steps.append(st)
                return {"id": f"at4_{e['id']}", "src": e["id"], "split": e["split"], "fixed_pref": True, "steps": steps}
            except Exception as ex:  # noqa: BLE001
                print(f"[at4-annotate] retry {e['id']}: {ex}", flush=True)
        return None
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = [r for r in ex.map(one, eps) if r]
    (OUT / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    n = Counter(s["type"] for e in res for s in e["steps"] if "ask" in s)
    k = Counter(k for e in res for s in e["steps"] for k in s.get("wrong_reasons", {}))
    print(f"[at4-annotate] {len(res)}/{len(eps)} episodes | codes {dict(n.most_common())} | wrong-reason kinds {dict(k)}")


def cmd_assemble(a):
    if a.targets:   # per-construct, per-age pass rates replacing the W&L defaults (only the cells the file names)
        AG.TARGET_OVERRIDE.update(json.loads(Path(a.targets).read_text())["override"])
        print(f"[at4-assemble] target override from {a.targets}: {AG.TARGET_OVERRIDE}")
    eps = json.loads((OUT / a.episodes).read_text())
    res = AG.assemble(eps, a.seed, a.all_correct, reasons=a.reasons, reason_w=REASON_W, strat=not a.iid, mono=a.mono)
    (OUT / a.assembled).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    AG.report(res)
    c = defaultdict(Counter)
    for r in res:
        for s in r["steps"]:
            if s.get("reason_kind"):
                c[r["age_bin"]][s["reason_kind"]] += 1
    print("wrong-reason kinds by age:", {b: dict(v) for b, v in sorted(c.items())})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["annotate", "assemble"])
    ap.add_argument("--limit", type=int, default=0, help="annotate: a random subset (pilot)")
    ap.add_argument("--out", default="at4_episodes.json")
    ap.add_argument("--episodes", default="at4_episodes.json")
    ap.add_argument("--assembled", default="at4_assembled.json")
    ap.add_argument("--reasons", choices=["diverse", "reality"], default="diverse")
    ap.add_argument("--all-correct", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mono", action="store_true", help="assemble: one child rank per story shared by its four ages (no age inversions)")
    ap.add_argument("--iid", action="store_true", help="assemble: i.i.d. abilities (default: stratified over episodes)")
    ap.add_argument("--targets", default=None, help="assemble: JSON whose 'override' {construct: {bin: rate}} replaces those W&L cells")
    a = ap.parse_args()
    {"annotate": cmd_annotate, "assemble": cmd_assemble}[a.cmd](a)


if __name__ == "__main__":
    main()
