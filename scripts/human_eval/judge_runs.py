#!/usr/bin/env python3
"""LLM judges on the human-evaluation items: the raters' own instructions (llm_rate.prompt) plus a
one-line reason, temperature 0, N runs per judge. The table reports the mean of three runs per item.

Usage
  python scripts/human_eval/judge_runs.py --runs 3 --backend gemini --model gemini-4-argon \
      --items data/human_eval/items.json --out data/human_eval/judges/gemini-4-argon.jsonl
  python scripts/human_eval/judge_runs.py --runs 3 --backend openai --model gpt-6.1-sol ...
  python scripts/human_eval/judge_runs.py --runs 3 --backend anthropic --model claude-opus-5-5 ...
  # unsteered part-3 pairs: --items data/human_eval/items_unsteered.json --tasks 5
Output rows: {run, item, task, choice, out}; score them with analyze.py --judge-runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import age_judge as AJ  # noqa: E402
import llm_rate as LR  # noqa: E402
from generate import build_backend  # noqa: E402


def prompt(t: int, it: dict) -> str:
    p = LR.prompt(t, it)
    if t == 2:
        a = "Answer with exactly one of: 4-6, 7-10."; assert p.count(a) == 1
        return p.replace(a, "First line: exactly one of 4-6, 7-10.\nSecond line: one short sentence giving the main reason for your choice.")
    a = "Answer with one letter: A or B."; assert p.count(a) == 1, (t, p[-200:])
    return p.replace(a, "First line: one letter, A or B.\nSecond line: one short sentence giving the main reason for your choice.")


def parse(t: int, o: str):
    first = (o or "").strip().split("\n")[0]
    return LR.parse(t, first) or LR.parse(t, o)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", default="data/human_eval/items.json")
    ap.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 4, 5])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--backend", required=True, help="gemini | openai | anthropic (generate.build_backend)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    items = json.loads(Path(a.items).read_text())
    if isinstance(items, list):
        items = {"task5": items}
    jobs = [(r, t, it) for r in range(1, a.runs + 1) for t in a.tasks for it in items.get(f"task{t}", [])]
    be, model = build_backend(a.backend, model=a.model, temperature=0.0)

    def one(job):
        run, t, it = job; o = ""
        for _ in range(3):
            try:
                o = be.complete(AJ.SYS, [{"role": "user", "content": prompt(t, it)}], max_tokens=800).strip(); break
            except Exception as e:  # noqa: BLE001
                o = "ERROR " + repr(e)[:150]
        return {"run": run, "item": it["id"], "task": t, "choice": parse(t, o), "out": o}
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(one, jobs))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(model, len(res), "unparsed", sum(r["choice"] is None for r in res),
          "errors", sum(r["out"].startswith("ERROR") for r in res))


if __name__ == "__main__":
    main()
