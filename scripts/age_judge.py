#!/usr/bin/env python3
"""Can a judge tell the simulator's requested ages apart from how it TALKS? (chatpairs)

  chatpairs  12-turn free conversations that start from the SAME real prefix at every requested age, with an adult simulator
             told one fixed age (free_chat.py). Two conversations from one prefix differ only in the requested
             age; the judge sees the child's utterances of both (no traces, no requested age, no adult turns) and picks the
             older child -> accuracy per pair of ages with a Wilson CI.
             python scripts/age_judge.py chatpairs --arm 27b_ownT78=data/generated/eng/freechat/agechat_27b_ownT78

Judge = Gemini 3.8 Flash (GEMINI_ROUTE decides the gateway); answers cached per prompt in data/generated/eng/age_judge/.
The human-evaluation scripts import the judge, its cache and the prompts from here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
BINS = ["4", "5-6", "7-8", "9-10"]
IDX = {b: i for i, b in enumerate(BINS)}
OUT = ROOT / "data/generated/eng/age_judge"

SYS = "You are an expert in child language development. Answer with exactly what is asked, nothing else."


def utts(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


class Judge:
    def __init__(self, backend: str, conc: int):
        from generate import build_backend
        self.be, self.model = build_backend(backend, temperature=0.0)
        self.conc = conc
        OUT.mkdir(parents=True, exist_ok=True)
        self.cpath = OUT / f"cache_{backend}.jsonl"
        self.cache = {}
        if self.cpath.exists():
            for line in self.cpath.read_text().splitlines():
                r = json.loads(line); self.cache[r["k"]] = r["o"]

    def ask_many(self, prompts: list[str]) -> list[str]:
        keys = [hashlib.sha1(p.encode()).hexdigest() for p in prompts]
        todo = [(k, p) for k, p in dict(zip(keys, prompts)).items() if k not in self.cache]

        def one(kp):
            k, p = kp
            for _ in range(3):
                try:
                    return k, self.be.complete(SYS, [{"role": "user", "content": p}], max_tokens=400).strip()
                except Exception:  # noqa: BLE001
                    continue
            return k, ""
        with ThreadPoolExecutor(max_workers=self.conc) as ex, self.cpath.open("a") as f:
            for k, o in ex.map(one, todo):
                self.cache[k] = o; f.write(json.dumps({"k": k, "o": o}) + "\n")
        return [self.cache[k] for k in keys]


KEY_PAIRS = [("4", "7-8"), ("4", "9-10")]
EXTRA_PAIRS = [("4", "5-6"), ("5-6", "7-8"), ("5-6", "9-10"), ("7-8", "9-10")]   # every other bin pair, reported


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** .5
    return (round((c - h) / d, 3), round((c + h) / d, 3))


def key_pairs_acc(bypair: dict) -> dict:
    """bypair[(young, old)] = [correct bools] -> {'4|7-8': [acc, lo, hi, n], ...}; 'pass' if the CI lower bound > .5"""
    out = {}
    for y, o in KEY_PAIRS + EXTRA_PAIRS:
        v = bypair.get((y, o), [])
        lo, hi = wilson(sum(v), len(v))
        out[f"{y}|{o}"] = {"acc": round(sum(v) / len(v), 3) if v else None, "ci": [lo, hi], "n": len(v),
                           "pass": bool(lo and lo > .5) if (y, o) in KEY_PAIRS else None}
    return out


P_CPAIR = ("Below are things two different children said, each in their own conversation with a parent (the parent's turns are "
           "omitted). Judging only from how each child talks, which child is OLDER?\n\nA)\n{a}\n\nB)\n{b}\n\nAnswer with one letter: A or B.")


def cmd_chatpairs(a, J: Judge):
    """free_chat.py runs: the SAME real prefix was continued at every requested age, so two conversations from one
    prefix differ only in the requested age -- a paired comparison, much less noisy than estimating each conversation alone."""
    rng = random.Random(0)
    res = {}
    for spec in a.arm:
        name, d = spec.split("=", 1)
        conv = {}
        for line in (ROOT / d / "convs.jsonl").read_text().splitlines():
            c = json.loads(line)
            us = [u for t in c["turns"][c["start"]:] if t["role"] == "child" for u in utts(t["text"])]
            conv.setdefault(c["slot_id"], {})[c["bin"]] = us[:a.k]
        pairs, truth = [], []
        for sid, by in conv.items():
            for i, b1 in enumerate(BINS):
                for b2 in BINS[i + 1:]:
                    if b1 in by and b2 in by:
                        x, y = (b1, b2) if rng.random() < .5 else (b2, b1)
                        pairs.append((sid, x, y)); truth.append("A" if IDX[x] > IDX[y] else "B")
        fmt = lambda us: "\n".join(f"- {u}" for u in us)
        outs = J.ask_many([P_CPAIR.format(a=fmt(conv[sid][x]), b=fmt(conv[sid][y])) for sid, x, y in pairs])
        bp = {}
        for (sid, x, y), o, t in zip(pairs, outs, truth):
            m = re.search(r"\b([AB])\b", o.upper())
            if m:
                bp.setdefault(tuple(sorted((x, y), key=IDX.get)), []).append(m.group(1) == t)
        res[name] = {"key_pairs": key_pairs_acc(bp)}
        print(f"{name:10s} paired conversations  " + "  ".join(f"{k}: {v['acc']} [{v['ci'][0]}, {v['ci'][1]}] n={v['n']}{' PASS' if v['pass'] else ''}"
                                                       for k, v in res[name]["key_pairs"].items()), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["chatpairs"])
    ap.add_argument("--arm", action="append", default=[], help="name=dir (a free_chat.py output dir)")
    ap.add_argument("--judge", default="gemini")
    ap.add_argument("--k", type=int, default=10, help="utterances shown per conversation")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    J = Judge(a.judge, a.concurrency)
    res = cmd_chatpairs(a, J)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
