#!/usr/bin/env python3
"""Human evaluation, step 1: real conversation windows whose child turns a simulator re-generates one at a time.

Design (2026-10-23, with the user). Raters never estimate an exact age -- a bright 4-year-old talks like a 6-year-old, and
real 4- and 5-6-year-olds cannot be told apart either. Both tasks compare a simulator with REAL children of the same age:
  task 1 (main)  "This child is N years old. Which reply is the real child's?"  -- the real next turn vs the simulator's,
                 after the same real history. Chance .50 = indistinguishable from a real child of that age.
  task 2 (aux)   "Is this child 4-6 or 7-10?"  -- four consecutive child turns of one window, real or simulated, child turns
                 only. Read: does the simulator land in each block as often as real children of that age do?
A window is one TEST replay slot with >= 3 child turns in its history. Its last three history child turns and the slot's
own gold turn are the four child turns of task 2; each becomes a pseudo-slot (history up to that turn, the turn as gold),
so a simulator re-generates every child turn of the window from the REAL history (teacher forcing). The final pseudo-slot
is the original slot = the task-1 pair. Adult turns are never generated.

  python scripts/human_eval/build_slots.py   -> data/human_eval/slots.json (replay-seed format, one key per age bin)
                                                data/human_eval/windows.json (window -> its four pseudo-slot ids)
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
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/human_eval"))
BINS = ["4", "5-6", "7-8", "9-10"]
ROLE = {"adult": "Adult", "child": "Child", "peer": "Other child"}
# Clarity screen (user 2026-10-23: "only conversations whose situation a reader can work out"). Judged on the REAL excerpt
# only -- the same normalized text raters see (task-1 context + task-2 span + the real final turn) -- so it cannot favour any
# simulator. Kept: clarity 3.
CLARITY_SYS = ("You screen excerpts of real transcribed conversations between an adult and a young child for a reading study. "
               "Readers see ONLY the excerpt: no video, no pictures, no earlier talk, and they read it once. Be strict. First list "
               "every opaque turn: a turn whose meaning or purpose a first-time reader cannot see at once -- e.g. a question like "
               "'what kind' or 'where' whose referent is not obvious or that the next turn ignores, a remark about an unseen object or "
               "event ('this one', 'that', 'he did it') with no clue what it is, a reply that does not connect to the turn before, "
               "babble or fragments that read as noise, a jump to a new topic without a cue. Then rate: 3 = the reader understands "
               "immediately what they are talking about or doing AND there are no opaque turns; 2 = the gist is guessable but at least "
               "one turn is opaque; 1 = the reader cannot tell what is going on. Reply with JSON only: "
               "{\"situation\": \"<one sentence>\", \"opaque_turns\": [\"<quoted turn>\", ...], \"clarity\": 1|2|3}")
JUDGES = ["gemini", "gpt"]


def excerpt(s) -> str:
    from build_items import norm
    ctx = s["context"]
    cidx = [i for i in [j for j, t in enumerate(ctx) if t["role"] == "child"][-3:] if i >= 1]
    start = min(max(0, len(ctx) - 6), max(0, cidx[0] - 1) if cidx else len(ctx) - 1)
    rows = [f"{ROLE.get(t['role'], 'Adult')}: " + " / ".join(norm(t["text"])) for t in ctx[start:]]
    return "\n".join(rows + ["Child: " + " / ".join(norm(s["gold"]))])


def clarity(pool) -> dict:
    """slot_id -> {judge: {"clarity", "opaque", "situation"}} (cached per judge)."""
    from generate import build_backend
    cp = ROOT / "data/human_eval/clarity_cache.json"
    cache = json.loads(cp.read_text()) if cp.exists() else {}
    for jn in JUDGES:
        todo = [s for s in pool if jn not in cache.get(s["slot_id"], {})]
        if not todo:
            continue
        be, _ = build_backend(jn, temperature=0.0)

        def one(s):
            for _ in range(3):
                try:
                    o = be.complete(CLARITY_SYS, [{"role": "user", "content": excerpt(s)}], max_tokens=2000)
                    d = json.loads(re.search(r"\{.*\}", o, re.S).group(0))
                    return s["slot_id"], {"clarity": int(d["clarity"]), "opaque": len(d.get("opaque_turns") or []),
                                          "situation": str(d.get("situation", ""))}
                except Exception:  # noqa: BLE001
                    continue
            return s["slot_id"], None
        with ThreadPoolExecutor(max_workers=12) as ex:
            for k, v in ex.map(one, todo):
                if v:
                    cache.setdefault(k, {})[jn] = v
        cp.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    return cache


def is_clear(c: dict | None, k: int) -> bool:
    """Gemini: clear with no opaque turn; GPT (the stricter judge, which flags something in 93% of real excerpts): at most one."""
    return bool(c) and all(jn in c for jn in JUDGES) and c["gemini"]["clarity"] >= k and c["gemini"]["opaque"] == 0 \
        and c["gpt"]["opaque"] <= 1

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-bin", type=int, default=30, help="windows per age bin")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-adult-words", type=int, default=20,
                    help="drop windows whose history has a longer adult turn (user 2026-10-23: long adult monologues make the "
                         "excerpt read like a lecture, not a conversation; the median window's longest adult turn is 15 words)")
    ap.add_argument("--min-clarity", type=int, default=3, help="keep windows a reader can follow from the excerpt alone (0 = off)")
    ap.add_argument("--manual", default="data/human_eval/manual_keep.json",
                    help="hand-screened slot ids per bin; when present, only these windows are used ('' = judges only)")
    ap.add_argument("--out-dir", default="data/human_eval")
    a = ap.parse_args()
    seeds = json.loads((ROOT / "data/seeds/replay_contexts_v2test.json").read_text())["eng"]
    rng = random.Random(a.seed)
    out, windows = {}, {}
    for b in BINS:
        pool = [s for s in seeds[b] if sum(t["role"] == "child" for t in s["context"]) >= 3
                and max([len(t["text"].split()) for t in s["context"] if t["role"] != "child"] or [0]) <= a.max_adult_words]
        n_elig = len(pool)
        if a.min_clarity:
            cl = clarity(pool)
            pool = [s for s in pool if is_clear(cl.get(s["slot_id"]), a.min_clarity)]
        if a.manual and (ROOT / a.manual).exists():      # final say: a human read of the judges' near-clear set
            keep = set(json.loads((ROOT / a.manual).read_text())["eng"][b])
            pool = [s for s in seeds[b] if s["slot_id"] in keep]
        rng.shuffle(pool)
        picked, files = [], set()
        for s in pool:                                   # one window per transcript, so 30 windows are 30 conversations
            if s["file"] in files:
                continue
            files.add(s["file"]); picked.append(s)
            if len(picked) == a.per_bin:
                break
        rows = []
        for s in picked:
            ctx = s["context"]
            pos = [i for i, t in enumerate(ctx) if t["role"] == "child"][-3:]
            ids = []
            for k, i in enumerate(pos):
                if i < 1:
                    continue
                sid = f"{s['slot_id']}#k{k}"
                prev = ctx[i - 1]["role"]
                rows.append({**{x: s[x] for x in ("child_uid", "file", "activity") if x in s}, "slot_id": sid, "window": s["slot_id"],
                             "context": ctx[:i], "gold": ctx[i]["text"], "gold_n_tokens": len(ctx[i]["text"].split()),
                             "prompt_role": "peer" if prev == "peer" else "adult", "peer_turns": sum(t["role"] == "peer" for t in ctx[:i])})
                ids.append(sid)
            rows.append({**s, "window": s["slot_id"]})
            ids.append(s["slot_id"])
            windows[s["slot_id"]] = {"bin": b, "pseudo": ids}
        out[b] = rows
        print(f"{b}: {len(picked)} windows (of {len(pool)} clear / {n_elig} eligible slots, {len({x['file'] for x in pool})} clear files), {len(rows)} pseudo-slots")
    od = ROOT / a.out_dir
    od.mkdir(parents=True, exist_ok=True)
    (od / "slots.json").write_text(json.dumps({"_meta": {"doc": __doc__.split("\n\n")[1]}, "eng": out}, indent=1))
    (od / "windows.json").write_text(json.dumps(windows, indent=1))


if __name__ == "__main__":
    main()
