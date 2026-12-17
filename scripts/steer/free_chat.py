#!/usr/bin/env python3
"""Free conversations (the human study's additional part): the steered child continues a real opening for N turns,
the adult side played by an LLM.

Each conversation starts from a real CHILDES prefix (a replay opening with an adult last turn: real adult turns, the
child's earlier turns, the activity tag). The same pooled set of openings is continued at every requested age. Each
child turn is the replay prompt (generate.build_replay_system_prompt + _replay_messages + format_prompt) over the
growing history, generated as a reasoning trace (<= 256 tokens) then the turn, with the reality direction added in the
trace pass at the schedule's strength for the requested age. The adult (Gemini) is a warm grown-up prompted with real
CHILDES adult turns as examples (data/seeds/dialogue_seeds.json, rebuilt by scripts/harvest_seeds.py), answering in one
or two sentences without quizzing the child, and is told one fixed age (--adult-bin) at every requested age, so only the
child's own turns can carry the age.

  python scripts/steer/free_chat.py --model M --real-vectors reality_vectors_27b_at4own.pt \
      --real-schedule schedule_lc27b_at4ownTP_wl78.json --n-conv 5 --turns 12 --name agechat_27b_ownT78
  -> data/generated/eng/freechat/<name>/convs.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("scripts", "scripts/train", "scripts/steer"):
    sys.path.insert(0, str(ROOT / p))
import generate  # noqa: E402
from belief_steer import Steered, OUT  # noqa: E402

BINS = ["4", "5-6", "7-8", "9-10"]
SEEDS = ROOT / "data/seeds/replay_contexts_v2test.json"
ADULT_SEEDS = ROOT / "data/seeds/dialogue_seeds.json"
FC = ROOT / "data/generated/eng/freechat"
ADULT_MAX_TOKENS = 80

# everyday themes the adult may bring up when it feels natural (never as a test)
THEMES = [
    "how someone felt, or why they felt that way",
    "something surprising or unexpected that happened",
    "what someone wanted — or didn't want",
    "what another person thought, knew, or didn't know",
    "a little joke, or something silly someone said",
    "what they did, and what happened next",
]

ADULT_SYSTEM = (
    "You are a warm, familiar grown-up (a parent or teacher) chatting WITH a {age_label} "
    "child in ordinary everyday conversation — not an interview, not a lesson. Talk the way "
    "the real grown-up turns below talk to children this age: short, plain, warm, and "
    "contingent on what the child just said. Reply in ONE or two short sentences, then stop.\n"
    "Real grown-up turns to children this age (match this register and length):\n{examples}\n"
    "Keep the conversation going, and when it feels natural, gently bring up {theme} — the "
    "ordinary stuff of a child's day. But NEVER quiz the child, NEVER explain or correct an "
    "answer, NEVER mention being an AI or a model. Just be a real person talking with a kid."
)


class AdultSimulator:
    """The adult side: a warm-grown-up persona few-shot-anchored on six real CHILDES adult turns for the age it is told
    (drawn per turn), rotating through everyday themes."""

    def __init__(self, backend, seeds_by_bin: dict[str, list[str]]):
        self.backend, self.seeds_by_bin = backend, seeds_by_bin

    def system(self, age_bin: str, turn_idx: int, rng: random.Random) -> str:
        pool = self.seeds_by_bin[age_bin]
        ex = rng.sample(pool, min(6, len(pool)))
        return ADULT_SYSTEM.format(age_label=generate.BIN_PROFILES[age_bin]["age_label"],
                                   examples="\n".join(f'  - "{e}"' for e in ex), theme=THEMES[turn_idx % len(THEMES)])

    def turn(self, history: list[dict], age_bin: str, turn_idx: int, rng: random.Random) -> str:
        """history is child-perspective (adult = user, child = assistant); the adult model sees it flipped."""
        flip = {"user": "assistant", "assistant": "user"}
        return self.backend.complete(self.system(age_bin, turn_idx, rng),
                                     [{"role": flip[m["role"]], "content": m["content"]} for m in history],
                                     max_tokens=ADULT_MAX_TOKENS)


def pick_slots(n, seed):
    seeds = json.loads(SEEDS.read_text())["eng"]; rng = random.Random(seed); out = {}
    for b in BINS:
        pool = [s for s in seeds[b] if s.get("prompt_role") == "adult" and s.get("activity") in ("mealtime", "play", "family_talk")
                and len(s["context"]) >= 3 and s["context"][-1]["role"] == "adult"]
        rng.shuffle(pool); out[b] = pool[:n]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="merged child-style model dir")
    ap.add_argument("--real-vectors", required=True, help="direction file in data/steer/")
    ap.add_argument("--real-schedule", required=True, help="schedule file in data/steer/ (per-age strength)")
    ap.add_argument("--name", required=True, help="output folder under data/generated/eng/freechat/")
    ap.add_argument("--n-conv", type=int, default=5, help="openings drawn per age (pooled over the four ages)")
    ap.add_argument("--turns", type=int, default=12, help="child turns per conversation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adult-backend", default="gemini")
    ap.add_argument("--adult-bin", default="5-6", help="the age the adult is told in every conversation")
    a = ap.parse_args()
    import torch
    from generate import build_backend
    from policy_hf import format_prompt
    if not ADULT_SEEDS.exists():
        sys.exit(f"{ADULT_SEEDS} missing: rebuild it with scripts/harvest_seeds.py (README, Data)")
    S = Steered(a.model)
    rs = json.loads((OUT / a.real_schedule).read_text()); RV = torch.load(OUT / a.real_vectors)["v"][rs["layer"]]
    ds = json.loads(ADULT_SEEDS.read_text())["eng"]
    adult_be, _ = build_backend(a.adult_backend, temperature=0.8)
    adult = AdultSimulator(adult_be, {b: [x["text"] for x in ds.get(b, [])] for b in BINS})
    slots = pick_slots(a.n_conv, a.seed)
    pool = [s for cb in BINS for s in slots[cb]]          # one pooled set of openings, continued at every requested age
    convs = []
    for b in BINS:
        for i, s in enumerate(pool):
            convs.append({"id": f"{b}_{i}", "bin": b, "slot_id": s["slot_id"], "activity": s.get("activity"),
                          "ctx": [dict(role=t["role"], text=t["text"]) for t in s["context"]], "start": len(s["context"]),
                          "rng": random.Random(f"{a.seed}:{b}:{i}")})
    for t in range(a.turns):
        for b in BINS:
            cs = [c for c in convs if c["bin"] == b]
            prompts = [format_prompt(S.tok, generate.build_replay_system_prompt(b, "eng", "baseline", c["ctx"], c["activity"]),
                                     generate._replay_messages(c["ctx"], "eng"), True) for c in cs]
            ra = (rs["schedule"].get(b) or {}).get("alpha", 0.0) or 0.0
            specs = [(rs["layer"], RV, ra)] if ra else []
            outs, trs = S.generate_think(prompts, max_new_tokens=96, temperature=1.0, bs=len(prompts), trace_cap=256,
                                         specs_trace=specs, specs_answer=[])
            for c, o, tr in zip(cs, outs, trs):
                c["ctx"].append({"role": "child", "text": o.strip() or "...", "turn": t, "trace": tr})

        def adult_turn(c):
            hist = [{"role": "assistant" if m["role"] == "child" else "user", "content": m["text"]} for m in c["ctx"][-10:]]
            try:
                return adult.turn(hist, a.adult_bin, t, c["rng"]).strip() or "Mm-hm. And then?"
            except Exception:  # noqa: BLE001
                return "Mm-hm. And then?"
        if t < a.turns - 1:
            with ThreadPoolExecutor(max_workers=12) as ex:
                replies = list(ex.map(adult_turn, convs))
            for c, r in zip(convs, replies):
                c["ctx"].append({"role": "adult", "text": r, "turn": t})
        print(f"[freechat] turn {t + 1}/{a.turns} done", flush=True)
    od = FC / a.name; od.mkdir(parents=True, exist_ok=True)
    with (od / "convs.jsonl").open("w", encoding="utf-8") as f:
        for c in convs:
            f.write(json.dumps({"id": c["id"], "bin": c["bin"], "slot_id": c["slot_id"], "activity": c["activity"],
                                "start": c["start"], "turns": c["ctx"]}, ensure_ascii=False) + "\n")
    print(f"[freechat] wrote {len(convs)} conversations -> {od}")


if __name__ == "__main__":
    main()
