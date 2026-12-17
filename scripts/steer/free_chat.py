#!/usr/bin/env python3
"""Free multi-turn conversation test: does a steered child stay child-like when its OWN turns pile up?

Saxe episodes showed the all-token form + reality steering drifting toward one-word, space-less answers after ~40
turns (<=2-word share .41 -> .79), while SFT stayed flat. This harness runs open conversations and compares steering
modes that are designed against that drift.

Conversation. Each one starts from a REAL CHILDES prefix (a v2test replay slot: real adult turns, the child's own
earlier turns, the slot's activity tag) and then continues for N child turns. The child prompt is exactly the eval
prompt (generate.build_replay_system_prompt + _replay_messages + format_prompt) over the growing history; the adult
side is rollout.AdultSimulator (Gemini, few-shot anchored on real CHILDES adult turns, one or two sentences, never
quizzes). At child turn --probe-at the adult instead tells a short fresh false-belief story and asks (the story is
from belief_steer's generator, never an evaluation battery), so competence is read inside a conversation.

Conditions (--cond):
  base          base 9B, no steering
  all           form (schedule) + reality bias (schedule) added at EVERY position incl. the history   (the current method)
  gen           same vectors, added only at the last prompt position and the generated tokens         (history untouched)
  pid           gen + a per-conversation feedback controller on the form strength:
                alpha <- alpha * exp(k * (mean length of the last 2 child turns - target) / target), clipped [0, 2 * alpha0]
  cap           form: the projection on the form direction is CLAMPED to the real-child band (activation capping),
                generated positions only; reality bias as in gen
  sft           the SFT 9B model, no steering
Output: data/generated/eng/freechat/<cond>/convs.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("scripts", "scripts/train", "scripts/steer"):
    sys.path.insert(0, str(ROOT / p))
from belief_steer import Steered, OUT, story_location, story_contents, classify  # noqa: E402

BINS = ["4", "5-6", "7-8", "9-10"]
SEEDS = ROOT / "data/seeds/replay_contexts_v2test.json"
FC = ROOT / "data/generated/eng/freechat"
SFT = ROOT / "data/train_runs/sft_qwen3.5-9b_nlsep/merged"


class DynSteer:
    """Per-example steering hooks: specs = [(layer, vec, mode, cap_band)], mode in all|gen|cap; alphas set per batch."""
    def __init__(self, S, specs):
        import torch
        self.torch, self.S, self.specs, self.alpha = torch, S, specs, [None] * len(specs)
        self.hs = [S.layers[l].register_forward_hook(self._mk(i)) for i, (l, *_) in enumerate(specs)]

    def _mk(self, i):
        torch = self.torch
        layer, vec, mode, band = self.specs[i]
        v = vec.to(self.S.m.device, dtype=torch.float32); vh = v / v.norm()

        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            a = self.alpha[i]
            if a is None:
                return out
            a = torch.tensor(a, device=h.device, dtype=torch.float32)[:, None]
            if a.shape[0] != h.shape[0]:                               # generation split into sub-batches (gemma GBS):
                assert bool((a == a[0]).all()), "per-example alphas need bs == len(prompts)"   # only a shared alpha broadcasts
                a = a[:1]
            if mode == "cap":
                lo, hi = band
                tgt = h[:, -1:, :] if h.shape[1] > 1 else h
                p = tgt.float() @ vh
                d = (p.clamp(lo, hi) - p)[..., None] * vh
                h = h.clone()
                if h.shape[1] > 1:
                    h[:, -1:, :] = (tgt.float() + d).to(h.dtype)
                else:
                    h = (h.float() + d).to(h.dtype)
            elif mode == "all" or h.shape[1] == 1:
                h = h + (a * v)[:, None, :].to(h.dtype)
            else:                                                     # gen: prefill -> last prompt position only
                h = h.clone(); h[:, -1, :] = h[:, -1, :] + (a * v).to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook


def pick_slots(n, seed):
    seeds = json.loads(SEEDS.read_text())["eng"]; rng = random.Random(seed); out = {}
    for b in BINS:
        pool = [s for s in seeds[b] if s.get("prompt_role") == "adult" and s.get("activity") in ("mealtime", "play", "family_talk")
                and len(s["context"]) >= 3 and s["context"][-1]["role"] == "adult"]
        rng.shuffle(pool); out[b] = pool[:n]
    return out


def gold_target():
    seeds = json.loads(SEEDS.read_text())["eng"]
    return {b: statistics.mean(len(s["gold"].split()) for s in seeds[b]) for b in BINS}


def probe_story(rng):
    s = (story_location if rng.random() < 0.5 else story_contents)(rng, True)
    o1, o2 = s["options"][::-1] if rng.random() < 0.5 else s["options"]
    prep = "in the " if s["type"] == "location" else ""
    s["question"] = s["question"].rstrip("?") + f", {prep}{o1} or {prep}{o2}?"
    return s


def cap_band(S, L, vec):
    """Real-child band on the form direction: projection of the child's vs base's answer-token mean (TRAIN pairs)."""
    import torch
    from form_steer import slot_prompts, gold_text
    f = OUT / "form_cap.json"
    if f.exists():
        return json.loads(f.read_text())
    data = json.loads((OUT / "form_base_turns.json").read_text()); vh = vec / vec.norm(); pc, pb = [], []
    for b in ["4", "5-6", "7-8", "9-10"]:
        items = [x for x in data[b] if x["base"]][:25]
        pr, _ = slot_prompts(S, [x["slot"] for x in items], b)
        pc.append(S.answer_mean_states(pr, [gold_text(x["slot"]) for x in items], bs=4)[:, L, :] @ vh)
        pb.append(S.answer_mean_states(pr, [x["base"] for x in items], bs=4)[:, L, :] @ vh)
    c, bb = float(torch.cat(pc).mean()), float(torch.cat(pb).mean()); d = 0.25 * abs(c - bb)
    out = {"child": c, "base": bb, "lo": c - d, "hi": c + d}
    f.write_text(json.dumps(out)); return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond", required=True, choices=["base", "all", "gen", "pid", "cap", "sft", "loreft", "bipo", "multi", "sft025", "sft025_real", "tr", "tr_realgen", "tr_realall", "tr_sched"])
    ap.add_argument("--n-conv", type=int, default=20)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--probe-at", type=int, default=6)
    ap.add_argument("--k", type=float, default=0.5, help="pid gain")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adult-backend", default="gemini")
    ap.add_argument("--bipo-scale", type=float, default=1.0, help="bipo: multiply the BiPO schedule's alpha")
    ap.add_argument("--real-schedule", default="schedule_realfine_.json", help="reality-bias schedule file in data/steer/")
    ap.add_argument("--real-vectors", default="reality_vectors.pt", help="reality vector file in data/steer/ (gemma: reality_vectors_gemma12b.pt)")
    ap.add_argument("--thinking", action="store_true", help="reasoning arm (tr*): trace pass + answer pass each child turn")
    ap.add_argument("--name", default=None, help="output folder name (default: --cond)")
    ap.add_argument("--steer-phase", default="both", choices=["both", "trace"],
                    help="tr_sched: the paper's schedule exactly as in Saxe/replay (every position, static per age); trace = reasoning pass only")
    ap.add_argument("--fixed-context", action="store_true",
                    help="age test: every conversation starts from the SAME real prefix at every requested age (--n-conv slots from each "
                         "context bin, pooled), and the adult simulator is told one fixed age (--adult-bin), so only the child's own turns "
                         "can carry the requested age")
    ap.add_argument("--adult-bin", default="5-6", help="--fixed-context: the age the adult simulator is told for every conversation")
    ap.add_argument("--model", default=None, help="tr*: a merged trained model; tr = unsteered, tr_realgen / tr_realall = + its reality-bias schedule (--real-schedule) on generated tokens / all tokens")
    a = ap.parse_args()
    import torch
    import generate
    from generate import build_backend
    from policy_hf import format_prompt
    from rollout import AdultSimulator
    SFT025 = ROOT / "data/train_runs/sft_scale_0.25/merged"
    S = Steered(a.model if a.cond.startswith("tr") else str(SFT) if a.cond == "sft" else str(SFT025) if a.cond.startswith("sft025") else "Qwen/Qwen3.5-9B")
    fs = json.loads((OUT / "form_schedule.json").read_text()); FV = torch.load(OUT / "form_vectors.pt")["v"][fs["layer"]]
    rs = json.loads((OUT / a.real_schedule).read_text()); RV = torch.load(OUT / a.real_vectors)["v"][rs["layer"]]
    dyn = None
    GBS = 4 if "gemma" in str(a.model).lower() else None   # gemma-4-12B HF OOMs on large batches of long contexts
    if a.cond == "loreft":                       # LoReFT register intervention + reality bias (generated tokens)
        from register_steer import attach_loreft
        attach_loreft(S, ROOT / "data/train_runs/loreft/loreft.pt")
    if a.cond == "multi":                        # routed per-construct ToM steering (answer position only) + form (gen)
        M = OUT / "multi"; mv, rt = torch.load(M / "vectors.pt"), torch.load(M / "router.pt")
        msch = json.loads((M / "schedule.json").read_text())
    if a.cond == "bipo":
        fs = json.loads((OUT / "form_schedulebipo_.json").read_text()); FV = torch.load(OUT / "bipo_vectors.pt")["v"][fs["layer"]]
        for sb in fs["schedule"].values():
            sb["alpha"] = sb["alpha"] * a.bipo_scale
    if a.cond == "sft025_real":                  # SFT x0.25 + its OWN reality-bias schedule (calibrated on that model)
        rs = json.loads((OUT / "schedule_sft025_.json").read_text())
    if a.cond in ("tr_realgen", "tr_realall"):
        dyn = DynSteer(S, [(rs["layer"], RV, "gen" if a.cond == "tr_realgen" else "all", None)])
    if a.cond in ("loreft", "bipo", "multi", "sft025_real"):
        specs = [(rs["layer"], RV, "gen", None)] if a.cond != "multi" else []
        if a.cond in ("bipo", "multi"):
            specs = [(fs["layer"], FV, "gen", None)] + specs
        dyn = DynSteer(S, specs) if specs else None
    if a.cond in ("all", "gen", "pid", "cap"):
        band = cap_band(S, fs["layer"], FV) if a.cond == "cap" else None
        fmode = {"all": "all", "gen": "gen", "pid": "gen", "cap": "cap"}[a.cond]
        rmode = "all" if a.cond == "all" else "gen"
        dyn = DynSteer(S, [(fs["layer"], FV, fmode, (band["lo"], band["hi"]) if band else None), (rs["layer"], RV, rmode, None)])
    ds = json.loads((ROOT / "data/seeds/dialogue_seeds.json").read_text())["eng"]
    seeds_by_bin = {b: [x["text"] if isinstance(x, dict) else x for x in ds.get(b, [])] for b in BINS}
    adult_be, _ = build_backend(a.adult_backend, temperature=0.8)
    adult = AdultSimulator(adult_be, seeds_by_bin)
    tgt = gold_target(); slots = pick_slots(a.n_conv, a.seed)
    if a.fixed_context:                      # 2026-10-22: one pooled set of prefixes, replayed at every requested age
        pool = [s for cb in BINS for s in slots[cb]]
        slots = {b: pool for b in BINS}
    convs = []
    for b in BINS:
        for i, s in enumerate(slots[b]):
            convs.append({"id": f"{b}_{i}", "bin": b, "slot_id": s["slot_id"], "activity": s.get("activity"),
                          "ctx": [dict(role=t["role"], text=t["text"]) for t in s["context"]], "start": len(s["context"]),
                          "alpha_form": fs["schedule"][b]["alpha"], "rng": random.Random(f"{a.seed}:{b}:{i}"), "probe": None})
    for t in range(a.turns):
        for b in BINS:
            cs = [c for c in convs if c["bin"] == b]
            prompts = []
            for c in cs:
                system = generate.build_replay_system_prompt(b, "eng", "baseline", c["ctx"], c["activity"])
                prompts.append(format_prompt(S.tok, system, generate._replay_messages(c["ctx"], "eng"), a.thinking))
            ra = (rs["schedule"].get(b) or {}).get("alpha", 0.0) or 0.0
            if a.cond == "multi":
                S.set_multi(mv["layer"], rt, mv["v"], {k: msch[k][b]["alpha"] for k in msch}, gen_only=True)
            if dyn and a.cond in ("loreft", "sft025_real", "tr_realgen", "tr_realall"):
                dyn.alpha[0] = [ra for _ in cs]
            elif dyn and a.cond in ("bipo", "multi"):
                dyn.alpha[0] = [fs["schedule"][b]["alpha"] for _ in cs]
                if a.cond == "bipo":
                    dyn.alpha[1] = [ra for _ in cs]
            elif dyn:
                dyn.alpha[0] = [c["alpha_form"] for c in cs]
                dyn.alpha[1] = [ra for _ in cs]
            ph = {}
            if a.cond == "tr_sched":         # static per-age schedule on every position (= Saxe / steered replay); trace = reasoning pass only
                specs = [(rs["layer"], RV, ra)] if ra else []
                S.set_steers(specs)
                if a.steer_phase == "trace":
                    ph = {"specs_trace": specs, "specs_answer": []}
            if a.thinking:                   # reasoning arm: trace pass then answer; one batch so DynSteer's per-row alphas line up
                outs, trs = S.generate_think(prompts, max_new_tokens=96, temperature=1.0, bs=GBS or len(prompts), trace_cap=256, **ph)
            else:
                outs, trs = S.generate(prompts, max_new_tokens=96, temperature=1.0, bs=GBS or len(prompts)), [None] * len(prompts)
            for c, o, tr in zip(cs, outs, trs):
                txt = o.strip() or "..."
                c["ctx"].append({"role": "child", "text": txt, "turn": t, "alpha_form": c["alpha_form"], **({"trace": tr} if tr is not None else {})})
                if c["probe"] is not None and c["probe"].get("answer") is None:
                    c["probe"]["answer"] = txt; c["probe"]["label"] = classify(txt, c["probe"]["story"])
                if a.cond == "pid":
                    recent = [len(m["text"].split()) for m in c["ctx"][c["start"]:] if m["role"] == "child"][-2:]
                    L = statistics.mean(recent)
                    a0 = fs["schedule"][b]["alpha"]
                    c["alpha_form"] = max(0.0, min(2 * a0, c["alpha_form"] * math.exp(a.k * (L - tgt[b]) / tgt[b])))

        def adult_turn(c):
            if t + 1 == a.probe_at:
                st = probe_story(c["rng"])
                c["probe"] = {"story": st, "answer": None}
                return f"Hey, can I tell you a little story? {st['story']} {st['question']}"
            hist = []
            for m in c["ctx"][-10:]:
                hist.append({"role": "assistant" if m["role"] == "child" else "user", "content": m["text"]})
            try:
                return adult.turn(hist, a.adult_bin if a.fixed_context else c["bin"], "eng", t, c["rng"]).strip() or "Mm-hm. And then?"
            except Exception as e:  # noqa: BLE001
                return "Mm-hm. And then?"
        if t < a.turns - 1:
            with ThreadPoolExecutor(max_workers=12) as ex:
                replies = list(ex.map(adult_turn, convs))
            for c, r in zip(convs, replies):
                c["ctx"].append({"role": "adult", "text": r, "turn": t})
        print(f"[freechat-{a.cond}] turn {t + 1}/{a.turns} done", flush=True)
    od = FC / (a.name or a.cond); od.mkdir(parents=True, exist_ok=True)
    with (od / "convs.jsonl").open("w", encoding="utf-8") as f:
        for c in convs:
            pr = c["probe"]
            f.write(json.dumps({"id": c["id"], "bin": c["bin"], "slot_id": c["slot_id"], "activity": c["activity"], "start": c["start"],
                                "turns": c["ctx"], "probe": ({"story": pr["story"]["story"], "question": pr["story"]["question"],
                                                              "answer": pr["answer"], "label": pr["label"]} if pr else None)},
                               ensure_ascii=False) + "\n")
    print(f"[freechat-{a.cond}] wrote {len(convs)} conversations")


if __name__ == "__main__":
    main()
