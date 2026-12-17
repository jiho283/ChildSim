#!/usr/bin/env python3
"""Exp 8 data build: four rationale-supervised training corpora, one per (Length x Style) arm.

  M1 short_neutral   M2 long_neutral   M3 short_child   M4 long_child

Each arm gets its OWN trace for every slot; the slots themselves are IDENTICAL across arms.
That is the point -- the ladder principle in this repo is that nothing differs between arms
except the arm, and a per-arm reject that DROPPED slots would break it: measured on 400 slots,
each config individually accepts ~66-69% but all four accept the same slot only 52.2% of the
time, with pairwise agreement 82.8-87.2%. Dropping would leave M1 and M4 trained on sets that
differ on ~15% of slots, and a difference in the results could then be the data rather than the
trace form. So a rejected slot keeps its (h, u) pair and gets an EMPTY trace instead -- which is
also the developmentally right answer (docs 3.3: a child who says `look Dad` did not deliberate).
The per-arm empty-trace rate is then a REPORTED NUMBER, not a silent filter.

PIPELINE per slot, per arm (docs/experiments/2026-09-14_synthetic_rationale_design.md 3):

    h --> K candidates, ANSWER-BLIND   (the annotator prompt never contains u*)
      --> S_i = log p(u* | h, r_i)     teacher forcing, exact
      --> argmax WITHIN this arm's config
      --> S_empty = log p(u* | h, empty);  best <= S_empty  =>  empty trace

SCORING MEMORY. vLLM's prompt_logprobs materialises float32 [positions x 152,064] for the WHOLE
prompt, and we only need the ~3 gold-token rows of it. That cost is what killed the engine three
times during the probe -- but the fix is not a smaller batch (it OOM'd at batch 1) and not a move
to HF: it is a cap on prompt LENGTH, and the corpus's context is short (median 58 tokens, 99th
398, and only 0.2% of slots exceed 1,536). So the budget is set generously and the rare long slot
is left-truncated with `trace_truncated` recorded, because its S is then computed on a different h.

  python scripts/train/build_rationale_corpus.py --shard 0 --num-shards 8 --gpu 0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))
import generate  # noqa: E402
from policy_hf import format_prompt  # noqa: E402
from rationale_probe import (ANNOTATOR_SYSTEM, CONFIGS, _age_word, _clean,  # noqa: E402
                             _stage_block, _stage_block_trunc, content_words, overlap)

BINS = ["2-3", "4", "5-6", "7-8", "9-10"]
ALL_ARMS = [c["name"] for c in CONFIGS]
ARMS = list(ALL_ARMS)          # narrowed by --configs in main()


def load_corpus(per_bin_cap: int, seed: int, split: str = "sft") -> list[dict]:
    """The SFT corpus at the SAME cap M0 was trained on, so the arms are comparable to it."""
    by_bin: dict[str, list[dict]] = defaultdict(list)
    for f in sorted(Path(f"data/train_sft/{split}/eng").glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("age_bin") in BINS:
                by_bin[r["age_bin"]].append(r)
    rng = random.Random(seed)
    out = []
    for b in BINS:
        pool = by_bin[b]
        out += pool if len(pool) <= per_bin_cap else rng.sample(pool, per_bin_cap)
    out.sort(key=lambda r: r.get("slot_id") or "")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("-k", "--candidates", type=int, default=4, help="candidates PER ARM")
    ap.add_argument("--per-bin-cap", type=int, default=20000, help="matches the M0 SFT run")
    ap.add_argument("--split", default="sft", choices=["sft", "dev"],
                    help="dev needs its own traces too -- otherwise dev loss measures a "
                         "no-trace condition that training never saw")
    ap.add_argument("--max-slots", type=int, default=None, help="smoke test")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--strategy", default="baseline")
    ap.add_argument("--max-think", type=int, default=256)
    ap.add_argument("--len-cap", type=int, default=2048,
                    help="left-truncate a prompt longer than this (0.2% of slots); recorded")
    ap.add_argument("--score-token-budget", type=int, default=12000,
                    help="prompt tokens per scoring batch. Memory is (tokens x 152k x 4B), and "
                         "the corpus median prompt is ~300 tok, so this packs ~40/batch at "
                         "roughly 7 GB -- the probe's 1,536 was sized for a length distribution "
                         "that does not exist here")
    ap.add_argument("--out-root", default="data/train_sft/rationale")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", default=None,
                    help="comma-separated subset of the generation configs to build (default: "
                         "all). Adding a new config to rationale_probe.CONFIGS would otherwise "
                         "make every rebuild redo the corpora that already exist -- 5x the GPU "
                         "time for 1x the new data.")
    a = ap.parse_args()

    global ARMS
    sel = [x.strip() for x in (a.configs or "").split(",") if x.strip()] or list(ALL_ARMS)
    unknown = [x for x in sel if x not in ALL_ARMS]
    if unknown:
        ap.error(f"unknown --configs {unknown}; available: {ALL_ARMS}")
    ARMS = sel
    _CFGS = [c for c in CONFIGS if c["name"] in ARMS]

    from transformers import AutoTokenizer  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    llm = LLM(model=a.model, gpu_memory_utilization=a.gpu_memory_utilization,
              max_model_len=a.max_model_len, seed=a.seed, enable_chunked_prefill=False)

    slots = load_corpus(a.per_bin_cap, a.seed, a.split)
    if a.max_slots:
        slots = slots[:a.max_slots]
    slots = [s for i, s in enumerate(slots) if i % a.num_shards == a.shard]
    print(f"[build] shard {a.shard}/{a.num_shards}: {len(slots):,} slots x {len(ARMS)} arms "
          f"x K={a.candidates}", flush=True)

    def cap(p: str) -> tuple[str, bool]:
        ids = tok(p, add_special_tokens=False).input_ids
        return (tok.decode(ids[-a.len_cap:]), True) if len(ids) > a.len_cap else (p, False)

    # ---- generation: answer-blind, K per arm ------------------------------------------- #
    gen_prompts, gen_idx, meta = [], [], []
    for si, s in enumerate(slots):
        ctx = s["context"][-12:]
        convo = "\n".join(f"{'Child' if t.get('role') == 'child' else 'Grown-up'}: {t.get('text','')}"
                          for t in ctx)
        sysmsg = generate.build_replay_system_prompt(
            s["age_bin"], a.lang, a.strategy, s["context"], s.get("activity"))
        msgs = generate._replay_messages(s["context"], a.lang)
        p_think, t1 = cap(format_prompt(tok, sysmsg, msgs, True))
        p_plain, t2 = cap(format_prompt(tok, sysmsg, msgs, False))
        gold = "\n".join(u.strip() for u in (s.get("gold_utts") or [s["gold"]]) if u.strip())
        meta.append({"slot": s, "p_think": p_think, "p_plain": p_plain, "gold": gold,
                     "truncated": t1 or t2, "traces": {c: [] for c in ARMS}})
        for cfg in _CFGS:
            pr, _ = cap(format_prompt(tok, ANNOTATOR_SYSTEM,
                                      [{"role": "user", "content": cfg["template"].format(
                                          convo=convo, age=_age_word(s["age_bin"]),
                                          stage=_stage_block(s["age_bin"]),
                                          stage_trunc=_stage_block_trunc(s["age_bin"]))}], False))
            gen_prompts.append(pr)
            gen_idx.append((si, cfg["name"]))

    sp_gen = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=a.max_think, n=a.candidates)
    outs = llm.generate(gen_prompts, sp_gen)
    for (si, arm), o in zip(gen_idx, outs):
        meta[si]["traces"][arm] = [_clean(c.text) for c in o.outputs]

    # ---- scoring: S_i per candidate + S_empty ------------------------------------------ #
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    sc_prompts, sc_idx = [], []
    for si, m in enumerate(meta):
        for arm in ARMS:
            for j, tr in enumerate(m["traces"][arm]):
                p, _ = cap(m["p_think"] + tr + "</think>\n\n" + m["gold"])
                sc_prompts.append(p); sc_idx.append((si, arm, j))
        p, _ = cap(m["p_plain"] + m["gold"])
        sc_prompts.append(p); sc_idx.append((si, "", -1))

    lens = [len(tok(p, add_special_tokens=False).input_ids) for p in sc_prompts]
    souts, batch, used, done = [], [], 0, 0
    for p, n_t in zip(sc_prompts, lens):
        if batch and used + n_t > a.score_token_budget:
            souts += llm.generate(batch, sp_score); done += len(batch); batch, used = [], 0
            if done % 20000 < len(souts):
                print(f"[build] scored {done:,}/{len(sc_prompts):,}", flush=True)
        batch.append(p); used += n_t
    if batch:
        souts += llm.generate(batch, sp_score)
    print(f"[build] scored {len(souts):,}/{len(sc_prompts):,}", flush=True)

    for (si, arm, j), o in zip(sc_idx, souts):
        m = meta[si]
        n_gold = len(tok(m["gold"], add_special_tokens=False).input_ids)
        lps = (o.prompt_logprobs or [])[-n_gold:] if n_gold else []
        s = sum(max(v.logprob for v in d.values()) for d in lps if d)
        if j < 0:
            m["S_empty"] = s
        else:
            m.setdefault("S", {}).setdefault(arm, {})[j] = s

    # ---- per-arm selection, reject -> EMPTY trace (slot kept) --------------------------- #
    out_root = Path(a.out_root)
    stats = {arm: Counter() for arm in ARMS}
    dS_by_arm = defaultdict(list)
    writers = {}
    for arm in ARMS:
        d = out_root / arm / "eng"; d.mkdir(parents=True, exist_ok=True)
        tag = "" if a.split == "sft" else f"{a.split}_"
        writers[arm] = (d / f"{tag}shard{a.shard:02d}.jsonl").open("w", encoding="utf-8")

    for m in meta:
        s_empty = m.get("S_empty")
        for arm in ARMS:
            S = (m.get("S") or {}).get(arm, {})
            cands = m["traces"][arm]
            best_j, best_s = None, None
            for j, sc in S.items():
                if best_s is None or sc > best_s:
                    best_j, best_s = j, sc
            keep = best_s is not None and s_empty is not None and best_s > s_empty
            trace = cands[best_j] if keep else ""
            dS = (best_s - s_empty) if (best_s is not None and s_empty is not None) else 0.0
            row = dict(m["slot"])
            row["trace"] = trace
            row["trace_tok"] = len(tok(trace, add_special_tokens=False).input_ids) if trace else 0
            row["trace_arm"] = arm
            row["trace_dS"] = round(dS, 3)
            row["trace_rejected"] = not keep
            row["trace_truncated"] = m["truncated"]
            row["trace_overlap"] = round(overlap(trace, m["gold"]), 3) if trace else 0.0
            writers[arm].write(json.dumps(row, ensure_ascii=False) + "\n")
            stats[arm]["n"] += 1
            stats[arm]["rejected"] += 0 if keep else 1
            stats[arm]["truncated"] += 1 if m["truncated"] else 0
            if keep:
                dS_by_arm[arm].append(dS)
    for w in writers.values():
        w.close()

    print(f"\n[build] shard {a.shard} done")
    print(f"  {'arm':16s}{'n':>8s}{'빈 트레이스':>12s}{'ΔS 중앙':>10s}{'절단':>8s}")
    summary = {}
    for arm in ARMS:
        st = stats[arm]
        med = statistics.median(dS_by_arm[arm]) if dS_by_arm[arm] else 0.0
        print(f"  {arm:16s}{st['n']:8d}{st['rejected']/max(st['n'],1):12.1%}{med:10.2f}"
              f"{st['truncated']/max(st['n'],1):8.1%}")
        summary[arm] = {"n": st["n"], "empty_trace_rate": st["rejected"] / max(st["n"], 1),
                        "dS_median": med, "truncated_rate": st["truncated"] / max(st["n"], 1)}
    (out_root / f"_summary_shard{a.shard:02d}.json").write_text(
        json.dumps({"model": a.model, "k": a.candidates, "slots": len(meta),
                    "arms": summary}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
