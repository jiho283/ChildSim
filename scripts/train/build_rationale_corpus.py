#!/usr/bin/env python3
"""Rationale filter (paper Eq. 2): which CHILDES pairs a thought formed from the preceding conversation alone could lead to.

For every SFT (or dev) pair (context c, child turn y) the filter model (Qwen3.5-9B) writes K answer-blind candidate thoughts
z_k from c alone (rationale_probe.FILTER_TEMPLATE, sampled at temperature 1.0), and each is scored by teacher forcing

    S_k = log p(y | c, z_k)        against        S_empty = log p(y | c)

The pair is kept iff max_k S_k > S_empty; a rejected pair keeps its row with an EMPTY trace and trace_rejected=true.
Output: data/train_sft/rationale/long_neutral/eng/{,dev_}shardNN.jsonl (the rows of the SFT corpus at the per-bin cap,
with trace = the best candidate, trace_rejected, trace_dS). build_gold_rationale_corpus.py copies these rows and flags.

SCORING MEMORY. vLLM's prompt_logprobs materialises float32 [positions x vocab] for the WHOLE prompt, and only the gold
rows are needed, so scoring batches are packed by prompt tokens (--score-token-budget) and the rare long prompt (0.2% of
slots exceed 1,536 tokens) is left-truncated with `trace_truncated` recorded.

  python scripts/train/build_rationale_corpus.py --model Qwen/Qwen3.5-9B --shard 0 --num-shards 8
"""
from __future__ import annotations

import argparse
import json
import os
import random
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
from rationale_probe import ANNOTATOR_SYSTEM, FILTER_ARM, FILTER_TEMPLATE, _clean, overlap  # noqa: E402

BINS = ["2-3", "4", "5-6", "7-8", "9-10"]
LANG = "eng"


def load_corpus(per_bin_cap: int, seed: int, split: str = "sft") -> list[dict]:
    """The SFT corpus rows at the per-bin cap, sorted by slot id."""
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B", help="the filter model")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("-k", "--candidates", type=int, default=4, help="answer-blind candidates per pair (K)")
    ap.add_argument("--per-bin-cap", type=int, default=20000, help="rows per age bin (the SFT runs' cap)")
    ap.add_argument("--split", default="sft", choices=["sft", "dev"],
                    help="dev needs its own traces too -- otherwise dev loss measures a "
                         "no-trace condition that training never saw")
    ap.add_argument("--max-slots", type=int, default=None, help="smoke test")
    ap.add_argument("--strategy", default="baseline")
    ap.add_argument("--max-think", type=int, default=256)
    ap.add_argument("--len-cap", type=int, default=2048,
                    help="left-truncate a prompt longer than this (0.2%% of slots); recorded")
    ap.add_argument("--score-token-budget", type=int, default=12000,
                    help="prompt tokens per scoring batch. Memory is (tokens x vocab x 4B); the corpus median "
                         "prompt is ~300 tokens, so this packs ~40 prompts per batch at roughly 7 GB")
    ap.add_argument("--out-root", default="data/train_sft/rationale")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoTokenizer  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    llm = LLM(model=a.model, gpu_memory_utilization=a.gpu_memory_utilization,
              max_model_len=a.max_model_len, seed=a.seed, enable_chunked_prefill=False)

    slots = load_corpus(a.per_bin_cap, a.seed, a.split)
    if a.max_slots:
        slots = slots[:a.max_slots]
    slots = [s for i, s in enumerate(slots) if i % a.num_shards == a.shard]
    print(f"[build] shard {a.shard}/{a.num_shards}: {len(slots):,} slots x K={a.candidates}", flush=True)

    def cap(p: str) -> tuple[str, bool]:
        ids = tok(p, add_special_tokens=False).input_ids
        return (tok.decode(ids[-a.len_cap:]), True) if len(ids) > a.len_cap else (p, False)

    # ---- generation: answer-blind, K candidates per slot --------------------------------- #
    gen_prompts, meta = [], []
    for s in slots:
        ctx = s["context"][-12:]
        convo = "\n".join(f"{'Child' if t.get('role') == 'child' else 'Grown-up'}: {t.get('text','')}"
                          for t in ctx)
        sysmsg = generate.build_replay_system_prompt(
            s["age_bin"], LANG, a.strategy, s["context"], s.get("activity"))
        msgs = generate._replay_messages(s["context"], LANG)
        p_think, t1 = cap(format_prompt(tok, sysmsg, msgs, True))
        p_plain, t2 = cap(format_prompt(tok, sysmsg, msgs, False))
        gold = "\n".join(u.strip() for u in (s.get("gold_utts") or [s["gold"]]) if u.strip())
        meta.append({"slot": s, "p_think": p_think, "p_plain": p_plain, "gold": gold,
                     "truncated": t1 or t2, "traces": []})
        pr, _ = cap(format_prompt(tok, ANNOTATOR_SYSTEM,
                                  [{"role": "user", "content": FILTER_TEMPLATE.format(convo=convo)}], False))
        gen_prompts.append(pr)

    sp_gen = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=a.max_think, n=a.candidates)
    outs = llm.generate(gen_prompts, sp_gen)
    for m, o in zip(meta, outs):
        m["traces"] = [_clean(c.text) for c in o.outputs]

    # ---- scoring: S_k per candidate + S_empty -------------------------------------------- #
    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    sc_prompts, sc_idx = [], []
    for si, m in enumerate(meta):
        for j, tr in enumerate(m["traces"]):
            p, _ = cap(m["p_think"] + tr + "</think>\n\n" + m["gold"])
            sc_prompts.append(p); sc_idx.append((si, j))
        p, _ = cap(m["p_plain"] + m["gold"])
        sc_prompts.append(p); sc_idx.append((si, -1))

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

    for (si, j), o in zip(sc_idx, souts):
        m = meta[si]
        n_gold = len(tok(m["gold"], add_special_tokens=False).input_ids)
        lps = (o.prompt_logprobs or [])[-n_gold:] if n_gold else []
        s = sum(max(v.logprob for v in d.values()) for d in lps if d)
        if j < 0:
            m["S_empty"] = s
        else:
            m.setdefault("S", {})[j] = s

    # ---- selection, reject -> EMPTY trace (slot kept) ------------------------------------ #
    out_root = Path(a.out_root)
    st = Counter()
    dS_kept = []
    d = out_root / FILTER_ARM / "eng"; d.mkdir(parents=True, exist_ok=True)
    tag = "" if a.split == "sft" else f"{a.split}_"
    with (d / f"{tag}shard{a.shard:02d}.jsonl").open("w", encoding="utf-8") as w:
        for m in meta:
            s_empty = m.get("S_empty")
            S = m.get("S") or {}
            cands = m["traces"]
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
            row["trace_arm"] = FILTER_ARM
            row["trace_dS"] = round(dS, 3)
            row["trace_rejected"] = not keep
            row["trace_truncated"] = m["truncated"]
            row["trace_overlap"] = round(overlap(trace, m["gold"]), 3) if trace else 0.0
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
            st["n"] += 1
            st["rejected"] += 0 if keep else 1
            st["truncated"] += 1 if m["truncated"] else 0
            if keep:
                dS_kept.append(dS)

    med = statistics.median(dS_kept) if dS_kept else 0.0
    summary = {"n": st["n"], "empty_trace_rate": st["rejected"] / max(st["n"], 1),
               "dS_median": med, "truncated_rate": st["truncated"] / max(st["n"], 1)}
    print(f"\n[build] shard {a.shard} done: {summary}")
    (out_root / f"_summary_shard{a.shard:02d}.json").write_text(
        json.dumps({"model": a.model, "k": a.candidates, "slots": len(meta),
                    "arms": {FILTER_ARM: summary}}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
