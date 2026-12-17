#!/usr/bin/env python3
"""Exp 10 data build: ANSWER-CONDITIONED rationales -- the annotator SEES the child's real next
turn and writes the thought that leads to exactly those words.

Why (2026-09-21 demo audit): the Exp 8/9 traces are answer-BLIND (K candidates from the context
alone, the gold used only to SELECT one by log p(u*|h,r)). At inference the trace and the turn
came out decoupled -- the trace plans "I'll tell Mommy about the paper airplane" and the turn is
`I thought you only wanted this plastic`. filter_rationale_corpus.py measured why: a wrong-answer
commitment is rejected 28.9% vs 21.1% for a matching one (the selector barely sees it), and on the
1-2 token golds that are 38% of the corpus, log p barely moves. This build removes the selection
problem at the source: the trace is written FOR the turn.

Row set is IDENTICAL to KEEP long_neutral by construction: we read that corpus's rows, copy its
slot ids and its `trace_rejected` flags, and write a gold-conditioned trace only where KEEP kept
one. sft.py --drop-rejected --train-cap 68177 then trains on the same rows as KEEP and CTRL, so
the arm contrast is the trace source and nothing else.

Leak control: K=2 candidates, keep the one with the LOWER content-word overlap with the gold
(a trace that merely quotes the turn is the degenerate solution). Overlap is recorded, not
filtered -- a trace about juice for a gold `juice` is legitimate.

  python scripts/train/build_gold_rationale_corpus.py --shard 0 --num-shards 2 --split sft
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent)); sys.path.insert(0, str(_HERE))
from policy_hf import format_prompt  # noqa: E402
from rationale_probe import ANNOTATOR_SYSTEM, _clean, overlap, _stage_block, _stage_block_trunc  # noqa: E402

TEMPLATE = (
    "<conversation>\n{convo}\n</conversation>\n\n"
    "The child's next words are:\n<next>\n{gold}\n</next>\n\n{stage}"
    "Write the thought that leads the child to say exactly that -- what is going through their "
    "head just before those words, so that those words, and no more than those words, follow "
    "naturally. If the child says very little, the thought should explain why little is what "
    "comes out (not interested, distracted, did not follow, just agreeing, busy with something). "
    "Write it in the child's own first person (I / my / me). Five or six lines, step by step, in "
    "plain grown-up wording. One thought per line. Rules: never write the child's next words "
    "themselves, not even as the last line, and do not paraphrase them; do not summarise or repeat "
    "what was already said in the conversation above; stay INSIDE the child's head -- no outside "
    "commentary such as 'my mind is too young', 'the intention is', 'I am distracted so I say'; "
    "end on the feeling or wish that makes the words come out, not on the words.")

_META = ("my mind is", "my brain is too", "the intention", "my intention is", "i am too young", "too young to",
         "as a child", "a child my age", "my words", "these words", "the next words", "i will say", "i say")


def _dedup_gold_lines(trace: str, gold: str) -> str:
    """Drop trace lines that ARE the gold (leak) -- the same content words and nothing else."""
    g = overlap  # noqa: F841 - keep import used
    from rationale_probe import content_words
    gw = content_words(gold)
    out = []
    for ln in trace.split("\n"):
        cw = content_words(ln)
        if gw and cw and cw <= gw and len(cw) >= min(len(gw), 1) and len(ln.split()) <= len(gold.split()) + 3:
            continue
        out.append(ln)
    return "\n".join(out).strip()


def _meta_hits(trace: str) -> int:
    t = trace.lower()
    return sum(1 for m in _META if m in t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--source", default="data/train_sft/rationale/long_neutral",
                    help="the KEEP corpus whose rows and reject flags are copied")
    ap.add_argument("--out-root", default=None,
                    help="default: data/train_sft/rationale/gold_neutral | goldfull_neutral | goldtrunc_neutral by --stage")
    ap.add_argument("--stage", default="none", choices=["none", "full", "trunc"],
                    help="also tell the annotator where on the ToM ladder this child stands (Exp 9's FULL "
                         "block with hedges+negations, or the TRUNC block that lists only what the child has). "
                         "'none' = GOLD arm (answer-conditioned only)")
    ap.add_argument("--print-prompt", type=int, default=0, help="debug: print N rendered prompts and exit (no model)")
    ap.add_argument("--split", default="sft", choices=["sft", "dev"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("-k", "--candidates", type=int, default=3)
    ap.add_argument("--max-think", type=int, default=256)
    ap.add_argument("--max-slots", type=int, default=None, help="smoke test")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--len-cap", type=int, default=2048,
                    help="left-truncate the annotator prompt to this many tokens (a few slots have "
                         "contexts longer than the engine window; same rule as build_rationale_corpus)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.out_root is None:
        a.out_root = {"none": "data/train_sft/rationale/gold_neutral", "full": "data/train_sft/rationale/goldfull_neutral",
                      "trunc": "data/train_sft/rationale/goldtrunc_neutral"}[a.stage]
    arm_name = {"none": "gold_neutral", "full": "goldfull_neutral", "trunc": "goldtrunc_neutral"}[a.stage]
    stage_fn = {"none": lambda b: "", "full": _stage_block, "trunc": _stage_block_trunc}[a.stage]

    tag = "" if a.split == "sft" else "dev_"
    rows = []
    for f in sorted(Path(a.source, "eng").glob(f"{tag}shard*.jsonl")):
        if a.split == "sft" and f.name.startswith("dev_"):
            continue
        rows += [json.loads(l) for l in f.open(encoding="utf-8")]
    rows = [r for i, r in enumerate(rows) if i % a.num_shards == a.shard]
    if a.max_slots:
        rows = rows[:a.max_slots]
    todo = [i for i, r in enumerate(rows) if not r.get("trace_rejected")]
    print(f"[gold] {a.split} shard {a.shard}/{a.num_shards}: {len(rows):,} rows, "
          f"{len(todo):,} kept by KEEP -> generate; {len(rows)-len(todo):,} stay empty", flush=True)

    from transformers import AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if a.print_prompt:
        for i in todo[:a.print_prompt]:
            r = rows[i]; ctx = r["context"][-12:]
            convo = "\n".join(f"{'Child' if t.get('role') == 'child' else 'Grown-up'}: {t.get('text','')}" for t in ctx)
            gold = "\n".join(u.strip() for u in (r.get("gold_utts") or [r["gold"]]) if u.strip())
            print(f"===== [{r['age_bin']}] =====\n" + TEMPLATE.format(convo=convo, gold=gold, stage=stage_fn(r["age_bin"])))
        return
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    llm = LLM(model=a.model, gpu_memory_utilization=a.gpu_memory_utilization,
              max_model_len=a.max_model_len, seed=a.seed, enable_chunked_prefill=False)

    def cap(pr: str) -> tuple[str, bool]:
        ids = tok(pr, add_special_tokens=False).input_ids
        return (tok.decode(ids[-a.len_cap:]), True) if len(ids) > a.len_cap else (pr, False)

    prompts, golds, n_trunc = [], [], 0
    for i in todo:
        r = rows[i]
        ctx = r["context"][-12:]
        convo = "\n".join(f"{'Child' if t.get('role') == 'child' else 'Grown-up'}: {t.get('text','')}" for t in ctx)
        gold = "\n".join(u.strip() for u in (r.get("gold_utts") or [r["gold"]]) if u.strip())
        golds.append(gold)
        pr, tr = cap(format_prompt(tok, ANNOTATOR_SYSTEM,
                                   [{"role": "user", "content": TEMPLATE.format(convo=convo, gold=gold, stage=stage_fn(r["age_bin"]))}], False))
        r["trace_truncated"] = tr; n_trunc += tr
        prompts.append(pr)
    sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=a.max_think, n=a.candidates)
    outs = llm.generate(prompts, sp)

    out_dir = Path(a.out_root, "eng"); out_dir.mkdir(parents=True, exist_ok=True)
    ovs, toks, n_empty_gen = [], [], 0
    for i, o, gold in zip(todo, outs, golds):
        cands = [_dedup_gold_lines(_clean(c.text), gold) for c in o.outputs]
        cands = [c for c in cands if c.strip() and len(c.split("\n")) >= 2]
        if not cands:
            n_empty_gen += 1
            rows[i]["trace"] = ""; rows[i]["trace_rejected"] = True; rows[i]["trace_reject_reason"] = "empty_generation"
            continue
        # pick: fewest outside-view phrases first, then lowest leak (overlap), then first
        scored = sorted(((_meta_hits(c), overlap(c, gold), j, c) for j, c in enumerate(cands)), key=lambda x: (x[0], x[1], x[2]))
        _, ov, _, best = scored[0]
        rows[i]["trace"] = best
        rows[i]["trace_overlap_candidates"] = [round(s[1], 3) for s in scored]
        rows[i]["trace_meta_hits"] = scored[0][0]
        ovs.append(ov); toks.append(len(tok(best, add_special_tokens=False).input_ids))
    for r in rows:
        r["blind_trace_dS"] = r.pop("trace_dS", None)
        r["trace_arm"] = arm_name
        if r.get("trace_rejected"):
            r["trace"] = ""
        r["trace_tok"] = len(tok(r["trace"], add_special_tokens=False).input_ids) if r["trace"] else 0
        r["trace_overlap"] = round(overlap(r["trace"], r["gold"]), 3) if r["trace"] else 0.0
    with (out_dir / f"{tag}shard{a.shard:02d}.jsonl").open("w", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"model": a.model, "k": a.candidates, "stage": a.stage, "split": a.split, "rows": len(rows), "generated": len(todo),
            "empty_generation": n_empty_gen, "prompt_truncated": n_trunc,
            "overlap_median": statistics.median(ovs) if ovs else None,
            "overlap_share_gt_0.5": (sum(v > 0.5 for v in ovs) / len(ovs)) if ovs else None,
            "trace_tok_median": statistics.median(toks) if toks else None}
    Path(a.out_root, f"_summary_{a.split}_shard{a.shard:02d}.json").write_text(json.dumps(summ, indent=1))
    print(f"[gold] done: {summ}", flush=True)


if __name__ == "__main__":
    main()
