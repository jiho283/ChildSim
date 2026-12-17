#!/usr/bin/env python3
"""GOLD (answer-conditioned) rationales written by ANOTHER model through HF transformers -- for families vLLM 0.19.1
cannot load (gemma-4). Same annotator system prompt, same TEMPLATE, same K=3 candidates at temperature 1.0, same pick rule
(fewest outside-view phrases, then lowest gold overlap), same gold-line dedup, same 2048-token left truncation as
build_gold_rationale_corpus.py; the row set and reject flags are inherited from the Qwen GOLD corpus exactly as that corpus
inherited them from KEEP. Only the rows in --slots-file are annotated (the 30k CHILDES rows the AT2s recipe trains on).

  CUDA_VISIBLE_DEVICES=0 python scripts/train/build_gold_rationale_hf.py --model google/gemma-4-12b-it --shard 0 --num-shards 4
"""
from __future__ import annotations

import argparse, json, statistics, sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent)); sys.path.insert(0, str(_HERE))
from policy_hf import format_prompt  # noqa: E402
from rationale_probe import ANNOTATOR_SYSTEM, _clean, overlap  # noqa: E402
from build_gold_rationale_corpus import TEMPLATE, _dedup_gold_lines, _meta_hits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", default="data/train_sft/rationale/gold_neutral")
    ap.add_argument("--slots-file", default="data/steer/kl/subset.json")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("-k", "--candidates", type=int, default=3)
    ap.add_argument("--max-think", type=int, default=256)
    ap.add_argument("--len-cap", type=int, default=2048)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tp", type=int, default=1, help="vllm: tensor parallel size (Qwen3.5-27B on A6000s: 2)")
    ap.add_argument("--split", default="sft", choices=["sft", "dev"], help="dev: annotate the source's dev_shard*.jsonl rows (no slot filter)")
    ap.add_argument("--engine", default="hf", choices=["hf", "vllm"],
                    help="vllm: needs a vLLM that knows the architecture (gemma-4 unified: the vllm30cu129 venv)")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    pre = "dev_" if a.split == "dev" else ""
    rows = [json.loads(l) for f in sorted(Path(a.source, "eng").glob(f"{pre}shard*.jsonl")) for l in f.open(encoding="utf-8")]
    if a.split == "sft":
        sub = set(json.loads(Path(a.slots_file).read_text()))
        rows = [r for r in rows if r["slot_id"] in sub]
    rows = [r for i, r in enumerate(rows) if i % a.num_shards == a.shard]
    todo = [i for i, r in enumerate(rows) if not r.get("trace_rejected") in (True, "True")]
    print(f"[gold-hf] shard {a.shard}/{a.num_shards}: {len(rows):,} rows, {len(todo):,} to annotate", flush=True)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    m = None if a.engine == "vllm" else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    eos = [i for i in [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>"), tok.convert_tokens_to_ids("<|im_end|>")]
           if isinstance(i, int) and i >= 0 and i != tok.unk_token_id]
    prompts, golds = [], []
    for i in todo:
        r = rows[i]; ctx = r["context"][-12:]
        convo = "\n".join(f"{'Child' if t.get('role') == 'child' else 'Grown-up'}: {t.get('text', '')}" for t in ctx)
        gold = "\n".join(u.strip() for u in (r.get("gold_utts") or [r["gold"]]) if u.strip()); golds.append(gold)
        pr = format_prompt(tok, ANNOTATOR_SYSTEM, [{"role": "user", "content": TEMPLATE.format(convo=convo, gold=gold, stage="")}], False)
        ids = tok(pr, add_special_tokens=False).input_ids
        r["trace_truncated"] = len(ids) > a.len_cap
        prompts.append(tok.decode(ids[-a.len_cap:]) if len(ids) > a.len_cap else pr)
    outs = []
    if a.engine == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096, seed=a.seed,
                  tensor_parallel_size=a.tp)
        res = llm.generate(prompts, SamplingParams(n=a.candidates, temperature=1.0, top_p=1.0, max_tokens=a.max_think, seed=a.seed))
        outs = [[c.text for c in o.outputs] for o in res]
    for s in (range(0) if a.engine == "vllm" else range(0, len(prompts), a.bs)):
        enc = tok(prompts[s:s + a.bs], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=a.max_think, do_sample=True, temperature=1.0, top_p=1.0,
                           num_return_sequences=a.candidates, eos_token_id=eos, pad_token_id=tok.pad_token_id)
        txt = [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True) for x in g]
        outs += [txt[j:j + a.candidates] for j in range(0, len(txt), a.candidates)]
        if (s // a.bs) % 100 == 0:
            print(f"  {s + a.bs}/{len(prompts)}", flush=True)
    ovs, toks, n_empty = [], [], 0
    for i, cands, gold in zip(todo, outs, golds):
        cands = [_dedup_gold_lines(_clean(c), gold) for c in cands]
        cands = [c for c in cands if c.strip() and len(c.split("\n")) >= 2]
        if not cands:
            n_empty += 1; rows[i].update(trace="", trace_rejected=True, trace_reject_reason="empty_generation"); continue
        scored = sorted(((_meta_hits(c), overlap(c, gold), j, c) for j, c in enumerate(cands)), key=lambda x: (x[0], x[1], x[2]))
        rows[i].update(trace=scored[0][3], trace_overlap_candidates=[round(x[1], 3) for x in scored], trace_meta_hits=scored[0][0],
                       trace_rejected=False)
        ovs.append(scored[0][1]); toks.append(len(tok(scored[0][3], add_special_tokens=False).input_ids))
    for r in rows:
        r["trace_arm"] = "gold_" + a.model.split("/")[-1]
        if r.get("trace_rejected") in (True, "True"):
            r["trace"] = ""
        r["trace_tok"] = len(tok(r["trace"], add_special_tokens=False).input_ids) if r["trace"] else 0
        r["trace_overlap"] = round(overlap(r["trace"], r["gold"]), 3) if r["trace"] else 0.0
    od = Path(a.out_root, "eng"); od.mkdir(parents=True, exist_ok=True)
    with (od / f"{pre}shard{a.shard:02d}.jsonl").open("w", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"model": a.model, "k": a.candidates, "rows": len(rows), "generated": len(todo), "empty_generation": n_empty,
            "overlap_median": statistics.median(ovs) if ovs else None, "trace_tok_median": statistics.median(toks) if toks else None}
    Path(a.out_root, f"_summary_{a.split}_shard{a.shard:02d}.json").write_text(json.dumps(summ, indent=1)); print("[gold-hf] done", summ, flush=True)


if __name__ == "__main__":
    main()
