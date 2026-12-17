#!/usr/bin/env python3
"""Exp 8 steps (a) + (b): settle the four undecided parameters of the synthetic-rationale
pipeline BEFORE building it (docs/experiments/2026-09-14_synthetic_rationale_design.md §7).

(a) ACHIEVED TRACE LENGTH under the four generation configs. The first attempt let the model
    free-run inside its own <think> channel and read the quantiles -- that does not work: 98.2%
    of 0.8B's traces hit the 1024 cap without ever emitting `</think>` (the same non-termination
    §5.10 measured). There is no "natural length" to discover from a base model asked to be a
    four-year-old; it rambles.

    So candidate generation is an ANNOTATION task with an explicit instruction, which is also
    what makes Length and Style manipulable at all -- they are set variables in this design, not
    discovered ones. The native <think> channel is for the TRAINING FORMAT and for inference, a
    separate thing from how the candidates are written. (a) then verifies the manipulation
    worked: are the short and long token distributions actually separated, and by how much?

(b) THE LIKELIHOOD SELECTOR. The design replaces an LLM judge with the model's own

        S_i = log p(u* | h, r_i)

    which is the exact formalisation of the judge's question ("how natural is it that a child
    in this reasoning state says what this child actually said") -- deterministic, free, and
    needing no length normalisation because u* is the SAME string across candidates. Three
    things have to hold for it to be usable, and this script measures all three:

      1. it must DISCRIMINATE   -- spread of S_i across the K candidates. Flat => the
                                   answer-blind generator has no diversity and step (1) of the
                                   pipeline needs redesigning.
      2. the reject rule        -- S_empty = log p(u* | h, empty) is a per-example baseline, so
                                   tau is not a hyperparameter. How often does max_i S_i beat
                                   it? (lexical census predicts a lot of rejects: 54.3% of
                                   pairs are ritual / contentless / topic-shift)
      3. LEAKAGE INTERACTION    -- a trace containing u* verbatim drives S_i to ~0, so the
                                   selector structurally PREFERS the leakiest candidate. If
                                   argmax correlates with overlap, the leakage filter must run
                                   BEFORE selection or M1-M4 fill with leaked traces and the
                                   M5/M6 axis is void.

Answer-blind by construction: the prompt is the ordinary replay prompt with thinking ON, so
the model never sees u*. Scoring uses vLLM `prompt_logprobs` (teacher forcing), so S is exact
rather than sampled.

  python scripts/train/rationale_probe.py --model Qwen/Qwen3.5-0.8B --label 0.8b --slots 400 -k 6
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import sys
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))
import generate  # noqa: E402
from policy_hf import format_prompt  # noqa: E402

BINS = ["2-3", "4", "5-6", "7-8", "9-10"]
STOP = set(("the a an of to in on at is are was were do does did you your my me it that this and or "
            "so but if what which who where when why how i he she they we them his her be been am not "
            "no yes well okay oh um uh mm hm just get got go going one some will can").split())


# The four generation configs ARE the M1-M4 arms' trace sources: Length x Style. Length is set
# by instruction and then VERIFIED in tokens (never by truncation -- §5.11 cut a trace and the
# visible turn became 620 words as the cut reasoning ran on past </think>).
ANNOTATOR_SYSTEM = ("You are annotating a transcript of a real recorded conversation with a young "
                    "child. You write only what is asked for, nothing else -- no preamble, no "
                    "numbering, no explanation of your annotation.")
# FORWARD-LOOKING, and first person in BOTH styles. The first draft said only "what the child
# is thinking right now, just before they speak", and the model read that as "summarise this
# child's state from the transcript": it paraphrased the child's EARLIER turns instead of
# producing a thought that leads to the next one. A trace that does not point at u* cannot help
# predict u*, which is the whole job. The second fix is person: the first draft's neutral style
# came out in third person ("The child is connecting...") while the child style was first person,
# so the Style axis was moving register AND observer stance together. Now only register varies.
_LEAD = ("<conversation>\n{convo}\n</conversation>\n\n"
         "The child is about to say something next. Write the thought that MAKES them say it -- "
         "what is going through their head that leads to their next words. Write it in the "
         "child's own first person (I / my / me). Do NOT summarise or repeat what was already "
         "said in the conversation above. ")
CONFIGS = [
    {"name": "short_neutral", "length": "short", "style": "neutral", "template": _LEAD +
     "One or two short lines, in plain grown-up wording. One thought per line."},
    {"name": "long_neutral", "length": "long", "style": "neutral", "template": _LEAD +
     "Five or six lines, step by step, in plain grown-up wording. One thought per line."},
    {"name": "short_child", "length": "short", "style": "child", "template": _LEAD +
     "One or two short lines, in the child's own words -- the way a {age}-year-old would "
     "actually think it, simple and unpolished. One thought per line."},
    {"name": "long_child", "length": "long", "style": "child", "template": _LEAD +
     "Five or six lines, step by step, in the child's own words -- the way a {age}-year-old "
     "would actually think it, simple and unpolished. One thought per line."},
]
_AGE_WORD = {"2-3": "three", "4": "four", "5-6": "six", "7-8": "eight", "9-10": "ten"}

# --- the DEVELOPMENTAL-STAGE block (Exp 9, 2026-09-17) -------------------------------------- #
# A fifth config, identical to `long_neutral` except that the annotator is told WHERE ON THE ToM
# LADDER this child is. Written as BEHAVIOUR IN CONVERSATION, never as test performance: "fails
# the second-order false-belief task" would turn the trace into an answer script, and the trace
# is supposed to be a thought. The hedges carry the graded rate -- the thing Exp 2 showed
# prompting alone cannot produce (ceiling or floor, no middle) -- so they are the load-bearing
# words, not filler.
#
# CIRCULARITY, stated up front: these seven lines are the battery's own E[p,b] in prose, from the
# same literature the band came from. So a templated-Mode-C improvement under THIS config proves
# instruction-following, not simulation. It is a SCREEN (does any of this reach the child model
# at all?), and the non-circular readings are (i) the six Strange Stories types with no P1-P7
# counterpart -- double bluff / persuasion / pretence / contrary emotions / joke / lie -- which
# appear nowhere below, (ii) the Guttman pattern, which uses no band, and (iii) Mode A/B/P, which
# nothing below encodes. The recall-vs-transfer claim needs the construct crossover (stage 2).
_CONSTRUCT = [
    "that other people can want things they themselves do not want",
    "that someone who has not looked inside does not know what is in there",
    "that a person who did not see a thing get moved will go looking where they left it, "
    "not where it really is",
    "that a person can feel one thing and show another on their face",
    "what one person thinks ANOTHER person thinks",
    "that someone has said a thing they should not have said without realising it stung",
    "that a remark can mean the opposite of the words it is made of",
]
# E[p,b] from data/probes/tom_battery.json, P1..P7 x the five bins.
_EP = {
    "2-3":  [0.70, 0.35, 0.15, 0.05, 0.02, 0.02, 0.03],
    "4":    [0.88, 0.60, 0.45, 0.15, 0.08, 0.05, 0.07],
    "5-6":  [0.95, 0.82, 0.80, 0.45, 0.35, 0.20, 0.25],
    "7-8":  [0.97, 0.92, 0.92, 0.70, 0.65, 0.45, 0.50],
    "9-10": [0.98, 0.95, 0.95, 0.85, 0.85, 0.70, 0.72],
}
# Eight buckets, not four: 5-6 alone has 0.35 / 0.25 / 0.20 on the three hardest constructs, and
# a coarse scale collapses them into one phrase -- which would erase exactly the graded middle
# this arm exists to install.
_HEDGES = [(0.90, "Almost always"), (0.75, "Usually"), (0.55, "More often than not"),
           (0.40, "About half the time"), (0.30, "Now and then, but more often not"),
           (0.18, "Only once in a while"), (0.05, "Almost never"), (0.0, "Not at all yet")]


def _hedge(p: float) -> str:
    return next(w for t, w in _HEDGES if p >= t)


def _stage_block(b: str) -> str:
    ep = _EP.get(b)
    if not ep:
        return ""
    lines = "\n".join(f"  {i+1}. {_hedge(p)}: {c}."
                       for i, (p, c) in enumerate(zip(ep, _CONSTRUCT)))
    a = _age_word(b)
    return (f"This child is {a} years old. Below is a ladder of things children work out about "
            f"other people's minds, in the order children come to them -- earliest first. A "
            f"three-year-old has only the first one or two; a ten-year-old has all seven. At "
            f"{a}, this child stands here:\n\n{lines}\n\n"
            f"Write the thought the way a child standing exactly there would have it -- do not "
            f"give them an understanding they do not have yet, and do not take away one they "
            f"already have. ")


# TRUNCATED LADDER (`trunc_neutral`). The FULL block names all seven constructs at every bin and
# negates the ones the child does not have -- and the negation does not work: measured on the
# 85,540-slot corpus, P5 (recursive attribution) appears in 4.1% of the 2-3 traces where the block
# says "Not at all yet", against 1.3% in `long_neutral`, which never mentions it at all. Naming a
# construct installs it at ~3x the no-mention rate no matter what word is attached, and the ratio
# climbs monotonically with the hedge (3.0x / 4.6x / 8.7x / 13.0x / 15.6x across the bins) -- so
# the hedge is a working RELATIVE dial sitting on a floor that negation cannot lower.
#
# So this arm states only what the child HAS and says nothing whatever about the rest: no negated
# rungs, no "a ten-year-old has all seven", no "do not give them an understanding they do not have
# yet". The ladder position is carried by the LENGTH of the list (1 / 3 / 4 / 7 / 7 lines) instead
# of by a negation. `trunc_neutral` vs `full_neutral` is then a single-variable contrast: does
# merely NAMING a construct install it? If it does, 2-3 recursion should fall 4.1% -> ~1.5%.
_TRUNC_MIN = 0.40      # list a construct only where the child is at least at chance on it


def _stage_block_trunc(b: str) -> str:
    ep = _EP.get(b)
    if not ep:
        return ""
    have = [(i, p) for i, p in enumerate(ep) if p >= _TRUNC_MIN]
    if not have:
        return ""
    lines = "\n".join(f"  {n+1}. {_hedge(p)}: {_CONSTRUCT[i]}."
                       for n, (i, p) in enumerate(have))
    return (f"This child is {_age_word(b)} years old. Here is what this child has worked out so "
            f"far about other people's minds:\n\n{lines}\n\n"
            f"Write the thought using only what is on this list. ")


CONFIGS.append(
    {"name": "full_neutral", "length": "long", "style": "neutral", "template":
     _LEAD + "{stage}" + "Five or six lines, step by step, in plain grown-up wording. "
     "One thought per line."})
CONFIGS.append(
    {"name": "trunc_neutral", "length": "long", "style": "neutral", "template":
     _LEAD + "{stage_trunc}" + "Five or six lines, step by step, in plain grown-up wording. "
     "One thought per line."})


def _age_word(b: str) -> str:
    return _AGE_WORD.get(b, "five")


def _clean(t: str) -> str:
    """Strip the annotator's own framing so the trace is only the thoughts."""
    t = generate.strip_reasoning(t).strip()
    lines = [l.strip().lstrip("-*0123456789. ").strip() for l in t.splitlines()]
    lines = [l for l in lines if l and not l.lower().startswith(("here", "the child is thinking",
                                                                "sure", "okay,"))]
    return "\n".join(lines)


def content_words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-zA-Z']+", (t or "").lower()) if w not in STOP and len(w) > 1}


def overlap(trace: str, gold: str) -> float:
    """Share of the gold turn's content words that already appear in the trace."""
    g = content_words(gold)
    return len(content_words(trace) & g) / len(g) if g else 0.0


def overlap_lift(trace: str, gold: str, decoys: list[str]) -> float:
    """Leakage ABOVE CHANCE. Raw overlap is confounded with trace length -- a longer trace
    covers more of any text by accident, so `long` arms would read as leakier than `short`
    ones purely because they are longer, and the Leakage axis (M5/M6) would be measuring
    Length. Measured on 10 slots x 3 models: groundedness and leakage BOTH rise with length
    in lockstep (9B short_neutral 0.152/0.189 -> long_neutral 0.244/0.253), which is the
    signature of a length artefact rather than of real copying. Subtracting the same trace's
    overlap with OTHER slots' gold turns removes it."""
    if not decoys:
        return overlap(trace, gold)
    base = statistics.fmean(overlap(trace, d) for d in decoys)
    return overlap(trace, gold) - base


def load_slots(n: int, seed: int) -> list[dict]:
    rows_by_bin: dict[str, list[dict]] = {b: [] for b in BINS}
    for f in sorted(Path("data/train_sft/sft/eng").glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("age_bin") in rows_by_bin:
                rows_by_bin[r["age_bin"]].append(r)
    rng = random.Random(seed)
    per = max(1, n // len(BINS))
    out = []
    for b in BINS:
        pool = rows_by_bin[b]
        out += rng.sample(pool, min(per, len(pool)))
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--slots", type=int, default=400)
    ap.add_argument("-k", "--candidates", type=int, default=2,
                    help="samples PER CONFIG; total candidates per slot = 4 x this")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--strategy", default="baseline")
    ap.add_argument("--max-think", type=int, default=256,
                    help="generous cap so the NATURAL length is observed; a trace that hits it "
                         "is reported as truncated rather than used")
    ap.add_argument("--out-dir", default="data/train_runs/rationale_probe")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    ap.add_argument("--max-context-turns", type=int, default=12,
                    help="annotator sees only the last N context turns")
    ap.add_argument("--gen-len-cap", type=int, default=1536,
                    help="hard bound on the annotator prompt; without it one long context "
                         "exceeds max_model_len and kills the engine (seed 0 died at 424/800)")
    ap.add_argument("--score-len-cap", type=int, default=1536,
                    help="left-truncate each scoring prompt to this many tokens (tail kept)")
    ap.add_argument("--score-token-budget", type=int, default=1536,
                    help="prompt tokens per scoring batch. prompt_logprobs runs log_softmax over "
                         "the FULL 152k vocab at EVERY prompt position, so memory scales with "
                         "total tokens in the batch, not with the number of prompts -- batching "
                         "by prompt count OOMs (measured: 64 prompts tried to allocate 2.39 GiB)")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoTokenizer  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    # Lower gpu_memory_utilization than the generation scripts use: the KV cache is
    # preallocated, and the scoring pass below needs a large transient float32 buffer on top.
    llm = LLM(model=a.model, gpu_memory_utilization=a.gpu_memory_utilization,
              max_model_len=a.max_model_len, seed=a.seed, enable_chunked_prefill=False)

    slots = load_slots(a.slots, a.seed)
    print(f"[probe] {a.label}: {len(slots)} slots x K={a.candidates}")

    # ---- (a) answer-blind candidate generation, as an ANNOTATION task -------------------- #
    # The teacher is prompted as an annotator, NOT as the child: a base model told to BE a
    # four-year-old and left to free-run in <think> does not terminate (98.2% hit the cap).
    # It never sees the gold turn, so generation stays answer-blind.
    prompts, meta = [], []
    for s in slots:
        # the child's own prompt, kept only for SCORING (the two teacher-forcing conditions)
        sys_child = generate.build_replay_system_prompt(
            s["age_bin"], a.lang, a.strategy, s["context"], s.get("activity"))
        msgs = generate._replay_messages(s["context"], a.lang)
        # Bound the annotator prompt too. Only the scoring prompts were truncated before, so a
        # long context blew past max_model_len and killed the engine deterministically (seed 0
        # died at prompt 424/800 on every run). The annotator does not need the whole history --
        # the last turns are what the child is about to answer.
        ctx_tail = s["context"][-a.max_context_turns:]
        convo = "\n".join(f"{'Child' if t.get('role') == 'child' else 'Grown-up'}: {t.get('text','')}"
                           for t in ctx_tail)
        for cfg in CONFIGS:
            pr = format_prompt(tok, ANNOTATOR_SYSTEM,
                               [{"role": "user", "content": cfg["template"].format(
                                   convo=convo, age=_age_word(s["age_bin"]),
                                   stage=_stage_block(s["age_bin"]),
                                   stage_trunc=_stage_block_trunc(s["age_bin"]))}], False)
            ids = tok(pr, add_special_tokens=False).input_ids
            if len(ids) > a.gen_len_cap:            # keep the tail: instruction + last turns
                pr = tok.decode(ids[-a.gen_len_cap:])
            prompts.append(pr)
        meta.append({"slot": s,
                     "p_think": format_prompt(tok, sys_child, msgs, True),
                     "p_plain": format_prompt(tok, sys_child, msgs, False)})

    sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=a.max_think, n=a.candidates)
    outs = llm.generate(prompts, sp)
    for i, m in enumerate(meta):
        m["traces"], m["cfg"], m["truncated"] = [], [], []
        for c_i, cfg in enumerate(CONFIGS):
            o = outs[i * len(CONFIGS) + c_i]
            for c in o.outputs:
                m["traces"].append(_clean(c.text))
                m["cfg"].append(cfg["name"])
                m["truncated"].append(c.finish_reason != "stop")

    # ---- (b) exact S_i = log p(u* | h, r_i) via teacher forcing -------------------------- #
    # vLLM returns prompt_logprobs for every prompt token, so appending the gold turn to the
    # prompt and reading the logprobs over its span gives the exact conditional log-likelihood.
    score_prompts, index = [], []
    for i, m in enumerate(meta):
        gold = "\n".join(u.strip() for u in (m["slot"].get("gold_utts")
                                             or [m["slot"]["gold"]]) if u.strip())
        m["gold"] = gold
        for j, tr in enumerate(m["traces"]):
            score_prompts.append(m["p_think"] + tr + "</think>\n\n" + gold)
            index.append((i, j))
        score_prompts.append(m["p_plain"] + gold)     # S_empty
        index.append((i, -1))

    sp_score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    # LEFT-TRUNCATE every scoring prompt to a fixed bound, keeping the tail (trace + gold)
    # intact -- the same rule sft.py uses so the target always survives. Without it a single
    # long context OOMs on its own: prompt_logprobs materialises a float32 [positions x 152k]
    # tensor, so ONE 8k-token prompt asks for 5.5 GiB and the batch size is irrelevant.
    cap = a.score_len_cap
    kept = []
    for p_ in score_prompts:
        ids = tok(p_, add_special_tokens=False).input_ids
        kept.append(tok.decode(ids[-cap:]) if len(ids) > cap else p_)
    n_trunc_score = sum(1 for p_, q_ in zip(score_prompts, kept) if p_ != q_)
    score_prompts = kept
    print(f"[probe] scoring prompts left-truncated to {cap} tok: {n_trunc_score}/{len(kept)}",
          flush=True)
    tok_len = [min(len(tok(p, add_special_tokens=False).input_ids), cap) for p in score_prompts]
    souts, batch, used = [], [], 0
    for idx, (p, n_t) in enumerate(zip(score_prompts, tok_len)):
        if batch and used + n_t > a.score_token_budget:
            souts += llm.generate(batch, sp_score); batch, used = [], 0
            print(f"[probe] scored {len(souts)}/{len(score_prompts)}", flush=True)
        batch.append(p); used += n_t
    if batch:
        souts += llm.generate(batch, sp_score)
    print(f"[probe] scored {len(souts)}/{len(score_prompts)}", flush=True)
    for (i, j), so in zip(index, souts):
        m = meta[i]
        n_gold = len(tok(m["gold"], add_special_tokens=False).input_ids)
        lps = so.prompt_logprobs or []
        tail = lps[-n_gold:] if n_gold and len(lps) >= n_gold else []
        s = 0.0
        for d in tail:
            if d:
                s += max(v.logprob for v in d.values())
        m.setdefault("S", {})[j] = s

    # ---- report -------------------------------------------------------------------------- #
    def _decoys(all_meta, this, k=8):
        """Other slots' gold turns -- the chance baseline for overlap_lift."""
        rng = random.Random(hash(this["slot"].get("slot_id", "")) & 0xffff)
        pool = [mm for mm in all_meta if mm is not this and mm.get("gold")]
        return rng.sample(pool, min(k, len(pool)))

    by_cfg = {}
    for m in meta:
        for tr, cf in zip(m["traces"], m["cfg"]):
            by_cfg.setdefault(cf, []).append(len(tok(tr, add_special_tokens=False).input_ids))
    lens, trunc = [], 0
    disc, beats, leak_pref, rows = [], 0, 0, []
    for m in meta:
        toks = [len(tok(t, add_special_tokens=False).input_ids) for t in m["traces"]]
        lens += toks
        trunc += sum(m["truncated"])
        S = m["S"]
        cand = [S[j] for j in range(len(m["traces"])) if j in S]
        if len(cand) < 2 or -1 not in S:
            continue
        s_empty = S[-1]
        disc.append(max(cand) - statistics.fmean(cand))
        if max(cand) > s_empty:
            beats += 1
        decoys = [mm["gold"] for mm in _decoys(meta, m)]
        ov = [overlap(t, m["gold"]) for t in m["traces"]]
        ov_lift = [overlap_lift(t, m["gold"], decoys) for t in m["traces"]]
        best = max(range(len(cand)), key=lambda j: cand[j])
        if ov[best] >= max(ov) - 1e-9 and max(ov) > 0:
            leak_pref += 1
        rows.append({"slot_id": m["slot"].get("slot_id"), "bin": m["slot"]["age_bin"],
                     "gold": m["gold"], "gold_tok": len(m["gold"].split()),
                     "trace_tok": toks, "cfg": m["cfg"], "traces": m["traces"], "S": cand, "S_empty": s_empty,
                     "overlap": ov, "overlap_lift": ov_lift, "argmax": best})

    q = statistics.quantiles(lens, n=4) if len(lens) > 3 else [0, 0, 0]
    n = len(rows)
    print(f"\n=== (a) 생성 config별 달성 길이 — {a.label} ===")
    print(f"  {'config':16s}{'n':>5s}{'중앙 tok':>10s}{'Q1':>7s}{'Q3':>7s}{'절단':>7s}")
    for cf in [c["name"] for c in CONFIGS]:
        v = by_cfg.get(cf) or [0]
        qq = statistics.quantiles(v, n=4) if len(v) > 3 else [0, 0, 0]
        print(f"  {cf:16s}{len(v):5d}{statistics.median(v):10.0f}{qq[0]:7.0f}{qq[2]:7.0f}"
              f"{sum(1 for x in v if x >= a.max_think)/len(v):7.1%}")
    sh = [x for cf in ("short_neutral", "short_child") for x in by_cfg.get(cf, [])]
    lo = [x for cf in ("long_neutral", "long_child") for x in by_cfg.get(cf, [])]
    if sh and lo:
        print(f"  → short 중앙 {statistics.median(sh):.0f} tok · long 중앙 {statistics.median(lo):.0f} tok"
              f" · 분리비 {statistics.median(lo)/max(statistics.median(sh),1):.1f}x")
        gold_med = statistics.median([r["gold_tok"] for r in rows]) if rows else 1
        print(f"  → λ 권장 (s=0.5): short {statistics.median(sh)/max(gold_med,1):.0f}"
              f" · long {statistics.median(lo)/max(gold_med,1):.0f}   (gold 중앙 {gold_med:.0f} tok)")
    print(f"\n=== (b) 우도 selector — {a.label} (n={n} 슬롯) ===")
    print(f"  1. 판별력   max−mean(S) 중앙값 {statistics.median(disc):.2f} nats"
          f"  (0에 가까우면 후보가 서로 구별 안 됨)")
    print(f"  2. reject   max_i S_i > S_empty 인 비율 {beats/max(n,1):.1%}"
          f"  → reject율 {1-beats/max(n,1):.1%}")
    print(f"  3. 누출선호  argmax가 최대 누출 후보와 일치 {leak_pref/max(n,1):.1%}"
          f"  (높으면 누출 필터가 selector보다 먼저여야 함)")
    ov_all = [o for r in rows for o in r["overlap"]]
    lift_all = [o for r in rows for o in r.get("overlap_lift", [])]
    print(f"     Overlap(r,u*) 원시 중앙값 {statistics.median(ov_all):.3f}"
          f" · 우연 대비 lift 중앙값 {statistics.median(lift_all) if lift_all else float('nan'):+.3f}"
          f" (lift가 ~0이면 원시 overlap은 길이 인공물)")

    print(f"\n=== 생성된 rationale 실제 예시 — {a.label} ===")
    for r in rows[:2]:
        print(f"\n  [{r['bin']}] 아이가 실제로 한 말: {r['gold']!r}")
        for cf, tr, ov in zip(r["cfg"], r["traces"], r["overlap"]):
            print(f"    {cf:14s} ov={ov:.2f} | {tr.replace(chr(10), ' / ')[:150]}")

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.label}.json").write_text(json.dumps(
        {"model": a.model, "label": a.label, "k": a.candidates, "n_slots": n,
         "len_median": statistics.median(lens), "len_q": q, "len_by_cfg": by_cfg, "truncated": trunc / max(len(lens), 1),
         "discrimination_nats": statistics.median(disc), "beats_empty": beats / max(n, 1),
         "argmax_is_leakiest": leak_pref / max(n, 1),
         "overlap_median": statistics.median(ov_all), "rows": rows},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n  wrote -> {out / f'{a.label}.json'}")


if __name__ == "__main__":
    main()
