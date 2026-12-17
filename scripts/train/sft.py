#!/usr/bin/env python3
"""Stage 2 -- FORM warm-start SFT: age-conditioned LoRA on (conversation prefix -> ONE real child turn).

This is the step the 2026-09 plan puts FIRST (docs/child_llm_training_plan_2026-09.md 3/4, Stage 2):
teach the FORM axis from real CHILDES pairs before any RL, so that

  * the Mode A/B readout of the SFT'd model is the training experiment's true baseline, and
  * Stage 4 GRPO starts from a policy that already sounds its age (--adapter warm-start).

What it trains on
  data/train_sft/sft/eng/{bin}.jsonl  -- build_sft_corpus.py output, TRAIN-side corpora only
  (corpus-disjoint from the eval bands), task/monologue-filtered, <=10 gold utterances/turn.
  Each row: {age_bin, context:[{role: adult|peer|child, text}], gold}. Dev slice = held-out
  CHILDREN (data/train_sft/dev/eng) -> dev loss is child-disjoint, never TEST.

How a row becomes a training example -- IDENTICAL to what the model sees at inference:
  prompt = policy_hf.format_prompt(tokenizer,
             generate.build_replay_system_prompt(age_bin, lang, strategy, context, activity),
             generate._replay_messages(context, lang),                # adult/peer -> user, child -> assistant
             thinking=False)                                          # a child turn has no <think> block
  target = gold + eos ; loss on the target tokens only.
  So the adapter learns P(child turn | age, ACTIVITY, real conversation prefix), which is
  exactly what generate.py --task replay and rollout.py ask of it afterwards. Sharing that
  one prompt builder is the point: it also carries the peer note, which SFT used to omit
  while inference added it.

Two conditioning axes, not one (2026-09-10). `activity` is the register the turn was
recorded in -- mealtime / play / interview / picture_task / language_test / ...
(scripts/activity_tag.py), read out of the transcript's own @G / @Situation / HSLLD path
code. It matters because TRAIN and TEST differ far more in activity mix than in age:

    SFT pairs   5-6:  play 9,056  language_test 7,937  picture_task 6,803  explain 5,652
                      family_talk 2,054  mealtime 625
                7-8:  picture_task 7,137  language_test 7,055  explain 5,646  play 1,334
                      family_talk 398  mealtime 211
                9-10: picture_task 2,468  language_test 2,161  explain 1,549  interview 82
                      -- and ZERO home conversation
    TEST slots  7-8/9-10: HSLLD, overwhelmingly mealtime

Age-only conditioning has to average those together. With the activity line the model can
learn "7-year-old at a meal" from the young bins and the 609 school-age home turns while
still using the 20,000 task pairs for form, and TEST is prompted with the slot's own tag.
Whether that composition actually happens is the experiment: `--no-activity` is the
matched ablation.

What it does NOT touch: the ToM battery (never loaded here), the TEST replay seeds.

  python scripts/train/sft.py --preset qwen3.5-0.8b --dry-run              # counts tokens, no model load
  python scripts/train/sft.py --preset qwen3.5-0.8b --epochs 1 --out-dir data/train_runs/sft_qwen0.8b
  python scripts/train/sft.py --preset qwen3.5-9b --epochs 2 --per-bin-cap 20000 --eval-transfer
  python scripts/train/sft.py --model hf-internal-testing/tiny-random-LlamaForCausalLM --max-steps 3 --per-bin-cap 8   # CPU wiring test
  # then:  python scripts/train/train.py --preset qwen3.5-0.8b --adapter data/train_runs/sft_qwen0.8b/adapter ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))   # scripts/
sys.path.insert(0, str(_HERE))          # scripts/train
import generate  # noqa: E402
from config import TrainConfig, DEFAULT_BINS, MODEL_PRESETS, resolve_preset, REPO_ROOT  # noqa: E402


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_pairs(sft_dir: Path, split: str, lang: str, bins: list[str], per_bin_cap: int | None,
               seed: int, min_context: int = 1, keep_slots: set[str] | None = None) -> list[dict]:
    """keep_slots restricts the pool BEFORE the cap, and exists because two different
    cap samplers do not agree. The rationale build draws `rng.sample(pool, cap)` while
    this function draws `rng.shuffle(pool)[:cap]`; on the same seed and the same pool
    those share only 64.9% of their rows, so a trace corpus joined onto an independently
    capped selection leaves 35% of the rows with no trace at all -- measured as a 45.2%
    empty rate against the arm's own 15.0% reject rate, i.e. the treatment diluted 3x
    with nothing in the log saying so except a number that looked like a reject rate.
    Passing the trace corpus's own slot ids makes the two selections the same set."""
    rng = random.Random(seed)
    out = []
    for b in bins:
        f = sft_dir / split / lang / f"{b}.jsonl"
        if not f.exists():
            print(f"[sft] {split}: no file for bin {b} ({f}) -- skipped")
            continue
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        rows = [r for r in rows if r.get("gold") and len(r.get("context") or []) >= min_context]
        if keep_slots is not None:
            rows = [r for r in rows if r.get("slot_id") in keep_slots]
        rng.shuffle(rows)
        if per_bin_cap:
            rows = rows[:per_bin_cap]
        for r in rows:
            r["age_bin"] = r.get("age_bin", b)
        out.extend(rows)
    rng.shuffle(out)
    return out


_SEAM_WARNED = False


def _seam_ok(tokenizer, prefix: str, turn: str) -> bool:
    """Does tokenize(prefix)+tokenize(turn) == tokenize(prefix+turn)?"""
    a = (tokenizer(prefix, add_special_tokens=False).input_ids
         + tokenizer(turn, add_special_tokens=False).input_ids)
    return a == tokenizer(prefix + turn, add_special_tokens=False).input_ids


def build_example(tokenizer, row: dict, lang: str, strategy: str, max_len: int, format_prompt,
                  use_activity: bool = True, utt_sep: str = "\n",
                  use_trace: bool = False, turn_share: float = 0.5,
                  turn_weight: bool = True) -> dict | None:
    """-> {"input_ids", "labels", "weights"}; labels = -100 on the prompt, ids on the target.
    Left-truncates the PROMPT (drops the oldest context) so the target always survives.

    The system prompt comes from `generate.build_replay_system_prompt`, the SAME function
    generate.py --task replay and rollout.py call, so the training prompt is byte-identical
    to the inference one -- including the row's ACTIVITY line (mealtime / interview / ...,
    scripts/activity_tag.py) and the peer note. `--no-activity` drops the activity line for
    the age-only ablation."""
    system = generate.build_replay_system_prompt(
        row["age_bin"], lang, strategy, row["context"], row.get("activity") if use_activity else None)
    messages = generate._replay_messages(row["context"], lang)
    # Exp 8 opens Qwen3.5's OWN reasoning channel: with thinking=True the template ends the
    # prompt at `<think>\n` and the target closes it. The earlier version passed False here for
    # every arm, which makes the template pre-close an EMPTY block -- the prompt then ended
    # `<think>\n\n</think>\n\n` and the trace target opened a SECOND one inside the answer.
    # That trains a sequence the base model was never pretrained on, so the reasoning prior
    # Qwen already has is discarded and a LoRA on 85,729 rows has to learn the format from
    # scratch. Follow the family's own format instead.
    prompt = format_prompt(tokenizer, system, messages, True if use_trace else False)
    p_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    # A turn is 1.44 child utterances on average, and `gold` is those utterances joined by a SPACE --
    # CHAT has no sentence punctuation, so the join ERASES the boundaries (25.5% of the 5-6 pairs are
    # multi-utterance). `newline` rebuilds them from `gold_utts` and is the DEFAULT since 2026-09-14.
    #
    # WHY, precisely -- the first answer was wrong and the right one is narrower. Space-trained arms
    # read utt/turn 1.07-1.10 and MLU z +0.92..+1.23 while nl-sep reads 1.27-1.33 and -0.28..+0.06,
    # and it is tempting to call that a language improvement. It is not: render the REAL CHILD's own
    # turns space-joined and push them through the same path (to_utterances -> c_unit_rows) and the
    # child reads utt/turn 1.12 and MLU z +1.72 -- WORSE than the space arms score. Every metric that
    # moves here is a per-utterance ratio whose denominator is "how many utterances did we find", and
    # to_utterances finds them at `.!?` or a newline, neither of which a space-trained arm can emit.
    # On delimiter-FREE columns the two settings are indistinguishable (|delta| 4.10 vs 4.18 against a
    # 0.30 spread across sizes; dlen -0.04, <=2tok +0.007, Mode P all within 0.044).
    #
    # So the real argument for the default is EXPRESSIVENESS, not quality: a space-joined target gives
    # the model no way to mark a boundary, so an axis the child genuinely has (1.44 utterances/turn)
    # becomes unmeasurable rather than merely missed. ladder.py carries a matched target line
    # (`real child (gold, 구분자 없음)`) so a space-trained arm is read against the right floor.
    target = row["gold"].strip() if utt_sep == " " else utt_sep.join(
        u.strip() for u in (row.get("gold_utts") or [row["gold"]]) if u.strip())
    t_ids = tokenizer(target, add_special_tokens=False).input_ids
    eos = tokenizer.eos_token_id

    # --- Exp 8: a synthetic rationale in the model's own <think> channel ------------------ #
    # The target becomes `<think>{r}</think>\n\n{turn}`. Native <think> rather than custom tags
    # so the whole eval stack keeps working unchanged (strip_reasoning / to_utterances /
    # --think-budget / ladder / the discriminator).
    #
    # AND THE TURN TOKENS NEED A WEIGHT. The child turn's median length is 3 tokens while the
    # arms' traces run 21 (short) and 77 (long), so a flat mean over target tokens would give the
    # real child data 12.5% of the gradient in the short arms and 3.7% in the long ones -- the
    # Length axis would be moving "amount of reasoning" and "amount of child supervision"
    # together, and a bad `long` result could be either. lambda restores a fixed share `s`:
    #
    #     lambda = (n_r / n_u) * (s / (1 - s))     =>     lambda*n_u / (n_r + lambda*n_u) = s
    #
    # Per EXAMPLE, not per arm: |r|:|u| varies inside an arm too. An empty trace (this arm
    # rejected this slot) leaves weights at 1 and the example is byte-identical to M0's.
    # The prompt already emitted `<think>\n`, so the target supplies the body and the close.
    # An EMPTY trace (this arm rejected this slot) closes the block immediately, which
    # reconstructs `<think>\n\n</think>\n\n` -- byte-identical to what the template writes
    # with thinking off, i.e. exactly M0's no-reasoning condition.
    r_ids: list[int] = []
    n_trace = 0
    trace = (row.get("trace") or "").strip() if use_trace else ""
    if use_trace:
        from policy_hf import think_markers  # noqa: PLC0415
        t_open, t_close, t_empty = think_markers(tokenizer)          # Qwen: ("", "\n</think>\n\n", same) = unchanged
        pre = f"{t_open}{trace}{t_close}" if trace else t_empty
        r_ids = tokenizer(pre, add_special_tokens=False).input_ids
        # lambda is set by the REASONING tokens only. The closing tag is format, not
        # supervision, and letting its ~4 tokens into the ratio would down-weight the child
        # turn on precisely the rejected slots that are supposed to look like M0.
        n_trace = len(tokenizer(trace, add_special_tokens=False).input_ids) if trace else 0
        # The ids are concatenated, so the trace/turn SEAM must tokenize the same way it will at
        # inference, where the model emits one continuous string. Verified equal on Qwen3.5;
        # a sentencepiece tokenizer inserts a word-boundary space there instead, which would
        # train a seam the model never sees. Check once and say so rather than train on it.
        if not _seam_ok(tokenizer, pre, target):
            global _SEAM_WARNED
            if not _SEAM_WARNED:
                print("[sft] WARNING: this tokenizer does not join <think>...</think> and the "
                      "child turn the same way as one string -- the training seam differs from "
                      "the inference one. Qwen3.5 is fine; check before trusting another family.")
                _SEAM_WARNED = True
    if eos is not None:
        t_ids = t_ids + [eos]
    if not t_ids:
        return None
    room = max_len - len(t_ids) - len(r_ids)
    if room < 16:
        return None
    if len(p_ids) > room:
        p_ids = p_ids[-room:]
    n_r, n_u = len(r_ids), len(t_ids)
    # turn_weight=False is the ABLATION for a failure lambda turned out to cause. Trained with
    # lambda, the long arms emit an EMPTY <think> block 90% of the time at inference (short arms
    # 53%): the trace carries weight 1.0 and high entropy while the turn carries 16x, so the
    # cheapest way to cut weighted loss is to close the block at once and spend capacity on the
    # turn. lambda exists to stop the Length axis from moving reasoning volume and child
    # supervision together; with it off, the child turn falls back to ~4% of a long example's
    # gradient -- that is the confound, and the point of the ablation is to see whether paying it
    # buys a reasoning channel that is actually used.
    lam = ((n_trace / n_u) * (turn_share / (1.0 - turn_share))
           if (turn_weight and n_trace and n_u) else 1.0)
    return {"input_ids": p_ids + r_ids + t_ids,
            "labels": [-100] * len(p_ids) + r_ids + t_ids,
            "weights": [0.0] * len(p_ids) + [1.0] * n_r + [lam] * n_u,
            # marks the CHILD TURN tokens only. The dev loss restricted to these is the one
            # number that IS comparable across arms: the target string u is identical in every
            # arm, so "how well does this model predict what the child said" is the same task,
            # whereas the training loss is not (different target strings -> different task,
            # which is why the design forbids comparing it across arms).
            "turn_mask": [0] * (len(p_ids) + n_r) + [1] * n_u,
            "n_trace_tok": n_trace, "lam": lam}


def collate(batch: list[dict], pad_id: int):
    import torch
    L = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    wt = torch.zeros((len(batch), L), dtype=torch.float)
    tm = torch.zeros((len(batch), L), dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        ids[i, :n] = torch.tensor(x["input_ids"])
        lab[i, :n] = torch.tensor(x["labels"])
        att[i, :n] = 1
        wt[i, :n] = torch.tensor(x.get("weights") or [1.0] * n)
        tm[i, :n] = torch.tensor(x.get("turn_mask") or [1] * n)
    return {"input_ids": ids, "labels": lab, "attention_mask": att,
            "weights": wt, "turn_mask": tm}


def weighted_loss(model, batch, trace_kl: bool = False):
    """Per-token weighted CE, normalised PER EXAMPLE.

    Two reasons this is not `model(**batch).loss`:
      * the weights (see build_example) -- a flat mean would hand the trace 87-96% of the
        gradient and make the Length axis double as a child-supervision axis;
      * per-example normalisation -- dividing each example by its own weight mass keeps a
        long-trace example from dominating a batch that also holds short ones.

    It is also cheaper than the built-in loss: cross_entropy runs on the TARGET POSITIONS ONLY
    (gathered first), so the fp32 [n, 152k] tensor is ~10x smaller than logits.float() over the
    whole sequence. With weights all 1 and one example per batch it reduces to the HF loss.
    """
    import torch
    import torch.nn.functional as F  # noqa: PLC0415
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = out.logits[:, :-1]
    labels = batch["labels"][:, 1:]
    w = batch["weights"][:, 1:].to(logits.device)
    mask = labels != -100
    if not bool(mask.any()):
        return logits.sum() * 0.0
    bi, ti = mask.nonzero(as_tuple=True)
    ll = F.cross_entropy(logits[bi, ti].float(), labels[bi, ti], reduction="none")
    if trace_kl:
        # TRACE KL (--trace-kl): on the reasoning tokens (turn_mask 0) the target is the BASE model's whole next-token
        # distribution, not the sampled token -- KL(base || student), base = the same weights with the adapter off. The
        # traces themselves were sampled from the base at temperature 1, so this is the exact per-token forward KL along
        # base samples. The child turn keeps its CE.
        tm = batch["turn_mask"][:, 1:][bi, ti] == 0
        if bool(tm.any()):
            with torch.no_grad(), model.disable_adapter():
                tlog = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1]
            sb, st = bi[tm], ti[tm]
            tl = tlog[sb, st].float().log_softmax(-1)
            sl = logits[sb, st].float().log_softmax(-1)
            kl = (tl.exp() * (tl - sl)).sum(-1)
            ll = ll.clone(); ll[tm] = kl
    ll = ll * w[bi, ti]
    n = labels.shape[0]
    num = torch.zeros(n, device=ll.device, dtype=ll.dtype).index_add_(0, bi, ll)
    den = torch.zeros(n, device=ll.device, dtype=ll.dtype).index_add_(0, bi, w[bi, ti])
    keep = den > 0
    return (num[keep] / den[keep]).mean()


def _story_system(b: str) -> str:
    return generate.build_system_prompt(b, "eng", "baseline", "language_test")


def _story_prefix(tok, format_prompt, s: dict, b: str, variant: str, traces: dict | None) -> str:
    """The prompt the teacher was scored on (scripts/train/kl_data.py cmd_teacher): child persona for bin b, the story
    and its two-option question, and for the think variants the given trace closed with </think>."""
    p = format_prompt(tok, _story_system(b), [{"role": "user", "content": f"{s['story']}\n\n{s['question']}"}], variant != "nothink")
    from policy_hf import think_markers  # noqa: PLC0415
    o, c, _ = think_markers(tok)
    return p + o + traces[f"{s['id']}|{b}"] + c if variant != "nothink" else p


def load_kl_items(tok, format_prompt, teacher_path: Path, split: str) -> list[dict]:
    """Decision-KL items: (prefix ids, the two option ids, the teacher's log p of each option) per story x requested bin."""
    kd = teacher_path.parent
    variant = teacher_path.stem.replace("teacher_", "").rsplit("_", 1)[0]          # nothink | think_adult | think_child
    traces = None
    if variant != "nothink":
        traces = json.loads((kd / ("story_traces_base.json" if variant == "think_adult" else "story_traces_child.json")).read_text())
    teach = json.loads(teacher_path.read_text())
    items = []
    for s in json.loads((kd / "stories.json").read_text()):
        if s["split"] != split:
            continue
        for b in ["4", "5-6", "7-8", "9-10"]:
            k = f"{s['id']}|{b}"
            if k not in teach or (traces is not None and not traces.get(k)):
                continue
            items.append({"prefix": tok(_story_prefix(tok, format_prompt, s, b, variant, traces), add_special_tokens=False).input_ids,
                          "opts": [tok(o, add_special_tokens=False).input_ids for o in s["options"]],
                          "t": teach[k], "correct": s["options"].index(s["correct"]), "construct": s["construct"], "bin": b})
    return items


def _option_logp(model, items, pad_id, dev):
    """Student sum log p(option tokens | prefix), both options of every item -> (n, 2)."""
    import torch
    seqs = [(it["prefix"], o) for it in items for o in it["opts"]]
    L = max(len(p) + len(o) for p, o in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long); att = torch.zeros_like(ids)
    for j, (p, o) in enumerate(seqs):          # right-aligned (left padding), as at scoring time
        x = p + o; ids[j, L - len(x):] = torch.tensor(x); att[j, L - len(x):] = 1
    logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
    out = []
    for j, (p, o) in enumerate(seqs):
        n = len(o); lg = logits[j, L - n - 1:L - 1].float().log_softmax(-1)
        out.append(lg.gather(1, torch.tensor(o, device=lg.device)[:, None]).sum())
    return torch.stack(out).view(len(items), 2)


def _three_way(lp):
    """(n, 2) sequence log-probs of the two options -> (n, 3) log-probs over {option 1, option 2, anything else}."""
    import torch
    rest = torch.clamp(1.0 - lp.exp().sum(-1), min=1e-6)
    return torch.cat([lp, rest.log()[:, None]], -1)


def decision_kl(model, items, pad_id, dev, three_way: bool = False):
    """KL(teacher || student), mean over items. Default: over the two options renormalised (the RATIO only -- which
    leaves the absolute mass free: at lambda 3 the student moved it off both options and a third of its answers named
    neither). --kl-three-way: over {option 1, option 2, anything else}, so the absolute mass is held to the teacher too."""
    import torch
    lp = _option_logp(model, items, pad_id, dev).float()
    t = torch.tensor([it["t"] for it in items], device=lp.device, dtype=torch.float)
    if three_way:
        s, t = _three_way(lp), _three_way(t)
    else:
        s, t = lp.log_softmax(-1), t.log_softmax(-1)
    return (t.exp() * (t - s)).sum(-1).mean()


def decision_report(model, items, pad_id, dev, bs=8) -> dict:
    """Held-out stories: student p(correct) per construct x bin, and mean |p_student - p_teacher| (both on the correct option)."""
    import torch
    model.eval(); rows = []
    with torch.no_grad():
        for i in range(0, len(items), bs):
            ch = items[i:i + bs]
            lp = _option_logp(model, ch, pad_id, dev).float().cpu()
            s = lp.log_softmax(-1).exp()
            for it, ps, l in zip(ch, s, lp):
                pt = torch.tensor(it["t"]).float().softmax(-1)
                rows.append((it["construct"], it["bin"], float(ps[it["correct"]]), float(pt[it["correct"]]),
                             float(l.exp().sum()), float(torch.tensor(it["t"]).exp().sum())))
    model.train()
    agg = {}
    for c, b, ps, pt, *_ in rows:
        agg.setdefault(f"{c}|{b}", []).append((ps, pt))
    return {"mass_student": sum(r[4] for r in rows) / max(1, len(rows)), "mass_teacher": sum(r[5] for r in rows) / max(1, len(rows)),
            "gap": sum(abs(r[2] - r[3]) for r in rows) / max(1, len(rows)),
            "p_student": sum(r[2] for r in rows) / max(1, len(rows)), "p_teacher": sum(r[3] for r in rows) / max(1, len(rows)),
            "cells": {k: [round(sum(x for x, _ in v) / len(v), 3), round(sum(y for _, y in v) / len(v), 3)] for k, v in agg.items()}}


def load_anchor_items(tok, format_prompt, kd: Path) -> list[list[int]]:
    """C (--anchor-lambda): the no-think ToM story prompts (TRAIN stories x requested bins), ending where the answer starts."""
    out = []
    for s in json.loads((kd / "stories.json").read_text()):
        if s["split"] != "train":
            continue
        for b in ["4", "5-6", "7-8", "9-10"]:
            out.append(tok(_story_prefix(tok, format_prompt, s, b, "nothink", None), add_special_tokens=False).input_ids)
    return out


def anchor_loss(model, items, pad_id, dev, layers, mode, V):
    """Hidden state at the answer-start position of a ToM story prompt, held to the base (adapter off) at `layers`.
    full: ||h - h_base||^2 / ||h_base||^2.  dir: only the component along the layer's reality-bias direction (unit v_l),
    scaled by the per-dimension mean square of h_base -- the readout direction steering uses, nothing else."""
    import torch
    L = max(len(x) for x in items)
    ids = torch.full((len(items), L), pad_id, dtype=torch.long); att = torch.zeros_like(ids)
    for j, x in enumerate(items):
        ids[j, L - len(x):] = torch.tensor(x); att[j, L - len(x):] = 1
    ids, att = ids.to(dev), att.to(dev)
    hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
    with torch.no_grad(), model.disable_adapter():
        ht = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
    tot = 0.0
    for l in layers:
        a_, b_ = hs[l + 1][:, -1, :].float(), ht[l + 1][:, -1, :].float()
        if mode == "full":
            tot = tot + ((a_ - b_) ** 2).sum(-1).div((b_ ** 2).sum(-1) + 1e-6).mean()
        else:
            v = V[l].to(a_.device).float(); v = v / v.norm()
            tot = tot + (((a_ - b_) @ v) ** 2).div((b_ ** 2).mean(-1) + 1e-6).mean()
    return tot / len(layers)


def story_examples(tok, format_prompt, kd: Path, voice: str) -> list[dict]:
    """--story-rows: one example per TRAIN story x requested bin whose target is the trace (base or child-voice) closed
    with </think> -- no answer tokens (the decision is the decision-KL term's job). Under --trace-kl these tokens are
    KL-matched to the base; otherwise (child voice) they are CE."""
    fn = {"adult": "story_traces_base.json", "child": "story_traces_child.json", "childage": "story_traces_childage.json",
          "childcs": "story_traces_childcs.json"}[voice]
    traces = json.loads((kd / fn).read_text())
    eos = tok.eos_token_id
    out = []
    for s in json.loads((kd / "stories.json").read_text()):
        if s["split"] != "train":
            continue
        for b in ["4", "5-6", "7-8", "9-10"]:
            t = traces.get(f"{s['id']}|{b}") or ""
            ans = None
            if isinstance(t, dict):                   # childage: {trace, answer} -- the answer is supervised too (CE)
                t, ans = t["trace"], t["answer"]
            t = t.strip()
            if not t:
                continue
            p = tok(format_prompt(tok, _story_system(b), [{"role": "user", "content": f"{s['story']}\n\n{s['question']}"}], True),
                    add_special_tokens=False).input_ids
            from policy_hf import think_markers  # noqa: PLC0415
            o, c, _ = think_markers(tok)
            r = tok(o + t + c + (ans or ""), add_special_tokens=False).input_ids + ([eos] if ans and eos is not None else [])
            out.append({"input_ids": p + r, "labels": [-100] * len(p) + r, "weights": [0.0] * len(p) + [1.0] * len(r),
                        "turn_mask": [0] * (len(p) + len(r)), "n_trace_tok": len(r), "lam": 1.0, "story": True})
    return out


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #
def gpu_vram_gb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 2**30
    except Exception:  # noqa: BLE001
        pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(MODEL_PRESETS), default=None)
    ap.add_argument("--model", default=None, help="HF id (overrides preset's child_model)")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--bins", nargs="+", default=list(DEFAULT_BINS))
    ap.add_argument("--strategy", default="baseline",
                    help="system prompt used for conditioning (must match what rollout/eval use)")
    ap.add_argument("--activity", action=argparse.BooleanOptionalAction, default=True,
                    help="condition on each pair's ACTIVITY as well as its age (default on; "
                         "scripts/activity_tag.py). --no-activity is the age-only ablation. MEASURED "
                         "2026-09-14: the two are indistinguishable on every column, and that is now a "
                         "powered null, not a missing measurement -- the eval slots are play 50%% / "
                         "mealtime 37%% / family_talk 4%% / unknown 9%%, so the conditioning line really "
                         "does differ on 91%% of slots, and the `unknown` slots (byte-identical prompts "
                         "in both arms) give a free null: per-slot |delta| difference 0.069 observed vs "
                         "0.080 predicted by sampling noise alone at n=1,510")
    ap.add_argument("--sft-dir", default=None)
    ap.add_argument("--trace-dir", default=None,
                    help="Exp 8: attach synthetic rationales from this arm's corpus "
                         "(data/train_sft/rationale/<arm>). Rows still come from the CANONICAL "
                         "SFT corpus and the trace is joined on slot_id, so every arm provably "
                         "trains on the same rows as M0 and differs only in the trace")
    ap.add_argument("--no-trace-target", action="store_true",
                    help="CONFOUND CONTROL: use the trace corpus only to SELECT rows (with "
                         "--drop-rejected/--train-cap), then train the M0 target -- turn only, no "
                         "<think> block. Pairs with a --drop-rejected run to separate 'the "
                         "reasoning helped' from 'the row set changed': that run drops the "
                         "arm's rejected slots, so its gains could be either")
    ap.add_argument("--train-cap", type=int, default=0,
                    help="with --drop-rejected, cap the kept slots to N (deterministic by "
                         "slot_id) so arms with different reject rates still train on equal n")
    ap.add_argument("--drop-rejected", action="store_true",
                    help="ABLATION: train only on slots this arm kept a trace for. Tests whether "
                         "the rejected slots' empty-block target is what teaches the model to "
                         "close <think> immediately (78-90%% of the time on the trained arms). "
                         "Cost: n falls with the arm's reject rate, so it is a diagnostic, not a "
                         "row in the Length x Style comparison")
    ap.add_argument("--no-turn-weight", action="store_true",
                    help="ABLATION: drop the per-example lambda, so every target token (trace and "
                         "child turn alike) weighs 1.0. Trained WITH lambda the long arms close "
                         "the <think> block immediately 90%% of the time -- this run asks whether "
                         "the weighting is what taught them to skip reasoning. Cost: the child "
                         "turn drops to ~4%% of a long example's gradient")
    ap.add_argument("--turn-share", type=float, default=0.5,
                    help="fraction of each example's loss mass on the CHILD TURN (vs the trace). "
                         "lambda = (n_r/n_u)*(s/(1-s)) per example; 0.5 splits it evenly. Without "
                         "it a flat mean gives the turn 12.5%% (short arms) / 3.7%% (long arms)")
    ap.add_argument("--per-bin-cap", type=int, default=None, help="max training pairs per bin (balance)")
    ap.add_argument("--utt-sep", default="newline", choices=["space", "newline"],
                    help="how a multi-utterance gold turn is written in the TARGET. DEFAULT `newline` "
                         "since 2026-09-14: rebuilt from `gold_utts`, so the model can express where a "
                         "child breaks between utterances. `space` is the stored `gold` and is now an "
                         "ABLATION only -- it erases the boundaries, which does not make the model "
                         "wrong about them so much as unable to be right (see the note on `target`)")
    ap.add_argument("--dev-cap", type=int, default=400, help="dev pairs per bin for the loss check")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N optimizer steps (overrides epochs)")
    ap.add_argument("--batch-size", type=int, default=8, help="micro-batch (sequences)")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--lr", type=float, default=2e-4, help="LoRA SFT lr (adapters tolerate ~1e-4..3e-4)")
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-target-modules", default=None,
                    help="comma-separated module suffixes to adapt (default: all-linear). Use the "
                         "vLLM-servable set on hybrid models -- Qwen3.5 has 18/24 layers of "
                         "`linear_attn` plus an `mtp` head and a `visual` tower, and vLLM serves "
                         "LoRA only on q/k/v/o + gate/up/down: "
                         "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--lora-exclude-modules", default=None,
                    help="comma-separated names never to adapt (e.g. mtp,visual)")
    ap.add_argument("--qlora", action=argparse.BooleanOptionalAction, default=None,
                    help="4-bit NF4 base; default = preset/VRAM decision (resolve_preset)")
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--eval-every", type=int, default=200, help="dev loss every N steps (0 = end only)")
    ap.add_argument("--save-every", type=int, default=0, help="checkpoint adapter every N steps (0 = end only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--steer-vectors", default=None, help="preventative steering: vector file (under data/steer/) added during training only")
    ap.add_argument("--steer-layer", type=int, default=12)
    ap.add_argument("--steer-alpha", type=float, default=0.0)
    ap.add_argument("--lora-layers", default=None, help="decoder layer range START-END (end exclusive), e.g. 16-32")
    ap.add_argument("--slots-file", default=None, help="JSON list of slot ids: train ONLY on these rows (same rows across arms)")
    ap.add_argument("--trace-kl", action="store_true", help="reasoning tokens are matched to the BASE distribution (KL, adapter off) instead of CE")
    ap.add_argument("--story-rows", choices=["none", "adult", "child", "childage", "childcs"], default="none",
                    help="add ToM-story rows whose target is the base trace (adult) or its child-voice rewrite (child); data/steer/kl/")
    ap.add_argument("--kl-teacher", default=None, help="decision KL: data/steer/kl/teacher_<variant>_<base|age>.json")
    ap.add_argument("--kl-lambda", type=float, default=1.0)
    ap.add_argument("--anchor-lambda", type=float, default=0.0, help="C: hold the answer-start hidden state on ToM story prompts to the base")
    ap.add_argument("--anchor-layers", default="16,20,24,28")
    ap.add_argument("--anchor-mode", choices=["full", "dir"], default="full")
    ap.add_argument("--anchor-items", type=int, default=8)
    ap.add_argument("--kl-three-way", action="store_true", help="decision KL over {opt1, opt2, neither} (holds absolute mass)")
    ap.add_argument("--kl-items", type=int, default=8, help="decision-KL stories per optimizer step")
    ap.add_argument("--eval-transfer", action="store_true",
                    help="after SFT, run the zero-shot P1-P7 transfer eval on the held-out battery")
    ap.add_argument("--dry-run", action="store_true", help="load data, count tokens, print the plan; no model")
    a = ap.parse_args()

    if not a.preset and not a.model:
        sys.exit("need --preset or --model")
    vram = gpu_vram_gb()
    preset = resolve_preset(a.preset, vram) if a.preset else {}
    model_name = a.model or preset["child_model"]
    qlora = a.qlora if a.qlora is not None else bool(preset.get("qlora", False))
    gckpt = (a.gradient_checkpointing if a.gradient_checkpointing is not None
             else bool(preset.get("gradient_checkpointing", False)))
    if preset.get("_note"):
        print(f"[sft] {preset['_note']}")

    cfg = TrainConfig(child_backend="hf", child_model=model_name, lang=a.lang, bins=a.bins,
                      strategy=a.strategy, lora=True, qlora=qlora, gradient_checkpointing=gckpt,
                      lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                      lr=a.lr, seed=a.seed, device=a.device)
    sft_dir = Path(a.sft_dir or cfg.sft_dir)
    tag = (a.preset or model_name.split("/")[-1]).replace("/", "_")
    out_dir = Path(a.out_dir or (Path(cfg.out_dir) / f"sft_{tag}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    traces: dict[str, str] = {}
    if a.trace_dir:
        # Load BEFORE the rows: the trace corpus's slot ids are what selects them, so that
        # the rows carrying a trace and the rows being trained are the same set by
        # construction rather than by two samplers happening to agree (they do not).
        for f in sorted(Path(a.trace_dir).glob("eng/*.jsonl")):
            for line in f.open(encoding="utf-8"):
                r = json.loads(line)
                if r.get("slot_id") is not None:
                    traces[r["slot_id"]] = r.get("trace") or ""
        if not traces:
            sys.exit(f"[sft] --trace-dir {a.trace_dir} has no eng/*.jsonl rows")

    keep = set(traces) if traces else None
    # --drop-rejected removes the slots this arm rejected from TRAINING only. The prompt ends at
    # `<think>\n` and a rejected slot's target continues `\n</think>`, so ~21% of the training
    # mass sits on ONE token at that position while the other 79% spreads over thousands of
    # possible trace openings -- which is the standing explanation for why the trained arms emit
    # an empty block 78-90% of the time. Dev is deliberately NOT filtered: every other run scores
    # on the full dev set, and changing it here would make the loss incomparable.
    keep_train = keep
    if traces and a.drop_rejected:
        keep_train = {k for k, v in traces.items() if v.strip()}
        print(f"[sft] --drop-rejected: training on {len(keep_train):,} traced slots of "
              f"{len(traces):,} ({1 - len(keep_train)/len(traces):.1%} rejected, dropped). "
              "Dev is left whole so its loss stays comparable to the other runs.")
        if a.train_cap and len(keep_train) > a.train_cap:
            # Reject rates differ by arm (15.0% short_neutral .. 21.0% long_neutral), so
            # --drop-rejected alone would let the Length axis move reasoning length AND
            # training volume together -- the same confound lambda exists to prevent on the
            # gradient side. Cap every arm at the smallest arm's count so only the trace differs.
            # Seeded sample, NOT sorted()[:N] -- slot_id begins with the transcript stem, so an
            # alphabetical cut would select corpora by name and silently change the register mix.
            keep_train = set(random.Random(a.seed).sample(sorted(keep_train), a.train_cap))
            print(f"[sft] --train-cap: kept slots capped to {a.train_cap:,} so every arm trains "
                  "on the same number of rows regardless of its reject rate")
    if a.slots_file:
        sub = set(json.loads(Path(a.slots_file).read_text()))
        keep_train = sub if keep_train is None else (keep_train & sub)
        print(f"[sft] --slots-file: {len(keep_train):,} slots")
    train_rows = load_pairs(sft_dir, "sft", a.lang, a.bins, a.per_bin_cap, a.seed,
                            keep_slots=keep_train)
    dev_rows = load_pairs(sft_dir, "dev", a.lang, a.bins, a.dev_cap, a.seed + 1, keep_slots=keep)

    if a.trace_dir:
        for rows in (train_rows, dev_rows):
            for r in rows:
                r["trace"] = traces.get(r.get("slot_id"), "")
        hit = sum(1 for r in train_rows if r.get("slot_id") in traces)
        n_empty = sum(1 for r in train_rows if not r.get("trace"))
        if hit != len(train_rows):
            print(f"[sft] WARNING: {len(train_rows)-hit:,} train rows have no trace ENTRY. "
                  "keep_slots should have made this 0 -- the trace corpus and the SFT corpus "
                  "have drifted apart; rebuild before reading the arm contrast.")
        print(f"[sft] traces from {a.trace_dir}: {len(traces):,} available, "
              f"{hit:,}/{len(train_rows):,} train rows matched, "
              f"{n_empty/max(len(train_rows),1):.1%} empty (arm rejected)")
        d_hit = sum(1 for r in dev_rows if r.get("trace"))
        if d_hit == 0 and dev_rows:
            print("[sft] WARNING: no dev row has a trace. The dev rows come from the `dev` split "
                  "and the rationale corpus was built on `sft` -- dev then measures a DIFFERENT "
                  "condition (no trace) than training. Build dev traces before reading dev loss "
                  "as anything but a crash check.")
    by_bin = {b: sum(1 for r in train_rows if r["age_bin"] == b) for b in a.bins}
    import collections
    by_act = collections.Counter(r.get("activity", "unknown") for r in train_rows)
    n_untagged = by_act["unknown"] + sum(1 for r in train_rows if "activity" not in r)
    print(f"[sft] model={model_name} qlora={qlora} grad_ckpt={gckpt} vram={vram and round(vram)}GB")
    print(f"[sft] train pairs {len(train_rows):,} {by_bin} | dev pairs {len(dev_rows):,} | out {out_dir}")
    print(f"[sft] activity conditioning {'ON' if a.activity else 'OFF (age-only ablation)'}: "
          + " ".join(f"{k}={v:,}" for k, v in by_act.most_common()))
    if a.activity and n_untagged > len(train_rows) * 0.2:
        print(f"[sft] WARNING {n_untagged:,} pairs carry no activity tag -- run "
              f"`python scripts/activity_tag.py --annotate {sft_dir}/sft/{a.lang}/*.jsonl`")

    # tokenizer + formatter (the same function the policy uses at rollout/eval time)
    from transformers import AutoTokenizer
    from policy_hf import format_prompt
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    t0 = time.time()
    sep = " " if a.utt_sep == "space" else "\n"
    _be = lambda r: build_example(tok, r, a.lang, a.strategy, a.max_len, format_prompt,
                                  a.activity, sep,
                                  bool(a.trace_dir) and not a.no_trace_target, a.turn_share,
                                  not a.no_turn_weight)
    train_ex = [e for e in (_be(r) for r in train_rows) if e]
    dev_ex = [e for e in (_be(r) for r in dev_rows) if e]
    KD = Path(REPO_ROOT) / "data/steer/kl"
    if a.story_rows != "none":
        sx = story_examples(tok, format_prompt, KD, a.story_rows)
        print(f"[sft] --story-rows {a.story_rows}: +{len(sx):,} ToM-story trace rows")
        train_ex += sx
    anchor_items, anchor_V = [], None
    if a.anchor_lambda > 0:
        anchor_items = load_anchor_items(tok, format_prompt, KD)
        if a.anchor_mode == "dir":
            import torch as _t  # noqa: PLC0415
            anchor_V = _t.load(Path(REPO_ROOT) / "data/steer/reality_vectors.pt")["v"]
        print(f"[sft] anchor: {a.anchor_mode} at layers {a.anchor_layers}, lambda {a.anchor_lambda}, {len(anchor_items):,} story prompts")
    kl_train = kl_held = []
    if a.kl_teacher:
        kp = Path(a.kl_teacher); kp = kp if kp.is_absolute() else Path(REPO_ROOT) / kp
        kl_train, kl_held = load_kl_items(tok, format_prompt, kp, "train"), load_kl_items(tok, format_prompt, kp, "heldout")
        print(f"[sft] decision KL: teacher {kp.name}, lambda {a.kl_lambda}, {a.kl_items}/step | items train {len(kl_train):,} held-out {len(kl_held):,}")
    if a.trace_dir:
        lams = [e["lam"] for e in train_ex if e["n_trace_tok"]]
        rtok = [e["n_trace_tok"] for e in train_ex if e["n_trace_tok"]]
        if lams:
            print(f"[sft] trace tokens median {statistics.median(rtok):.0f} | "
                  f"lambda median {statistics.median(lams):.1f} "
                  f"(turn share target {a.turn_share:.0%})")
    n_tok = sum(len(e["input_ids"]) for e in train_ex)
    n_tgt = sum(sum(1 for l in e["labels"] if l != -100) for e in train_ex)
    steps_per_epoch = math.ceil(len(train_ex) / (a.batch_size * a.grad_accum))
    total_steps = a.max_steps or math.ceil(steps_per_epoch * a.epochs)
    print(f"[sft] examples {len(train_ex):,} (dropped {len(train_rows) - len(train_ex)}) | "
          f"tokens {n_tok:,} of which target {n_tgt:,} ({n_tgt / max(n_tok, 1):.1%}) | "
          f"mean len {n_tok / max(len(train_ex), 1):.0f} | tokenized in {time.time() - t0:.0f}s")
    print(f"[sft] plan: {steps_per_epoch} steps/epoch x {a.epochs} epochs -> {total_steps} optimizer steps "
          f"(micro {a.batch_size} x accum {a.grad_accum} = {a.batch_size * a.grad_accum} seqs/step)")
    ex0 = train_ex[0]
    print("[sft] example 0 prompt tail -> target:\n   ...", repr(tok.decode(ex0["input_ids"][-60:]))[-260:])
    if a.dry_run:
        (out_dir / "sft_plan.json").write_text(json.dumps({
            "model": model_name, "qlora": qlora, "train_examples": len(train_ex), "by_bin": by_bin,
            "tokens": n_tok, "target_tokens": n_tgt, "steps": total_steps, "args": vars(a)}, indent=1))
        print("[sft] dry run -- nothing trained.")
        return

    # ---- model ----
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from policy_hf import HFPolicy
    # multi-GPU (torchrun --nproc_per_node N): every rank loads the model, takes every N-th micro-batch of each optimizer step
    # (and every N-th decision-KL chunk), and the LoRA gradients are summed before clipping -- the same 32-sequence step as
    # one GPU. Rank 0 alone runs dev loss / decision reports / saves.
    world = int(os.environ.get("WORLD_SIZE", "1")); rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        lr_ = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lr_); a.device = f"cuda:{lr_}"
        dist.init_process_group("nccl", timeout=timedelta(hours=3))
    pol = HFPolicy(model_name, device=a.device, lr=a.lr, lora=True, qlora=qlora,
                   lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                   gradient_checkpointing=gckpt, thinking=False,
                   lora_target_modules=a.lora_target_modules,
                   lora_exclude_modules=a.lora_exclude_modules,
                   lora_layers=(list(range(*map(int, a.lora_layers.split("-")))) if a.lora_layers else None))
    model, dev = pol.model, pol.device
    train_params = [p for p in model.parameters() if p.requires_grad]
    if world > 1:
        for p in train_params:
            dist.broadcast(p.data, 0)
    # PREVENTATIVE STEERING (Persona Vectors, Chen et al. 2025): add a fixed direction to one layer's
    # output during TRAINING ONLY. The fine-tune then no longer has to move the weights along that
    # direction to fit the data, so the trait it encodes is acquired less; the adapter is saved and
    # evaluated WITHOUT the hook. Here the direction is the reality-bias vector (data/steer/): child-talk
    # SFT destroyed belief tracking, and this asks whether pre-supplying the bias protects it.
    if a.steer_vectors:
        import torch as _t  # noqa: PLC0415
        vp = Path(a.steer_vectors)
        v = _t.load(vp if vp.is_absolute() else Path(REPO_ROOT) / "data/steer" / vp)["v"][a.steer_layer]
        layers = [m for n, m in model.named_modules() if n.endswith("layers") and "visual" not in n
                  and isinstance(m, _t.nn.ModuleList) and len(m) >= 16][0]
        add = (a.steer_alpha * v).to(dev)

        def _hook(_m, _i, out):
            if isinstance(out, tuple):
                return (out[0] + add.to(out[0].dtype),) + tuple(out[1:])
            return out + add.to(out.dtype)
        layers[a.steer_layer].register_forward_hook(_hook)
        print(f"[sft] preventative steering: layer {a.steer_layer} alpha {a.steer_alpha} ({vp.name}), train+dev only, NOT saved")
    st = pol.stats()
    print(f"[sft] trainable {st['trainable_params']:,} / {st['total_params']:,} on {dev}")
    opt = pol.optimizer
    warm = max(1, int(total_steps * a.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, total_steps - warm)))))
    use_amp = str(dev).startswith("cuda") and not qlora

    def dev_loss() -> tuple[float, float]:
        """(training objective, child-turn-only). The SECOND is the cross-arm number: every arm
        predicts the same u, so it is the same task; the first is not comparable across arms
        because the target string differs."""
        import torch.nn.functional as F  # noqa: PLC0415
        model.eval()
        tot = n = 0.0
        turn_tot = turn_n = 0.0
        with torch.no_grad():
            for i in range(0, len(dev_ex), a.batch_size):
                b = collate(dev_ex[i:i + a.batch_size], tok.pad_token_id)
                b = {k: v.to(dev) for k, v in b.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
                logits, labels = out.logits[:, :-1], b["labels"][:, 1:]
                mask = labels != -100
                bi, ti = mask.nonzero(as_tuple=True)
                if bi.numel() == 0:
                    continue
                ll = F.cross_entropy(logits[bi, ti].float(), labels[bi, ti], reduction="none")
                w = b["weights"][:, 1:][bi, ti]
                tot += float((ll * w).sum()); n += float(w.sum())
                tsel = b["turn_mask"][:, 1:][bi, ti].bool()
                if bool(tsel.any()):
                    turn_tot += float(ll[tsel].sum()); turn_n += int(tsel.sum())
        model.train()
        return tot / max(n, 1e-6), turn_tot / max(turn_n, 1)

    log = []
    rng = random.Random(a.seed)
    step = 0
    model.train()
    if dev_ex and rank == 0:
        l0, t0 = dev_loss()
        print(f"[sft] dev loss before: {l0:.4f} (ppl {math.exp(min(l0, 20)):.1f}) | "
              f"child-turn-only {t0:.4f}")
        log.append({"step": 0, "dev_loss": l0, "dev_loss_turn": t0})
    if kl_held and rank == 0:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            rep0 = decision_report(model, kl_held, tok.pad_token_id, dev)
        print(f"[sft] decision before: held-out p(correct) student {rep0['p_student']:.3f} teacher {rep0['p_teacher']:.3f} |gap| {rep0['gap']:.3f} | option mass student {rep0['mass_student']:.3f} teacher {rep0['mass_teacher']:.3f}")
        log.append({"step": 0, "decision": rep0})
    t0 = time.time()
    done = False
    while not done:
        rng.shuffle(train_ex)
        for i in range(0, len(train_ex), a.batch_size * a.grad_accum):
            chunk = train_ex[i:i + a.batch_size * a.grad_accum]
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for j in range(0, len(chunk), a.batch_size):
                if (j // a.batch_size) % world != rank:
                    continue
                b = collate(chunk[j:j + a.batch_size], tok.pad_token_id)
                b = {k: v.to(dev) for k, v in b.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    loss = weighted_loss(model, b, a.trace_kl) / a.grad_accum
                loss.backward()
                loss_acc += float(loss.detach())
            anc = None
            if anchor_items:
                lay = [int(x) for x in a.anchor_layers.split(",")]
                ch_all = rng.sample(anchor_items, a.anchor_items); anc = 0.0
                for j in range(0, len(ch_all), 4):
                    if (j // 4) % world != rank:
                        continue
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        l = anchor_loss(model, ch_all[j:j + 4], tok.pad_token_id, dev, lay, a.anchor_mode, anchor_V) * (a.anchor_lambda * len(ch_all[j:j + 4]) / len(ch_all))
                    l.backward(); anc += float(l.detach()) / a.anchor_lambda
            dkl = None
            if kl_train:
                batch_items = rng.sample(kl_train, min(a.kl_items, len(kl_train)))
                dkl = 0.0
                for j in range(0, len(batch_items), 4):
                    if (j // 4) % world != rank:
                        continue
                    ch = batch_items[j:j + 4]
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        l = decision_kl(model, ch, tok.pad_token_id, dev, a.kl_three_way) * (a.kl_lambda * len(ch) / len(batch_items))
                    l.backward(); dkl += float(l.detach()) / max(a.kl_lambda, 1e-9)
            if world > 1:
                for p in train_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                sc = torch.tensor([loss_acc, dkl or 0.0, anc or 0.0], device=dev); dist.all_reduce(sc, op=dist.ReduceOp.SUM)
                loss_acc = float(sc[0]); dkl = float(sc[1]) if dkl is not None else None; anc = float(sc[2]) if anc is not None else None
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step(); sched.step()
            step += 1
            if rank == 0 and (step % 10 == 0 or step == 1):
                el = time.time() - t0
                print(f"  step {step:>5}/{total_steps}  loss {loss_acc:.4f}" + (f"  dKL {dkl:.4f}" if dkl is not None else "") + (f"  anchor {anc:.4f}" if anc is not None else "") + f"  lr {sched.get_last_lr()[0]:.2e}  "
                      f"{el / step:.1f}s/step  eta {(total_steps - step) * el / step / 60:.0f}min")
                log.append({"step": step, "loss": loss_acc, "dkl": dkl, "lr": sched.get_last_lr()[0]})
            if rank == 0 and kl_held and (step % 500 == 0 or step == total_steps):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    rep_ = decision_report(model, kl_held, tok.pad_token_id, dev)
                print(f"  [decision] step {step}: held-out p(correct) student {rep_['p_student']:.3f} teacher {rep_['p_teacher']:.3f} |gap| {rep_['gap']:.3f} | option mass student {rep_['mass_student']:.3f} teacher {rep_['mass_teacher']:.3f}")
                log.append({"step": step, "decision": rep_})
            if rank == 0 and a.eval_every and step % a.eval_every == 0 and dev_ex:
                dl, dt = dev_loss()
                print(f"  [dev] step {step}: loss {dl:.4f} (ppl {math.exp(min(dl, 20)):.1f}) | "
                      f"child-turn-only {dt:.4f}")
                log.append({"step": step, "dev_loss": dl, "dev_loss_turn": dt})
            if rank == 0 and a.save_every and step % a.save_every == 0:
                pol.save(str(out_dir / f"adapter_step{step}"))
            if step >= total_steps:
                done = True
                break
    if world > 1:
        dist.barrier()
        if rank != 0:
            dist.barrier()                    # wait for rank 0 to save, then leave together (a rank that tears down NCCL
            dist.destroy_process_group(); return   # first left rank 0 hanging in destroy_process_group, chain W2 AT4gR)
    final, final_turn = dev_loss() if dev_ex else (None, None)
    if final is not None:
        print(f"[sft] dev loss after: {final:.4f} (ppl {math.exp(min(final, 20)):.1f}) | "
              f"child-turn-only {final_turn:.4f}  <- the cross-arm number")
        log.append({"step": step, "dev_loss": final, "dev_loss_turn": final_turn})
    adapter = pol.save(str(out_dir / "adapter"))
    summary = {"model": model_name, "preset": a.preset, "qlora": qlora, "gradient_checkpointing": gckpt,
               "activity_conditioning": a.activity, "utt_sep": a.utt_sep, "by_activity": dict(by_act),
               "lora": {"r": a.lora_r, "alpha": a.lora_alpha, "dropout": a.lora_dropout,
                        "target_modules": a.lora_target_modules or "all-linear",
                        "exclude_modules": a.lora_exclude_modules},
               "train_examples": len(train_ex), "by_bin": by_bin, "dev_examples": len(dev_ex),
               "steps": step, "tokens": n_tok, "target_tokens": n_tgt, "dev_loss_final": final, "dev_loss_turn_final": final_turn,
               "adapter": adapter, "wall_s": round(time.time() - t0), "args": vars(a),
               "config": asdict(cfg), "log": log}
    (out_dir / "sft_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print(f"[sft] saved adapter -> {adapter}\n[sft] summary -> {out_dir / 'sft_summary.json'}")
    if world > 1:
        dist.barrier(); dist.destroy_process_group()

    if a.eval_transfer:
        from eval_transfer import transfer_eval
        cfg.out_dir = str(out_dir)
        print("== zero-shot P1-P7 transfer eval of the SFT'd policy (held-out battery) ==")
        res = transfer_eval(cfg, pol, f"{model_name}+sft", step=None)
        (out_dir / "transfer_after_sft.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
