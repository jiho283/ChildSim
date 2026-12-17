#!/usr/bin/env python3
"""Fast replay generation with vLLM -- the same protocol as `generate.py --task replay`,
batched instead of one HTTP/forward call per slot.

WHY A SEPARATE ENTRY POINT. generate.py's backend interface is one `complete()` per slot
(that is what an API backend wants, and `hf` inherits it: 2,034 slots ~= 1 GPU-hour). vLLM's
whole advantage is that the 2,034 prompts of a bin go in ONE `llm.generate` call with
continuous batching. So this script keeps generate.py's *semantics* and replaces only the
loop: every prompt, every row field and the utterance split come from generate.py's own
functions --

    load_replay_slots / _replay_messages / build_replay_system_prompt / to_utterances / make_row
    + policy_hf.format_prompt  (the chat template, byte-identical to scripts/train/sft.py)

-- so a file written here is indistinguishable from one written by generate.py --task replay,
and replay_score.py / surface_score.py / tom_score.py / ladder.py read it unchanged. If the
prompt builder changes, both paths change together; nothing is duplicated here.

LoRA. `--adapter DIR` serves a PEFT adapter through vLLM's LoRA path (`enable_lora=True`),
which is how an SFT'd child is evaluated: same base weights, same prompts, adapter on.

Decoding is left at the arm-comparable defaults (temperature 1.0, 256 new tokens = generate.py's
DIALOGUE_MAX_TOKENS). Do NOT add a repetition penalty to make a small model look better --
a degenerate loop is a real property of the arm and the scorers should see it.

  python scripts/generate_vllm.py --model Qwen/Qwen3.5-0.8B --strategy baseline \
      --out-dir data/generated/eng/local/qwen3.5-0.8b_base
  python scripts/generate_vllm.py --model Qwen/Qwen3.5-0.8B \
      --adapter data/train_runs/sft_qwen3.5-0.8b_reg/adapter \
      --out-dir data/generated/eng/local/qwen3.5-0.8b_sft
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

# vLLM starts its engine core in a subprocess. Importing generate.py/policy_hf first touches
# torch (and so CUDA), and a forked child cannot re-initialise CUDA -- so ask for spawn before
# anything imports vllm. Set it here rather than in the caller: this file is the only place
# that knows both halves of the constraint.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE / "train"))
import generate  # noqa: E402
from policy_hf import format_prompt  # noqa: E402

# Free-running <think> room per round when --thinking is on and no --think-budget is given.
# The Exp 8/9 arms write ~25 (short) / ~105 (long, median; p90 140) trace tokens; 768 leaves a
# run-on room to close on its own, and a trace that still has not closed is closed by us and
# counted in `trace_truncated` rather than leaking into the visible answer (see run_probes.ask).
TRACE_CAP = 768

BINS = ["2-3", "4", "5-6", "7-8", "9-10"]


def build_prompts(tok, slots, age_bin, lang, strategy, activity, thinking=False):
    """-> (prompts, slots_used). One prompt per slot, ending where the child turn begins.

    `thinking` has to be threaded here, not defaulted: an Exp 8 arm is TRAINED on
    `<think>{trace}</think>\n\n{turn}` targets, so evaluating it with the channel closed
    asks it for a turn whose training distribution never occurred -- Qwen3.5's template
    pre-closes an empty block when thinking is off, and the model would meet a
    `<think>\n\n</think>` it was never trained to follow. It stays FALSE by default so
    every pre-Exp-8 arm reproduces byte-for-byte."""
    prompts, used = [], []
    for slot in slots:
        ctx = slot["context"]
        act = activity if activity is not None else slot.get("activity")
        system = generate.build_replay_system_prompt(age_bin, lang, strategy, ctx, act)
        messages = generate._replay_messages(ctx, lang)
        prompts.append(format_prompt(tok, system, messages, thinking))
        used.append((slot, act))
    return prompts, used


def rows_from_output(text, slot, act, age_bin, lang, model_label, strategy):
    rows = []
    for utt in generate.to_utterances(text):
        row = generate.make_row(utt, age_bin, lang, slot["child_uid"], 0, model_label, strategy)
        row.update({"task": "replay", "slot_id": slot["slot_id"],
                    "gold": slot["gold"], "gold_n_tokens": slot["gold_n_tokens"],
                    "source_file": slot["file"],
                    "prompt_role": slot.get("prompt_role", "adult"),
                    "activity": act,
                    "peer_turns": slot.get("peer_turns", 0),
                    "target_speaker": slot.get("target_speaker", "CHI")})
        rows.append(row)
    return rows


def run_probes(llm, tok, sp_probe, sp_ctrl, battery: dict, age_bin: str, lang: str, strategy: str,
               label: str, reps: int, items_per_template: int, max_items_per_probe, seed: int,
               reask: bool = True, activity: str | None = None, thinking: bool = False,
               think_budget: int = 0):
    """Mode C battery, batched WITHOUT changing the protocol.

    A trial is a multi-turn EPISODE and the turns depend on each other: the (optional) Happe
    comprehension question first, then the scored ToM question, then the memory/reality controls --
    each asked in the same history, after the model's own previous answer. generate.generate_probes
    runs that episode per trial; here the episode is advanced in ROUNDS, one batched llm.generate per
    round across all trials, so trial k's history is still exactly its own. Same rows, same field
    names, same `control_protocol: episode`, so tom_probe_eval reads the output unchanged.

    ONE NEUTRAL RE-ASK (2026-09-14, `--no-reask` to reproduce earlier runs). A non-answer --
    empty, an interjection, an explicit refusal, or a bare yes/no to a question that is not a
    yes/no question -- gets the question again, verbatim, behind a fixed neutral frame, exactly
    once, on the scored question AND on every control. The trigger is generate.non_answer_reason
    and is CONTENT-BLIND; `response_first` keeps what was said before the re-ask.
    """
    from vllm import SamplingParams  # noqa: PLC0415

    # ADMINISTRATION FRAME (2026-09-14). E[p,b] comes from TEST administration -- a child seated
    # and read the items -- while the persona prompt puts the model in free conversation, and the
    # two are different populations: a conversing 4-year-old takes an offered A-or-B choice only
    # 52% of the time and 74% of the misses share no content word with the question, so grading
    # conversational behaviour against a tested child's norm measures the frame, not the child.
    # `activity="language_test"` is the frame, and it is not invented here: it is one of the 12
    # tags in activity_tag.py ("Right now a grown-up is giving you a school-type test and is
    # waiting for the answer"), so the SFT'd model has seen what a child sounds like in it. The
    # line describes the SCENE only -- never how to answer -- like every other activity line.
    system = generate.build_system_prompt(age_bin, lang, strategy, activity)
    scen_key, q_key = f"scenario_{lang}", f"question_{lang}"
    trials = []
    for probe in battery["probes"]:
        items = generate.select_probe_items(probe["items"], max_items_per_probe, items_per_template, seed)
        for item in items:
            for rep in range(reps):
                trials.append({
                    "probe": probe, "item": item, "rep": rep,
                    "scenario": item.get(scen_key) or item["scenario_en"],
                    "question": item.get(q_key) or item["question_en"],
                    "controls": item.get("controls") or [],
                    "pre_q": item.get(f"question_comprehension_{lang}") or item.get("question_comprehension_en"),
                    "messages": [], "row": {},
                })

    def ask(idxs, sp):
        """One batched round: each selected trial's current history -> one completion.

        THINK BUDGET (`--think-budget N`, 2026-09-14). Capacity is the one thing that moves Mode C
        and the reasoning trace is where it is spent -- 9B base writes 1,120-1,846 words of
        deliberation on "which snack will Grace pick", which is not a four-year-old's process. So
        the trace gets an explicit budget, implemented the only way that keeps an ANSWER: generate
        at most N tokens with `</think>` as a stop, then CLOSE the block ourselves and generate the
        visible turn in a second pass. Cutting `max_tokens` instead would leave the block open and
        the turn empty -- the Exp 7 failure again. N=0 is byte-identical to thinking off.
        """
        if not idxs:
            return []
        prompts = [format_prompt(tok, system, trials[i]["messages"], thinking) for i in idxs]
        if thinking:
            # TWO PASSES WHENEVER THE CHANNEL IS OPEN (2026-09-21). Until this date only the
            # --think-budget path did this; the free-trace path generated trace + answer in ONE
            # call with the ROUND's max_tokens. That was fine for the scored question (256+1024)
            # and silently wrong for the control and comprehension rounds, which are capped at
            # CONTROL_MAX_TOKENS = 64 because a real child's memory answer is one phrase: an arm
            # trained to write ~105-token traces hit the cap before `</think>`, strip_reasoning
            # found no block to strip, and the TRUNCATED TRACE was recorded as the control answer
            # (measured on the Exp 8/9 reasoning arms: 98% of control responses were exactly 64
            # tokens, 54-64% read as trace text, and the comprehension gate then excluded 60-69%
            # of P2/P3/P5 trials; on Faux Pas the all-or-nothing rule zeroed them). So the trace
            # now always gets its own room -- TRACE_CAP or --think-budget -- and is closed by us
            # before the visible answer is generated with the round's own budget. A trace that
            # closes itself inside the cap is byte-identical to the old single pass.
            from vllm import SamplingParams as _SP  # noqa: PLC0415
            cap = think_budget or TRACE_CAP
            pre = llm.generate(prompts, _SP(temperature=sp.temperature, top_p=sp.top_p, top_k=sp.top_k,
                                            max_tokens=cap, stop=["</think>"]))
            traces = [o.outputs[0].text for o in pre]
            for i, t, o in zip(idxs, traces, pre):
                trials[i].setdefault("traces", []).append(t)
                if o.outputs[0].finish_reason == "length":
                    trials[i]["trace_truncated"] = trials[i].get("trace_truncated", 0) + 1
            prompts = [p + t + "</think>\n\n" for p, t in zip(prompts, traces)]
        outs = llm.generate(prompts, sp)
        # (Before 2026-09-21 the free-running trace was recovered here from the single-pass
        # output; with thinking on, every round is now two-pass and `traces` is already filled
        # above. With thinking off there is no block to keep.)
        return [generate.strip_reasoning(o.outputs[0].text).strip() for o in outs]

    # round 1: comprehension question (only the trials whose item declares one)
    pre_idx = [i for i, t in enumerate(trials) if t["pre_q"]]
    for i in pre_idx:
        t = trials[i]
        t["messages"] = [{"role": "user", "content": f"{t['scenario']}\n\n{t['pre_q']}".strip()}]
    for i, resp in zip(pre_idx, ask(pre_idx, sp_ctrl)):
        t = trials[i]
        t["row"]["comprehension_response"] = resp
        t["row"]["comprehension_protocol"] = "pre-question"
        t["messages"] += [{"role": "assistant", "content": resp},
                          {"role": "user", "content": t["question"]}]

    # round 2: the scored ToM question
    for t in trials:
        if not t["pre_q"]:
            t["messages"] = [{"role": "user", "content": f"{t['scenario']}\n\n{t['question']}".strip()}]
    allidx = list(range(len(trials)))
    for i, resp in zip(allidx, ask(allidx, sp_probe)):
        trials[i]["row"]["response"] = resp
        trials[i]["messages"].append({"role": "assistant", "content": resp})

    # `field` is "response" (the scored question) or ("ctrl", c_i) (the c_i-th control).
    def read(i, field):
        r = trials[i]["row"]
        return r["response"] if field == "response" else r["control_responses"][field[1]]["response"]

    def keep_first(i, field, resp, reason):
        """First answer -> `response_first`; the re-asked one takes its place, so every
        scorer reads the file unchanged and the pre-re-ask answer stays auditable."""
        r = trials[i]["row"]
        tgt = r if field == "response" else r["control_responses"][field[1]]
        tgt["response_first"], tgt["reask"], tgt["reask_reason"] = tgt["response"], True, reason
        tgt["response"] = resp

    def reask_round(idxs, field, question_of, sp):
        """One extra batched round for the trials whose answer was a non-answer. Fires at
        most once -- the protocol allows one neutral prompt, not a loop that retries until
        the model says something scoreable."""
        if not reask:
            return
        hits, why = [], {}
        for i in idxs:
            r = generate.non_answer_reason(read(i, field), question_of(i), lang)
            if r:
                hits.append(i); why[i] = r
        if not hits:
            return
        for i in hits:
            trials[i]["messages"].append(
                {"role": "user", "content": generate.reask_prompt(question_of(i), lang)})
        for i, resp in zip(hits, ask(hits, sp)):
            keep_first(i, field, resp, why[i])
            trials[i]["messages"].append({"role": "assistant", "content": resp})

    reask_round(allidx, "response", lambda i: trials[i]["question"], sp_probe)

    # rounds 3..n: controls, one round per control position
    n_ctrl = max((len(t["controls"]) for t in trials), default=0)
    for c_i in range(n_ctrl):
        idxs = [i for i, t in enumerate(trials) if len(t["controls"]) > c_i]
        for i in idxs:
            t = trials[i]
            c = t["controls"][c_i]
            t["messages"].append({"role": "user", "content": c.get(f"question_{lang}") or c["question_en"]})
        for i, resp in zip(idxs, ask(idxs, sp_ctrl)):
            t = trials[i]
            t["row"].setdefault("control_responses", []).append(
                {"kind": t["controls"][c_i].get("kind"), "response": resp})
            t["row"]["control_protocol"] = "episode"
            t["messages"].append({"role": "assistant", "content": resp})
        # the comprehension gate drops a WHOLE trial on these answers, so a non-answer here
        # costs more than one on the scored question -- same rule, same single re-ask.
        reask_round(idxs, ("ctrl", c_i),
                    lambda i, _c=c_i: (trials[i]["controls"][_c].get(f"question_{lang}")
                                       or trials[i]["controls"][_c]["question_en"]), sp_ctrl)

    rows = []
    for t in trials:
        row = {"probe": t["probe"]["id"], "item": t["item"]["id"], "rep": t["rep"],
               "target_bin": age_bin, "language": lang, "prompt_strategy": strategy,
               "model": label, "reask_protocol": "neutral_once" if reask else "none",
               "probe_frame": activity or "none",
               "thinking": thinking,
               "think_budget": think_budget,
               "think_trace": (t.get("traces") or [None])[0] if thinking else None,
               # how many rounds of this episode had their trace force-closed at the cap
               "trace_truncated": t.get("trace_truncated", 0) if thinking else None}
        row.update(t["row"])
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="replay", choices=["replay", "probe"],
                    help="replay = paired next-child-turn on real CHILDES slots (Mode A/B/P); "
                         "probe = the Mode C battery, episodes batched round by round")
    ap.add_argument("--battery", default="data/probes/tom_battery_generated.json")
    ap.add_argument("--reps", type=int, default=1,
                    help="probe: replicate answers per item (Exp 7 used reps=1 with 24 items per "
                         "template -- the ITEMS are the replicates and the CI unit)")
    ap.add_argument("--items-per-template", type=int, default=24)
    ap.add_argument("--max-items-per-probe", type=int, default=None)
    ap.add_argument("--think-budget", type=int, default=0,
                    help="cap the <think> trace at N tokens, then close it and generate the "
                         "answer in a second pass. 0 = uncapped (or thinking off). The capacity knob "
                         "policy_hf.py describes as the arm a/b contrast, made measurable")
    ap.add_argument("--thinking", action="store_true",
                    help="let the model emit a <think> block before the answer (replay AND probe). Qwen3.5's "
                         "template pre-CLOSES an empty one when this is off, which is how every run "
                         "so far was produced -- so the reasoning channel has never been used. "
                         "generate.strip_reasoning still removes the block before scoring, so what is "
                         "graded is the visible turn either way")
    ap.add_argument("--no-reask", dest="reask", action="store_false",
                    help="probe: disable the ONE neutral re-ask on non-answers "
                         "(reproduces runs before 2026-09-14)")
    ap.add_argument("--model", required=True, help="HF id or local path of the BASE model")
    ap.add_argument("--adapter", default=None, help="PEFT LoRA adapter dir (scripts/train/sft.py output)")
    ap.add_argument("--bins", nargs="+", default=list(BINS))
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--strategy", default="baseline",
                    choices=["none", "neutral", "baseline", "grounded", "grounded_full",
                             "grounded_mechanism", "teacher", "teacher_turn"])
    ap.add_argument("--replay-contexts", default="data/seeds/replay_contexts_v2test.json")
    ap.add_argument("--activity", default=None,
                    help="replay: force one activity everywhere (ablation); default = each slot's own "
                         "tag. probe: the ADMINISTRATION FRAME -- `language_test` states that a "
                         "grown-up is giving a test and waiting, which is the setting E[p,b] was "
                         "measured in; omit it to score the model as if the battery arrived "
                         "mid-conversation (what every run before 2026-09-14 did)")
    ap.add_argument("--max-slots", type=int, default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-label", default=None, help="what to record as `model` in every row")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0,
                    help="0 = off (vLLM ignores the model's generation_config when SamplingParams are given). HF generate() applies the\n"
                         "model's generation_config top_k (20 for Qwen3.5); --top-k 20 matches the HF backend (2026-11-18)")
    ap.add_argument("--max-tokens", type=int, default=generate.DIALOGUE_MAX_TOKENS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-lora-rank", type=int, default=32)
    ap.add_argument("--enforce-eager", action="store_true",
                    help="skip torch.compile + CUDA-graph capture. Measured on 0.8B: startup is "
                         "~2 min of (mostly CPU) compilation while generating all 2,034 slots takes "
                         "24 s -- so for one replay sweep eager can win overall. Compiled is right "
                         "when one process does many sweeps.")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = a.model_label or (f"{a.model}+{Path(a.adapter).parent.name}" if a.adapter else a.model)

    tok = AutoTokenizer.from_pretrained(a.model)
    t_start = time.time()
    llm = LLM(model=a.model, enable_lora=bool(a.adapter), max_lora_rank=a.max_lora_rank,
              tensor_parallel_size=a.tensor_parallel_size, dtype="bfloat16",
              gpu_memory_utilization=a.gpu_memory_utilization, max_model_len=a.max_model_len,
              enforce_eager=a.enforce_eager, seed=a.seed)
    startup = time.time() - t_start
    print(f"[vllm] engine up in {startup:.0f}s (enforce_eager={a.enforce_eager})")
    lora_req = LoRARequest("sft", 1, a.adapter) if a.adapter else None
    # With thinking ON and no budget the <think> block draws from the SAME allowance as the
    # turn, and a trace that eats it returns no visible turn at all. The Exp 8 arms are trained
    # to ~25 (short) and ~96 (long) trace tokens, so 256 of headroom covers the long arm's q90
    # with room for a run-on to still close; with --think-budget the block is capped separately
    # and this headroom only has to cover the turn.
    replay_max = a.max_tokens + (0 if not a.thinking else (64 if a.think_budget else 256))
    sp = SamplingParams(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, max_tokens=replay_max, seed=None)

    if a.task == "probe":
        # The frame is part of the measurement, so it defaults ON rather than being a flag a
        # future run can forget: E[p,b] was collected by seating a child down and reading the
        # items, and scoring a conversational persona against that norm measures the frame.
        # `--activity none` restores the pre-2026-09-14 administration; every row records
        # `probe_frame` either way, so a file says which one produced it.
        if a.activity is None:
            a.activity = "language_test"
        elif a.activity == "none":
            a.activity = None
        print(f"[vllm] probe administration frame: {a.activity or 'none (mid-conversation)'}")
        battery = json.loads(Path(a.battery).read_text(encoding="utf-8"))
        valid = (battery.get("_meta") or {}).get("valid_bins")
        # With thinking ON the <think> block is drawn from the SAME budget as the answer, and a
        # reasoning run that exhausts it returns an empty visible turn -- the Exp 7 failure
        # (400s + blank responses) in a different costume. Give the block its own room.
        probe_max = generate.PROBE_MAX_TOKENS + (1024 if a.thinking else 0)
        sp_probe = SamplingParams(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, max_tokens=probe_max)
        sp_ctrl = SamplingParams(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                                 max_tokens=generate.CONTROL_MAX_TOKENS)
        man = {"model": a.model, "adapter": a.adapter, "battery": a.battery, "label": label,
               "reps": a.reps, "items_per_template": a.items_per_template, "bins": {}}
        for b in a.bins:
            if valid and b not in valid:
                print(f"[vllm] probe {b}: battery declares valid_bins={valid} -- skipped")
                continue
            t0 = time.time()
            rows = run_probes(llm, tok, sp_probe, sp_ctrl, battery, b, a.lang, a.strategy, label,
                              a.reps, a.items_per_template, a.max_items_per_probe, a.seed,
                              reask=a.reask, activity=a.activity, thinking=a.thinking,
                              think_budget=a.think_budget)
            path = out_dir / f"probes_{b}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[vllm] probe {b}: {len(rows)} trials in {time.time() - t0:.0f}s -> {path}")
            man["bins"][b] = {"trials": len(rows), "seconds": round(time.time() - t0, 1)}
        (out_dir / "vllm_probe_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
        print(f"[vllm] manifest -> {out_dir / 'vllm_probe_manifest.json'}")
        return

    manifest = {"model": a.model, "adapter": a.adapter, "strategy": a.strategy,
                "startup_seconds": round(startup, 1), "enforce_eager": a.enforce_eager,
                "label": label, "temperature": a.temperature, "max_tokens": a.max_tokens,
                "replay_contexts": a.replay_contexts, "activity_override": a.activity,
                # Record the channel, do not leave it to be inferred. A reader could recover it
                # from think_leak_slots (100% means the block was open, 0% that the template
                # pre-closed it), but that is evidence surviving by accident, not a record -- and
                # it is the one setting an Exp 8 arm cannot be read without.
                "thinking": a.thinking, "think_budget": a.think_budget,
                "effective_max_tokens": replay_max, "bins": {}}
    for b in a.bins:
        slots = generate.load_replay_slots(a.replay_contexts, a.lang, b)
        if a.max_slots:
            slots = slots[:a.max_slots]
        prompts, used = build_prompts(tok, slots, b, a.lang, a.strategy, a.activity, a.thinking)
        t0 = time.time()
        if a.thinking and a.think_budget:
            # Same two-pass shape run_probes uses: cap the trace, close the block ourselves,
            # then generate the turn. Without it an overrun returns NO visible turn at all
            # (strip_reasoning's documented verdict), which reads as an empty row rather than
            # as the run-on it is.
            sp_tr = SamplingParams(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                                   max_tokens=a.think_budget, stop=["</think>"])
            tr_out = llm.generate(prompts, sp_tr, lora_request=lora_req)
            traces = [o.outputs[0].text for o in tr_out]
            prompts = [p + t + "</think>\n\n" for p, t in zip(prompts, traces)]
        else:
            traces = [None] * len(prompts)
        outs = llm.generate(prompts, sp, lora_request=lora_req)
        dt = time.time() - t0
        rows, leaks, unclosed, tr_toks = [], 0, 0, []
        for (slot, act), o, tr in zip(used, outs, traces):
            raw = o.outputs[0].text
            if tr is None:
                # Measure the emitted trace whether or not --thinking was passed. The Exp 8
                # arms were TRAINED with the channel nominally off -- Qwen3.5's template
                # pre-closes an empty block, and the target then opens its own -- so those
                # arms emit a trace on the default prompt and this counter is the only
                # evidence the reasoning actually happened.
                if "</think>" in raw:
                    tr_toks.append(len(raw.rsplit("</think>", 1)[0].split()))
                elif raw.lstrip().startswith("<think>"):
                    unclosed += 1
            if "<think>" in raw or "</think>" in raw:
                leaks += 1
            # local models re-open a reasoning block mid-answer even with thinking off; only the
            # visible turn is a child utterance (generate.strip_reasoning documents the measured rate)
            text = generate.strip_reasoning(raw)
            # keep the trace on the replay rows too (2026-09-21, Exp 10 coupling readout): the
            # probe path always had `think_trace`; replay rows only carried the visible turn
            trace_txt = tr if tr is not None else (raw.rsplit("</think>", 1)[0] if "</think>" in raw else None)
            if trace_txt is not None:
                trace_txt = trace_txt.replace("<think>", "").strip()
            slot_rows = rows_from_output(text, slot, act, b, a.lang, label, a.strategy)
            for r in slot_rows:
                r["think_trace"] = trace_txt
            rows.append(slot_rows)
        flat = [r for rs in rows for r in rs]
        path = out_dir / f"replay_{b}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in flat:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        empty = sum(1 for rs in rows if not rs)
        extra = ""
        if tr_toks or unclosed:
            med = statistics.median(tr_toks) if tr_toks else 0
            extra = f", think {med:.0f} words median, {unclosed} unclosed"
        print(f"[vllm] {b}: {len(prompts)} slots -> {len(flat)} utts in {dt:.0f}s "
              f"({len(prompts)/max(dt,1e-9):.1f} slots/s, {empty} empty, "
              f"{leaks} think-leak{extra}) -> {path}")
        manifest["bins"][b] = {"slots": len(prompts), "utts": len(flat), "empty": empty,
                               "think_leak_slots": leaks, "seconds": round(dt, 1),
                               "think_unclosed": unclosed,
                               "think_words_median": (statistics.median(tr_toks) if tr_toks else None)}
    (out_dir / "vllm_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"[vllm] manifest -> {out_dir / 'vllm_manifest.json'}")


if __name__ == "__main__":
    main()
