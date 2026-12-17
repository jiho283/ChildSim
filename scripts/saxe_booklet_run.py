#!/usr/bin/env python3
"""Administer the Saxe/Richardson ToM BOOKLET (data/probes/saxe_booklet.json) to a child-LLM.

The booklet is a STORY, not a list of independent items: every question is asked inside one
continuing session, the experimenter's next line depends on the child's last answer (the
script's "If right / If wrong" feedback), and the same/opposite desire items are relative to a
preference the child stated a moment earlier. So one (booklet x requested bin x rep) is ONE
multi-turn EPISODE, advanced turn by turn; episodes are independent of each other and are
batched round by round (the same shape as generate_vllm.run_probes).

Protocol fidelity choices (all recorded in every row):
  * system prompt = generate.build_system_prompt(bin, lang, strategy, activity) with the
    test-administration frame `language_test` by default -- the frame the children were in;
  * bin `4` gets Booklet 2's 3-4-year-old version (asterisked items skipped, 1.5 / 8.5 added),
    exactly as in the norming study;
  * an EMPTY reply is re-asked once (the coder marks a non-response NA); a refusal or
    "I don't know" is NOT re-asked -- the coder scores it 0;
  * reasoning arms run every turn in two passes (trace <= --think-budget|768 with `</think>`
    stop, then the visible answer), so a long trace never eats the answer and the trace is kept;
  * forced-choice option order is BALANCED by default (2026-10-29): every item is shown in script order in half the reps
    and reversed in the other half (--reps even). The script puts the false-belief answer first in every location /
    expectation item (9/9), so script order scores a last-option habit as the reality error. --option-order script
    reproduces the runs before 2026-10-29 (all of them script order unless the manifest says swap); each row records
    the order it saw. Yes/no items (moral reasoning: false-belief 'no' 9/9, true-belief 'yes' 3/3) cannot be reordered
    -- saxe_booklet_score.py reports the yes-rate on them so a yes-bias is visible.

Backends: --backend vllm (a merged local model; the trained arms) | gemini | gpt | anthropic
(generate.py's API backends) | mock (offline plumbing test).

Usage
  python scripts/saxe_booklet_run.py --backend mock --reps 2 --out-dir /tmp/saxe_mock
  CUDA_VISIBLE_DEVICES=0 python scripts/saxe_booklet_run.py --backend vllm \
      --model data/train_runs/sft_qwen3.5-9b_nlsep/merged --model-label SFT_9b --reps 8 \
      --out-dir data/generated/eng/saxe/SFT_9b
  # reasoning arm:  ... --thinking
Then: python scripts/saxe_booklet_score.py --responses-dir data/generated/eng/saxe/SFT_9b --judge llm
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE / "train"))
import generate  # noqa: E402

TRACE_CAP = 768
ANSWER_MAX_TOKENS = 96          # forced choice / control / preference: a phrase
EXPLAIN_MAX_TOKENS = 256        # explanation items: a sentence or two
BIN_ORDER = ["4", "5-6", "7-8", "9-10", "11-12"]

_YES_RE = re.compile(r"^\W*(yes|yeah|yep|yup|ya|uh[- ]?huh|m+[- ]?hm+|mhm+|sure|of course|he is|she is|it is|they are|i think so)\b", re.I)
_NO_RE = re.compile(r"^\W*(no|nope|nah|not really|uh[- ]?uh|he isn'?t|she isn'?t|it isn'?t|no way|i don'?t think so)\b", re.I)


# --------------------------------------------------------------------------- #
# Answer classification (shared with the scorer via import)
# --------------------------------------------------------------------------- #
def key_hit(key: str, low: str) -> bool:
    """Word-START match. Keys of 4+ letters may continue into the word (dinosaur->dinosaurs,
    sand->sandbox, horse->horses, strawberr->strawberries); short keys (no, yes, up, top, bag)
    must match the whole word, or 'no' fires inside 'know' and 'up' inside 'upset'."""
    k = key.strip().lower()
    if not k:
        return False
    tail = r"" if len(k) >= 4 else r"(?![a-z0-9])"
    return re.search(r"(?<![a-z0-9])" + re.escape(k) + tail, low) is not None


def classify_choice(response: str, options: list[str], keys: list[list[str]]) -> int | None:
    """Which option did the child COMMIT to? Index, or None when neither / both are named.
    Yes/no items are options ['yes','no'] and use the sentence-initial regexes first, so
    'No, she didn't know' -> no (not 'yes' because 'know'... keys are boundary-matched anyway)."""
    text = generate.strip_reasoning(response or "").strip()
    low = text.lower()
    if [o.lower() for o in options] == ["yes", "no"]:
        y, n = bool(_YES_RE.match(text)), bool(_NO_RE.match(text))
        if y != n:
            return 0 if y else 1
    hits = [i for i, ks in enumerate(keys) if any(key_hit(k, low) for k in ks)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) == 2:
        # both named: take the one that is NOT negated ("not the bush, the house") -> the last
        # mentioned option wins only if the first is preceded by a negation word within 4 tokens
        pos = []
        for i, ks in enumerate(keys):
            m = min((low.find(k.lower()) for k in ks if k.lower() in low), default=10**9)
            pos.append((m, i))
        pos.sort()
        first_start = pos[0][0]
        pre = low[max(0, first_start - 24):first_start]
        if re.search(r"\b(not|n't|no|never|instead of|rather than)\b", pre):
            return pos[1][1]
        return None
    return None


def is_empty_reply(response: str) -> bool:
    t = generate.strip_reasoning(response or "").strip()
    return not t or bool(re.fullmatch(r"\W*(h+m+|m+h*|u+h+|u+m+|\.\.\.|\?+)?\W*", t, re.I))


# --------------------------------------------------------------------------- #
# Episodes
# --------------------------------------------------------------------------- #
GRADE_LINE = {"4": "preschool", "5-6": "kindergarten", "7-8": "second grade", "9-10": "fourth grade",
              "11-12": "sixth grade"}


def flatten_steps(booklet: dict, age_bin: str) -> list[dict]:
    """The steps of every story in the booklet, in order, filtered for this bin's version."""
    under5 = age_bin == "4"
    out = []
    for st in booklet["stories"]:
        for s in st["steps"]:
            if s.get("skip_under5") and under5:
                continue
            if s.get("only_under5") and not under5:
                continue
            d = dict(s)
            d["story"] = st["id"]
            out.append(d)
    return out


class Episode:
    def __init__(self, ep_id: str, booklet: dict, age_bin: str, rep: int, option_order: str, rng: random.Random):
        self.id = ep_id
        self.booklet = booklet["id"]
        self.bin = age_bin
        self.rep = rep
        self.steps = flatten_steps(booklet, age_bin)
        self.ptr = 0
        self.pending: list[str] = []
        self.vars = {"grade": GRADE_LINE[age_bin]}
        self.messages: list[dict] = []
        self.rows: list[dict] = []
        self.option_order = option_order
        self.n_opt = 0                        # option-bearing steps rendered so far (balanced order)
        self.rng = rng
        self.current: dict | None = None      # the ask/pref step awaiting an answer
        self.reasked = False
        self.done = False
        self.traces: list[str | None] = []

    # -- rendering -------------------------------------------------------------------------
    def _swap(self, step: dict) -> bool:
        if not step.get("options") or "{optA}" not in step["text"]:
            return False
        if self.option_order == "swap":
            return True
        if self.option_order == "random":
            return self.rng.random() < 0.5
        if self.option_order == "balanced":      # exactly half the reps of every item swapped (even --reps)
            self.n_opt += 1
            return (self.rep + self.n_opt) % 2 == 1
        return False

    def render(self, step: dict) -> tuple[str, dict]:
        text = step["text"]
        info = {}
        if step.get("options"):
            swap = self._swap(step)
            order = [1, 0] if swap else [0, 1]
            opts = step["options"]
            text = text.replace("{optA}", opts[order[0]]).replace("{optB}", opts[order[1]])
            info["options_rendered"] = [opts[order[0]], opts[order[1]]]
            info["option_order"] = "swapped" if swap else "script"
        for k, v in self.vars.items():
            if isinstance(v, str):
                text = text.replace("{" + k + "}", v)
        return text, info

    def next_user_message(self) -> str | None:
        """Consume narration up to the next question; return the experimenter turn, or None at end."""
        while self.ptr < len(self.steps):
            s = self.steps[self.ptr]
            self.ptr += 1
            if s["kind"] == "narrate":
                txt, _ = self.render(s)
                self.pending.append(txt)
                continue
            txt, info = self.render(s)
            self.current = {"step": s, "rendered": txt, **info}
            msg = "\n\n".join(self.pending + [txt]).strip()
            self.pending = []
            return msg
        self.done = True
        return None

    # -- answers -----------------------------------------------------------------------------
    def resolve_correct(self, step: dict) -> int | None:
        c = step.get("correct")
        if c is None:
            return None
        if c in ("yes", "no"):
            return 0 if c == "yes" else 1
        if c == "same":
            return self.vars.get(f"_{self._pid_for(step)}_idx")
        if c == "opposite":
            i = self.vars.get(f"_{self._pid_for(step)}_idx")
            return None if i is None else 1 - i
        return int(c)

    def _pid_for(self, step: dict) -> str | None:
        m = re.search(r"\{(p\d)(?:_other)?\}", step["text"])
        return m.group(1) if m else None

    def record(self, response: str, trace: str | None, truncated: bool, reasked: bool, first: str | None,
               model_label: str, meta: dict) -> None:
        cur = self.current
        step = cur["step"]
        visible = generate.strip_reasoning(response or "").strip()
        row = {
            "booklet": self.booklet, "story": step["story"], "target_bin": self.bin, "rep": self.rep,
            "episode": self.id, "step_index": self.ptr - 1,
            "qid": step.get("qid") or f"PREF_{step.get('pid')}", "kind": step["kind"],
            "qtype": step.get("qtype", "Preference"), "concept": step.get("concept"),
            "coded": bool(step.get("coded", False)) if step["kind"] == "ask" else False,
            "visual": step.get("visual", "none"),
            "question": cur["rendered"],
            "options_rendered": cur.get("options_rendered"), "option_order": cur.get("option_order"),
            "response": visible, "response_first": first, "reask": reasked,
            "think_trace": trace, "trace_truncated": truncated,
            "model": model_label, **meta,
        }
        # runtime classification (needed for preference substitution and feedback branching)
        choice = None
        if step.get("options"):
            choice = classify_choice(visible, step["options"], step.get("keys") or [[o] for o in step["options"]])
        if step["kind"] == "pref":
            pid = step["pid"]
            idx = choice if choice is not None else 0
            self.vars[pid] = step["options"][idx]
            self.vars[f"{pid}_other"] = step["options"][1 - idx]
            self.vars[f"_{pid}_idx"] = idx
            row["pref_choice"] = idx
            row["pref_parsed"] = choice is not None
        else:
            correct_idx = self.resolve_correct(step)
            row["correct_index"] = correct_idx
            row["correct_option"] = (step["options"][correct_idx] if step.get("options") and correct_idx is not None else None)
            row["runtime_choice"] = choice
            row["runtime_correct"] = (choice == correct_idx) if (choice is not None and correct_idx is not None) else None
            if step.get("expect_keys") and not step.get("options"):
                row["runtime_correct"] = any(key_hit(k, visible.lower()) for k in step["expect_keys"])
            fb = step.get("feedback")
            if fb:
                ok = row["runtime_correct"]
                line = fb.get("correct") if ok else fb.get("wrong") if ok is False else None
                if ok is None:      # unclassifiable answer: the script's neutral reveal, if any
                    line = fb.get("wrong")
                if line:
                    self.pending.append(line)
                    row["feedback_given"] = line
        self.rows.append(row)
        self.messages.append({"role": "user", "content": self.messages_last_user})
        self.messages.append({"role": "assistant", "content": visible})
        self.current = None


# --------------------------------------------------------------------------- #
# Responders: (system, histories, max_tokens) -> answers  (+ traces)
# --------------------------------------------------------------------------- #
class VLLMResponder:
    def __init__(self, model: str, thinking: bool, think_budget: int, temperature: float, top_p: float,
                 seed: int, gpu_mem: float, max_model_len: int, enforce_eager: bool, tp: int = 1):
        from transformers import AutoTokenizer  # noqa: PLC0415
        from vllm import LLM, SamplingParams  # noqa: PLC0415
        from policy_hf import format_prompt  # noqa: PLC0415
        self.tok = AutoTokenizer.from_pretrained(model)
        t0 = time.time()
        self.llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=gpu_mem, max_model_len=max_model_len,
                       enforce_eager=enforce_eager, seed=seed, tensor_parallel_size=tp,
                       disable_custom_all_reduce=tp > 1)   # A6000 pairs without NVLink: custom all-reduce dies with "invalid argument"
        print(f"[vllm] engine up in {time.time() - t0:.0f}s")
        self.SP = SamplingParams
        self.fmt = format_prompt
        self.thinking, self.budget = thinking, think_budget
        self.temperature, self.top_p = temperature, top_p
        self.name = "vllm"

    def respond(self, system: str, histories: list[list[dict]], max_tokens: int):
        prompts = [self.fmt(self.tok, system, h, self.thinking) for h in histories]
        traces, trunc = [None] * len(prompts), [False] * len(prompts)
        if self.thinking:
            cap = self.budget or TRACE_CAP
            pre = self.llm.generate(prompts, self.SP(temperature=self.temperature, top_p=self.top_p,
                                                     max_tokens=cap, stop=["</think>"]), use_tqdm=False)
            traces = [o.outputs[0].text for o in pre]
            trunc = [o.outputs[0].finish_reason == "length" for o in pre]
            prompts = [p + t + "</think>\n\n" for p, t in zip(prompts, traces)]
        outs = self.llm.generate(prompts, self.SP(temperature=self.temperature, top_p=self.top_p,
                                                  max_tokens=max_tokens), use_tqdm=False)
        return [o.outputs[0].text for o in outs], traces, trunc


class HFSteerResponder:
    """Base model in transformers with a residual-stream steering vector added at one layer
    (scripts/steer/belief_steer.py). alpha = 0 is the un-steered HF control; run one requested bin per
    process so each bin gets its own alpha."""
    def __init__(self, model: str, vectors: str, layer: int, alpha: float, temperature: float, top_p: float, seed: int,
                 thinking: bool = False, extra: list | None = None, cast: dict | None = None, age_axis: bool = False,
                 loreft: str | None = None, multi: str | None = None, route_file=None, gen_only: bool = False, router: str | None = None, phase: str = "both"):
        import torch  # noqa: PLC0415
        sys.path.insert(0, str(Path(__file__).resolve().parent / "steer"))
        from belief_steer import Steered, OUT  # noqa: PLC0415
        from policy_hf import format_prompt  # noqa: PLC0415
        torch.manual_seed(seed)
        self.S = Steered(model)
        if loreft:                             # experiment 5: a trained LoReFT register intervention, base frozen
            from register_steer import attach_loreft  # noqa: PLC0415
            attach_loreft(self.S, Path(loreft))
        vp = Path(vectors) if Path(vectors).is_absolute() else OUT / vectors
        specs = [(layer, torch.load(vp)["v"][layer], alpha)]
        for ev, el, ea in (extra or []):     # a second live vector, e.g. the child-register direction
            evp = Path(ev) if Path(ev).is_absolute() else OUT / ev
            specs.append((el, torch.load(evp)["v"][el], ea))
        self.multi_bin, self.route_file = None, None
        if multi:                              # multi-axis: per-construct vectors, routed per question, this run's bin schedule
            M = OUT / "multi"
            mv, rt = torch.load(M / "vectors.pt"), torch.load(M / (router or "router.pt"))
            sch = json.loads((M / "schedule.json").read_text())
            self.S.set_multi(mv["layer"], rt, mv["v"], {c: sch[c][multi]["alpha"] for c in sch}, gen_only=gen_only)
            self.route_file = route_file
        elif age_axis:                         # experiment 7a: strength read off the model's own age axis
            ax = torch.load(OUT / "age_axis.pt"); sc = json.loads((OUT / "schedule_realfine_.json").read_text())["schedule"]
            self.S.set_age_coupled(layer, specs[0][1], ax["axis"], ax["proj"]["4"], ax["proj"]["9-10"], sc["4"]["alpha"], sc["9-10"]["alpha"])
        elif cast:                             # conditional steering: gate on the FB-minus-TB story direction
            cv = torch.load(OUT / cast["vectors"])["v"][cast["layer"]]
            self.S.set_cast(layer, specs[0][1], alpha, cv, cast["tau"])
            for sp in specs[1:]:
                pass
        else:
            self.S.set_steers(specs, gen_only=gen_only)
        self.phase, self.specs, self.model_id = phase, specs, model
        self.fmt, self.temperature, self.top_p, self.thinking = format_prompt, temperature, top_p, thinking
        self.name = f"hf-steer L{layer} a={alpha}"
        print(f"[hf-steer] {model} layer {layer} alpha {alpha} ({vp.name})", flush=True)

    def respond(self, system: str, histories: list[list[dict]], max_tokens: int):
        prompts = [self.fmt(self.S.tok, system, h, self.thinking) for h in histories]
        if self.thinking:
            st = None if self.phase == "both" else (self.specs if self.phase == "trace" else [])
            sa = None if self.phase == "both" else (self.specs if self.phase == "answer" else [])
            outs, traces = self.S.generate_think(prompts, max_new_tokens=max_tokens, temperature=self.temperature,
                                                 bs=1 if "gemma" in self.model_id.lower() else 8,
                                                 specs_trace=st, specs_answer=sa, trace_prefix=getattr(self, "trace_prefix", None))
            return outs, traces, [False] * len(outs)
        n0 = len(getattr(self.S, "route_log", []))
        bs = 1 if "gemma" in self.model_id.lower() else 16   # gemma-4 (HF, long episode histories): OOMs at 16 and at 4 on 48 GB
        outs = self.S.generate(prompts, max_new_tokens=max_tokens, temperature=self.temperature, bs=bs)
        if self.route_file:
            routes = self.S.route_log[n0:]
            with open(self.route_file, "a", encoding="utf-8") as f:
                for h, rr in zip(histories, routes):
                    f.write(json.dumps({"q": h[-1]["content"][-300:], "route": rr}, ensure_ascii=False) + "\n")
        return outs, [None] * len(outs), [False] * len(outs)


class APIResponder:
    def __init__(self, backend_name: str, model: str | None, temperature: float, concurrency: int):
        self.backend, self.label = generate.build_backend(backend_name, model, temperature=temperature)
        self.conc = concurrency
        self.name = backend_name

    def respond(self, system: str, histories: list[list[dict]], max_tokens: int):
        def one(h):
            return self.backend.complete(system, h, max_tokens=max_tokens)
        with ThreadPoolExecutor(max_workers=self.conc) as ex:
            outs = list(ex.map(one, histories))
        return outs, [None] * len(outs), [False] * len(outs)


class MockResponder:
    """Offline plumbing test: picks an option (correct with p=0.7), answers explanations with a
    belief-type sentence, and says nothing 5% of the time (to exercise the re-ask)."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.name = "mock"

    def respond(self, system: str, histories: list[list[dict]], max_tokens: int):
        outs = []
        for h in histories:
            q = h[-1]["content"]
            r = self.rng.random()
            if r < 0.05:
                outs.append("")
                continue
            m = re.search(r"([^?\n]+?)\s*(?:,\s*)?or\s+([^?\n]+?)\?", q.split("\n")[-1])
            if m:
                a, b = m.group(1).split()[-2:], m.group(2)
                outs.append(m.group(2).strip() if self.rng.random() < 0.5 else " ".join(a))
            elif re.search(r"\b(why|how do you know|how did you know)\b", q.lower()):
                outs.append(self.rng.choice(["Because she thinks it's there.", "Because he wants it.",
                                             "I don't know.", "Because that's where she put it."]))
            elif re.search(r"^\W*(is|are|was|were|should|did|does|do|will)\b", q.split("\n")[-1].strip().lower()):
                outs.append(self.rng.choice(["Yes.", "No.", "No, she didn't know."]))
            else:
                outs.append(self.rng.choice(["The desk.", "Um, the rug.", "Bicycles!", "The one on the shelf."]))
        return outs, [None] * len(outs), [False] * len(outs)


# --------------------------------------------------------------------------- #
def run(a) -> None:
    battery = json.loads(Path(a.battery).read_text(encoding="utf-8"))
    booklets = {b["id"]: b for b in battery["booklets"]}
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = a.model_label or (Path(a.model).parent.name if a.model else a.backend)
    frame = None if a.activity == "none" else a.activity

    if a.backend == "vllm":
        resp = VLLMResponder(a.model, a.thinking, a.think_budget, a.temperature, a.top_p, a.seed,
                             a.gpu_memory_utilization, a.max_model_len, a.enforce_eager, a.tensor_parallel_size)
    elif a.backend == "hf-steer":
        resp = HFSteerResponder(a.model or "Qwen/Qwen3.5-9B", a.steer_vectors, a.steer_layer, a.steer_alpha,
                                a.temperature, a.top_p, a.seed, a.thinking,
                                [(a.steer2_vectors, a.steer2_layer, a.steer2_alpha)] if a.steer2_vectors else None,
                                ({"vectors": a.cast_vectors, "layer": a.steer_layer, "tau": a.cast_tau} if a.cast_vectors else None),
                                a.age_axis, a.loreft, (a.bins[0] if a.multi else None),
                                (str(Path(a.out_dir) / "routes.jsonl") if a.multi else None), a.steer_gen_only, a.router,
                                a.steer_phase)
        if a.trace_prefix_json:            # (2026-11-11) text intervention on the trace; one bin per run so the text is per age
            assert len(a.bins) == 1 and a.thinking, "--trace-prefix-json needs exactly one --bins and --thinking"
            resp.trace_prefix = json.loads(Path(a.trace_prefix_json).read_text()).get(a.bins[0]) or None
    elif a.backend == "mock":
        resp = MockResponder(a.seed)
    else:
        resp = APIResponder(a.backend, a.model, a.temperature, a.concurrency)

    meta = {"steer": ({"vectors": a.steer_vectors, "layer": a.steer_layer, "alpha": a.steer_alpha, "phase": a.steer_phase,
                       "trace_prefix": getattr(resp, "trace_prefix", None),
                       "vectors2": a.steer2_vectors, "layer2": a.steer2_layer, "alpha2": a.steer2_alpha}
                      if a.backend == "hf-steer" else None),
            "prompt_strategy": a.strategy, "probe_frame": frame or "none", "thinking": a.thinking,
            "think_budget": a.think_budget, "seed": a.seed, "temperature": a.temperature,
            "backend": a.backend, "battery": a.battery}
    manifest = {"model": a.model, "label": label, **meta, "reps": a.reps, "booklets": a.booklets,
                "bins": a.bins, "option_order": a.option_order, "episodes": {}}

    # one system prompt per bin (the persona + the administration frame)
    systems = {b: generate.build_system_prompt(b, a.lang, a.strategy, frame) for b in BIN_ORDER}
    if a.system_file:  # a pre-built {bin: system prompt} file overrides the strategy (scripts/paper/saxe_prompt_variants.py)
        systems.update(json.loads(Path(a.system_file).read_text(encoding="utf-8"))["systems"])
        meta["system_file"] = manifest["system_file"] = a.system_file

    for bid in a.booklets:
        bk = booklets[bid]
        bins = [b for b in a.bins if b in bk["admin_bins"]]
        rng = random.Random(a.seed)
        episodes = [Episode(f"{bid}_{b}_r{r}", bk, b, r, a.option_order, random.Random(a.seed * 1000 + r))
                    for b in bins for r in range(a.reps)]
        print(f"[saxe] {bid}: {len(episodes)} episodes ({len(bins)} bins x {a.reps} reps), "
              f"{len(episodes[0].steps) if episodes else 0} steps in the {bins[0] if bins else '-'} version")
        t0 = time.time()
        rounds = 0
        while True:
            active = []
            for ep in episodes:
                if ep.done:
                    continue
                msg = ep.next_user_message()
                if msg is None:
                    continue
                ep.messages_last_user = msg
                active.append(ep)
            if not active:
                break
            rounds += 1
            # two token budgets: explanations get room, everything else is a phrase
            groups = {"long": [], "short": []}
            for ep in active:
                kind = ep.current["step"].get("qtype", "Preference")
                groups["long" if kind in ("Explanation", "Uncoded") else "short"].append(ep)
            for gname, eps in groups.items():
                if not eps:
                    continue
                mx = EXPLAIN_MAX_TOKENS if gname == "long" else ANSWER_MAX_TOKENS
                # histories are per-bin systems -> group by bin
                by_bin: dict[str, list[Episode]] = {}
                for ep in eps:
                    by_bin.setdefault(ep.bin, []).append(ep)
                for b, beps in by_bin.items():
                    hists = [ep.messages + [{"role": "user", "content": ep.messages_last_user}] for ep in beps]
                    outs, traces, trunc = resp.respond(systems[b], hists, mx)
                    # ONE re-ask on an EMPTY reply only (coder marks non-response NA; refusals score 0)
                    redo = [i for i, o in enumerate(outs) if is_empty_reply(o)]
                    firsts = {i: outs[i] for i in redo}
                    if redo:
                        hists2 = [hists[i] + [{"role": "assistant", "content": generate.strip_reasoning(outs[i]).strip()},
                                              {"role": "user", "content": generate.reask_prompt(beps[i].current["rendered"], a.lang)}]
                                  for i in redo]
                        outs2, traces2, trunc2 = resp.respond(systems[b], hists2, mx)
                        for j, i in enumerate(redo):
                            outs[i], traces[i], trunc[i] = outs2[j], traces2[j] or traces[i], trunc2[j] or trunc[i]
                    for i, ep in enumerate(beps):
                        ep.record(outs[i], traces[i], trunc[i], i in firsts,
                                  generate.strip_reasoning(firsts[i]).strip() if i in firsts else None, label, meta)
            if rounds % 10 == 0:
                print(f"  [{bid}] round {rounds}: {sum(1 for e in episodes if not e.done)} episodes active, "
                      f"{time.time() - t0:.0f}s")
        # write: one rows file per bin, one transcript file per booklet
        for b in bins:
            path = out_dir / f"booklet_{bid}_{b}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for ep in episodes:
                    if ep.bin != b:
                        continue
                    for r in ep.rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (out_dir / f"episodes_{bid}.jsonl").open("w", encoding="utf-8") as f:
            for ep in episodes:
                f.write(json.dumps({"episode": ep.id, "booklet": bid, "target_bin": ep.bin, "rep": ep.rep,
                                    "system": systems[ep.bin], "messages": ep.messages,
                                    "prefs": {k: v for k, v in ep.vars.items() if not k.startswith("_") and k != "grade"}},
                                   ensure_ascii=False) + "\n")
        n_rows = sum(len(e.rows) for e in episodes)
        manifest["episodes"][bid] = {"n": len(episodes), "rows": n_rows, "rounds": rounds,
                                     "seconds": round(time.time() - t0, 1)}
        print(f"[saxe] {bid}: {n_rows} answers in {rounds} rounds, {time.time() - t0:.0f}s -> {out_dir}")
    (out_dir / "saxe_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--battery", default="data/probes/saxe_booklet.json")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf-steer", "mock", "gemini", "gpt", "openai", "anthropic"])
    ap.add_argument("--steer-vectors", default="reality_vectors.pt", help="hf-steer: file under data/steer/")
    ap.add_argument("--steer-layer", type=int, default=12)
    ap.add_argument("--steer-alpha", type=float, default=0.0)
    ap.add_argument("--cast-vectors", default=None, help="hf-steer: condition vector file (e.g. fb_vectors.pt) -> CAST gating")
    ap.add_argument("--cast-tau", type=float, default=0.0)
    ap.add_argument("--steer-phase", default="both", choices=["both", "trace", "answer"],
                    help="hf-steer --thinking: steer the trace pass, the answer pass, or both")
    ap.add_argument("--steer-gen-only", action="store_true", help="hf-steer: add vectors only at the answer-start position and generated tokens")
    ap.add_argument("--router", default=None, help="hf-steer --multi: router file in data/steer/multi/ (default router.pt)")
    ap.add_argument("--multi", action="store_true", help="hf-steer: multi-axis routed steering (data/steer/multi/); run ONE bin per process")
    ap.add_argument("--loreft", default=None, help="hf-steer: path to a LoReFT intervention (register_steer.py)")
    ap.add_argument("--age-axis", action="store_true", help="hf-steer: alpha read off the model's own age axis (data/steer/age_axis.pt)")
    ap.add_argument("--steer2-vectors", default=None, help="hf-steer: a second vector file (e.g. form_vectors.pt)")
    ap.add_argument("--steer2-layer", type=int, default=12)
    ap.add_argument("--steer2-alpha", type=float, default=0.0)
    ap.add_argument("--model", default=None, help="vllm: merged local model path; API: provider model id")
    ap.add_argument("--model-label", default=None)
    ap.add_argument("--booklets", nargs="+", default=["B1", "B2"])
    ap.add_argument("--bins", nargs="+", default=BIN_ORDER)
    ap.add_argument("--trace-prefix-json", default=None, help="hf-steer --thinking: JSON {bin: text} written into the start of every trace")
    ap.add_argument("--reps", type=int, default=8, help="independent simulated children per (booklet, bin)")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--strategy", default="baseline",
                    choices=["none", "neutral", "baseline", "grounded", "grounded_full", "grounded_mechanism", "teacher", "teacher_turn"])
    ap.add_argument("--activity", default="language_test",
                    help="administration frame line (activity_tag); `none` = mid-conversation persona")
    ap.add_argument("--system-file", default=None, help="JSON with {'systems': {bin: prompt}}; overrides --strategy")
    ap.add_argument("--option-order", default="balanced", choices=["balanced", "script", "swap", "random"])
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--think-budget", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8, help="API backends: parallel episodes")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=16384,
                    help="a whole booklet with a talkative base model runs past 8k tokens")
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if a.backend == "vllm" and not a.model:
        sys.exit("--model is required for --backend vllm")
    run(a)


if __name__ == "__main__":
    main()
