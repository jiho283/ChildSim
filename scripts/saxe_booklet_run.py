#!/usr/bin/env python3
"""Administer the Saxe/Richardson ToM BOOKLET (data/probes/saxe_booklet.json) to a child-LLM.

The booklet is a STORY, not a list of independent items: every question is asked inside one
continuing session, the experimenter's next line depends on the child's last answer (the
script's "If right / If wrong" feedback), and the same/opposite desire items are relative to a
preference the child stated a moment earlier. So one (booklet x requested bin x rep) is ONE
multi-turn EPISODE, advanced turn by turn; episodes are independent of each other and are
batched round by round.

Protocol (recorded in every row):
  * system prompt = generate.build_system_prompt(bin, "eng", strategy, "language_test"): the persona plus the
    test-administration frame the children were in;
  * bin `4` gets Booklet 2's 3-4-year-old version (asterisked items skipped, 1.5 / 8.5 added),
    exactly as in the norming study;
  * an EMPTY reply is re-asked once (the coder marks a non-response NA); a refusal or
    "I don't know" is NOT re-asked -- the coder scores it 0;
  * with --thinking every turn runs in two passes (trace <= 768 tokens with a `</think>` stop, then the visible
    answer), so a long trace never eats the answer and the trace is kept;
  * forced-choice option order is BALANCED: every item is shown in script order in half the reps and reversed in
    the other half (--reps even); each row records the order it saw. Yes/no items (moral reasoning: false-belief
    'no' 9/9, true-belief 'yes' 3/3) cannot be reordered -- saxe_booklet_score.py reports the yes-rate on them.

Backends: hf-steer (a local model in transformers with a steering vector added at one layer; alpha 0 = unsteered) |
gemini | gpt | openai | anthropic (generate.py's API backends).

Usage
  python scripts/saxe_booklet_run.py --backend hf-steer --model <merged model> --model-label HF_27b_at4nokl_s0 \
      --thinking --bins 4 --reps 8 --seed 0 --steer-vectors <vectors.pt> --steer-layer 24 --steer-alpha 0 \
      --out-dir data/generated/eng/saxe/steer_parts/HF_27b_at4nokl_s0_4
  python scripts/saxe_booklet_run.py --backend gemini --model gemini-3.8-flash --model-label BAL_gemini_baseline \
      --bins 4 5-6 7-8 9-10 --reps 4 --seed 0 --out-dir data/generated/eng/saxe/BAL_gemini_baseline
Then: python scripts/saxe_booklet_score.py --arm LABEL=<out dir> --judge llm --judge-backend gemini --tier T0
"""
from __future__ import annotations

import argparse
import json
import os
import re
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE / "train"))
import generate  # noqa: E402

LANG = "eng"
FRAME = "language_test"         # the administration frame line (activity_tag): the setting the children were tested in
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
    def __init__(self, ep_id: str, booklet: dict, age_bin: str, rep: int):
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
        self.n_opt = 0                        # option-bearing steps rendered so far (balanced order)
        self.current: dict | None = None      # the ask/pref step awaiting an answer
        self.reasked = False
        self.done = False
        self.traces: list[str | None] = []

    # -- rendering -------------------------------------------------------------------------
    def _swap(self, step: dict) -> bool:
        """Balanced order: exactly half the reps of every item are swapped (even --reps)."""
        if not step.get("options") or "{optA}" not in step["text"]:
            return False
        self.n_opt += 1
        return (self.rep + self.n_opt) % 2 == 1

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
class HFSteerResponder:
    """Local model in transformers with a residual-stream steering vector added at one layer
    (scripts/steer/belief_steer.py). alpha = 0 is the un-steered control; run one requested bin per
    process so each bin gets its own alpha. With --thinking, `phase` says which pass is steered
    (the trace, the answer, or both) and `trace_prefix` is text written into the start of every trace."""
    def __init__(self, model: str, vectors: str, layer: int, alpha: float, temperature: float, seed: int,
                 thinking: bool = False, phase: str = "both", trace_prefix: str | None = None):
        import torch  # noqa: PLC0415
        sys.path.insert(0, str(Path(__file__).resolve().parent / "steer"))
        from belief_steer import Steered, OUT  # noqa: PLC0415
        from policy_hf import format_prompt  # noqa: PLC0415
        torch.manual_seed(seed)
        self.S = Steered(model)
        vp = Path(vectors) if Path(vectors).is_absolute() else OUT / vectors
        specs = [(layer, torch.load(vp)["v"][layer], alpha)]
        self.S.set_steers(specs)
        self.phase, self.specs, self.trace_prefix = phase, specs, trace_prefix
        self.fmt, self.temperature, self.thinking = format_prompt, temperature, thinking
        self.name = f"hf-steer L{layer} a={alpha}"
        print(f"[hf-steer] {model} layer {layer} alpha {alpha} ({vp.name})", flush=True)

    def respond(self, system: str, histories: list[list[dict]], max_tokens: int):
        prompts = [self.fmt(self.S.tok, system, h, self.thinking) for h in histories]
        if self.thinking:
            st = None if self.phase == "both" else (self.specs if self.phase == "trace" else [])
            sa = None if self.phase == "both" else (self.specs if self.phase == "answer" else [])
            outs, traces = self.S.generate_think(prompts, max_new_tokens=max_tokens, temperature=self.temperature, bs=8,
                                                 specs_trace=st, specs_answer=sa, trace_prefix=self.trace_prefix)
            return outs, traces, [False] * len(outs)
        outs = self.S.generate(prompts, max_new_tokens=max_tokens, temperature=self.temperature, bs=16)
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


# --------------------------------------------------------------------------- #
def run(a) -> None:
    battery = json.loads(Path(a.battery).read_text(encoding="utf-8"))
    booklets = {b["id"]: b for b in battery["booklets"]}
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = a.model_label or (Path(a.model).parent.name if a.model else a.backend)

    if a.backend == "hf-steer":
        if not a.model or not a.steer_vectors:
            sys.exit("--model and --steer-vectors are required for --backend hf-steer")
        trace_prefix = None
        if a.trace_prefix_json:            # text written into the trace; one bin per run so the text is per age
            assert len(a.bins) == 1 and a.thinking, "--trace-prefix-json needs exactly one --bins and --thinking"
            trace_prefix = json.loads(Path(a.trace_prefix_json).read_text()).get(a.bins[0]) or None
        resp = HFSteerResponder(a.model, a.steer_vectors, a.steer_layer, a.steer_alpha, a.temperature, a.seed,
                                a.thinking, a.steer_phase, trace_prefix)
    else:
        resp = APIResponder(a.backend, a.model, a.temperature, a.concurrency)

    meta = {"steer": ({"vectors": a.steer_vectors, "layer": a.steer_layer, "alpha": a.steer_alpha, "phase": a.steer_phase,
                       "trace_prefix": resp.trace_prefix}
                      if a.backend == "hf-steer" else None),
            "prompt_strategy": a.strategy, "probe_frame": FRAME, "thinking": a.thinking,
            "seed": a.seed, "temperature": a.temperature,
            "backend": a.backend, "battery": a.battery}
    manifest = {"model": a.model, "label": label, **meta, "reps": a.reps, "booklets": a.booklets,
                "bins": a.bins, "option_order": "balanced", "episodes": {}}

    # one system prompt per bin (the persona + the administration frame)
    systems = {b: generate.build_system_prompt(b, LANG, a.strategy, FRAME) for b in BIN_ORDER}

    for bid in a.booklets:
        bk = booklets[bid]
        bins = [b for b in a.bins if b in bk["admin_bins"]]
        episodes = [Episode(f"{bid}_{b}_r{r}", bk, b, r) for b in bins for r in range(a.reps)]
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
                                              {"role": "user", "content": generate.reask_prompt(beps[i].current["rendered"])}]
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
    ap.add_argument("--backend", default="hf-steer", choices=["hf-steer", "gemini", "gpt", "openai", "anthropic"])
    ap.add_argument("--steer-vectors", default=None, help="hf-steer (required): vector file (a name under data/steer/, or a path)")
    ap.add_argument("--steer-layer", type=int, default=24)
    ap.add_argument("--steer-alpha", type=float, default=0.0)
    ap.add_argument("--steer-phase", default="both", choices=["both", "trace", "answer"],
                    help="hf-steer --thinking: steer the trace pass, the answer pass, or both")
    ap.add_argument("--model", default=None, help="hf-steer: local model path or HF id; API: provider model id")
    ap.add_argument("--model-label", default=None)
    ap.add_argument("--booklets", nargs="+", default=["B1", "B2"])
    ap.add_argument("--bins", nargs="+", default=BIN_ORDER)
    ap.add_argument("--trace-prefix-json", default=None, help="hf-steer --thinking: JSON {bin: text} written into the start of every trace")
    ap.add_argument("--reps", type=int, default=8, help="independent simulated children per (booklet, bin); even, for the balanced order")
    ap.add_argument("--strategy", default="baseline", choices=["baseline", "teacher"],
                    help="baseline = the age prompt; teacher = the ability prompt")
    ap.add_argument("--thinking", action="store_true", help="hf-steer: two passes per turn (trace, then answer)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8, help="API backends: parallel episodes")
    ap.add_argument("--out-dir", required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
