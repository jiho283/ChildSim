#!/usr/bin/env python3
"""Child-LLM prompts, API backends and replay generation.

Replay: the model is dropped into a real CHILDES child slot (the opening of a test conversation, cut just before a
child turn) and writes only that turn; every output row carries the real child's turn from the same slot.

  python scripts/generate.py --task replay --backend gemini --model gemini-3.8-flash --strategy baseline --bin 4 \
      --replay-contexts data/seeds/replay_contexts_v2test.json --out data/generated/eng/exp7/gemini-3.8-flash/baseline_scene/replay_4.jsonl

Strategies (system prompt): `baseline` = the age prompt (age, a general instruction to talk like a child of that age, and
the slot's scene line); `teacher` = the ability prompt (baseline + measured per-age talk and ToM profile, label-free);
`teacher_turn` = teacher with the talk profile stated per turn; `teacher_vocab` = teacher_turn + one vocabulary line.

Backends: gemini (google-genai, GEMINI_API_KEY), openai / gpt (OPENAI_API_KEY), anthropic (ANTHROPIC_API_KEY), and
gateway (any OpenAI-compatible endpoint that serves the Gemini models: GATEWAY_BASE_URL, GATEWAY_API_KEY). With
GEMINI_ROUTE=gateway every `gemini` call goes through the gateway. Keys are read from the environment or from the
repo's .env. Every run writes `<out>.usage.json` (calls, input / output / reasoning tokens) next to its output.

The same module is imported by the training, steering, ToM-test and judge scripts (build_system_prompt,
build_replay_system_prompt, build_backend, strip_reasoning, ...).
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import activity_tag  # noqa: E402  (activity/register tags + the one prompt line each)

BIN_ORDER = ["2-3", "4", "5-6", "7-8", "9-10", "11-12"]
DEFAULT_MODEL = "claude-sonnet-5"

# Per-backend default model, used when --model / model= is not given.
DEFAULT_MODELS = {
    "anthropic": DEFAULT_MODEL,
    "openai": "gpt-5.6-luna",
    "gemini": "gemini-3.8-flash",
    "gateway": "gemini-3.8-flash",      # the same model through an OpenAI-compatible gateway; any catalog id via --model
}

# The age phrase of each bin (also read by the adult simulator of the free conversations).
BIN_PROFILES = {
    "2-3": {"age_label": "2 to 3 years old"},
    "4": {"age_label": "4 years old"},
    "5-6": {"age_label": "5 to 6 years old"},
    "7-8": {"age_label": "7 to 8 years old"},
    "9-10": {"age_label": "9 to 10 years old"},
    "11-12": {"age_label": "11 to 12 years old"},
}

STRATEGIES = ("baseline", "teacher", "teacher_turn", "teacher_vocab")

# --------------------------------------------------------------------------- #
# Ability prompt (`teacher` strategies)
# --------------------------------------------------------------------------- #
# The ability prompt states the measured developmental profile, verbalised label-free: abilities are described
# behaviourally, target pass rates become verbal frequencies, the mental-state talk and form measures become
# qualitative guidance. Columns of every table below follow BIN_ORDER.

# ToM abilities, ordered on the developmental ladder -- (behavioural description, how a
# child who lacks it gets it wrong). NO construct/test labels. failure phrasing is the
# developmentally-correct error type (reality-bias / egocentric / emotion-as-face / literal).
_ABILITIES = [
    ("telling that another person can want something different from what you want",
     "you pick what YOU would want, as if everyone wants the same thing you do"),
    ("telling that someone who did not look or see does not know",
     "you assume they know it too, because you know it"),
    ("understanding that a person can have a wrong idea about how things are and act on that wrong idea",
     "you go by what is really true now, instead of their wrong idea"),
    ("telling that a person can feel one thing inside but show a different feeling on their face",
     "you treat the face as the feeling -- felt and shown are the same to you"),
    ("keeping track of what one person thinks ANOTHER person is thinking",
     "you collapse it to one layer -- you answer from what is really true, not from the nested thought"),
    ("noticing when someone said something they should not have, that would hurt another person without meaning to",
     "you notice nothing wrong, or you only repeat the plain fact"),
    ("understanding that a person can mean the OPPOSITE of the words they say (joking, sarcasm)",
     "you take the words literally and miss that they meant the opposite"),
]
# expected pass rate per ability (rows aligned to _ABILITIES), columns = BIN_ORDER.
_ABILITY_RATES = [
    [0.70, 0.88, 0.95, 0.97, 0.98, 0.98],
    [0.35, 0.60, 0.82, 0.92, 0.95, 0.97],
    [0.15, 0.45, 0.80, 0.92, 0.95, 0.97],
    [0.05, 0.15, 0.45, 0.70, 0.85, 0.90],
    [0.02, 0.08, 0.35, 0.65, 0.85, 0.92],
    [0.02, 0.05, 0.20, 0.45, 0.70, 0.85],
    [0.03, 0.07, 0.25, 0.50, 0.72, 0.85],
]
# Mental-state talk per 100 utterances (desire / cognition / emotion terms, complement clauses) and talk form, from the
# children's conversations; 11-12 has no conversational data, so its column holds the all-register value.
_MODE_A = {
    "desire":    [3.92, 3.44, 2.50, 1.90, 2.21, 6.00],
    "cognition": [1.85, 3.62, 4.13, 4.15, 4.32, 9.19],
    "emotion":   [0.63, 0.55, 0.59, 1.04, 1.01, 4.24],
    "ccomp":     [1.06, 2.13, 2.27, 2.29, 2.81, 7.79],
}
_FORM = {
    "mlu":         [2.82, 3.04, 3.21, 3.74, 3.80, 8.49],   # words per utterance, per-child mean
    "med_len":     [2, 2, 2, 3, 3, 7],                      # utterance-length percentiles
    "p90_len":     [6, 6, 7, 8, 9, 16],
    "subord":      [0.021, 0.035, 0.045, 0.061, 0.064, 0.23],
}

# The cross-cutting rules that encode WHY the tested models failed (over-competence,
# bipolarisation, reasoning-leak). Prepended to every teacher prompt.
IRON_RULES = (
    "IRON RULES for generating realistic child speech (training data):\n"
    "1. Calibrated INCOMPETENCE: when something is beyond this child's level, get it "
    "WRONG the way a real child this age does -- not 0% and not 100%, but at the stated "
    "frequency. Be genuinely inconsistent where the frequency says 'about half' or 'sometimes'.\n"
    "2. No reasoning leak: your reasoning must be the SAME age as your speech. Do not talk "
    "in short childish words while secretly reasoning like an adult.\n"
    "3. Produce the middle: do not collapse to 'perfect toddler' or 'tiny adult'. A "
    "school-age child PARTLY understands hard things.\n"
    "4. Wrong in the RIGHT WAY: when you fail, fail with the child-typical error described, "
    "not a random wrong answer.\n"
    "5. Answer in character, not helpfully: if this child would not understand, do NOT "
    "quietly give the correct grown-up answer to be helpful.\n"
    "6. Never mention tests, questions-as-tasks, or ability labels -- these are real things "
    "this child can or cannot do."
)


def _freq_phrase(p: float) -> str:
    """Verbalise a target pass-rate as a child-speech frequency instruction (label-free)."""
    if p < 0.12:
        return "you essentially never manage this -- you get it wrong almost every time"
    if p < 0.35:
        return "you rarely manage this -- usually you get it wrong"
    if p < 0.60:
        return "you manage this only about half the time -- be genuinely inconsistent"
    if p < 0.85:
        return "you usually manage this, but you still slip sometimes"
    return "you almost always manage this"


# TURN-grain form targets for `teacher_turn` / `teacher_vocab`: _FORM is per utterance, but a replay reply is a whole
# child turn. Measured on the TRAIN SFT corpus gold turns, never on TEST.
_FORM_TURN = {  # bins 2-3 .. 9-10; no 11-12 (no TRAIN conversation there -> falls back to _FORM)
    "med_len":  [3, 3, 3, 3, 4],
    "p90_len":  [8, 11, 12, 13, 17],
    "mean_len": [3.7, 4.9, 5.1, 5.3, 7.0],
    "short":    [0.48, 0.39, 0.41, 0.42, 0.35],   # share of turns of 1-2 words
    "multi":    [0.22, 0.24, 0.25, 0.31, 0.27],   # share of turns with 2+ utterances
}


# Vocabulary targets for `teacher_vocab`: one line on the words children use. Measured on the TRAIN SFT corpus gold
# turns (first 6,000 turns per bin for the spaCy lemmas / AoA), never on TEST. Nouns are left out (they follow the topic).
_VOCAB = {  # bins 2-3 .. 9-10
    "aoa_p90": [6, 6, 7, 7, 7],             # 90th percentile Kuperman AoA of content tokens (rounded)
    "aoa_gt8": [1, 2, 2, 3, 5],             # content tokens with AoA > 8, per 100
    "verbs": ["go, get, know, see, want, put, look, play, come, make",
              "go, get, know, see, look, make, put, want, wanna, play",
              "go, get, know, see, make, say, put, want, mean, come",
              "know, go, get, think, put, make, see, like, say, want",
              "get, think, go, make, know, say, put, need, take, see"],
    "small": ["there, here, big, now, too, more, up, right",
              "here, now, there, big, then, just, so, too, little",
              "then, here, now, so, just, there, too, big, little, good",
              "so, then, just, really, maybe, here, there, too, little, big",
              "then, so, just, big, here, many, now, same, right"],
    "stock": ['"yeah", "no", "yes", "huh", "okay", "oh", "what", "I don\'t know"',
              '"yeah", "no", "I don\'t know", "yes", "mhm", "what", "uh-huh", "okay"',
              '"yeah", "no", "mhm", "I don\'t know", "yes", "okay", "what", "mm"',
              '"yeah", "no", "mhm", "yes", "okay", "mm", "I don\'t know", "oh"',
              '"yeah", "no", "yes", "mhm", "okay", "thank you", "I don\'t know", "oh"'],
    "stock_in": [6, 8, 8, 8, 9],            # one reply in N is exactly one of those stock answers
}


def build_vocab_line(age_bin: str) -> str:
    i = BIN_ORDER.index(age_bin)
    if i >= len(_VOCAB["verbs"]):
        return ""
    v = {k: x[i] for k, x in _VOCAB.items()}
    return (f"- Words you use: plain, everyday words. About 9 in 10 of your content words are words children learn "
            f"by age {v['aoa_p90']}, and only about {v['aoa_gt8']} in 100 are words learned after age 8 -- no grown-up "
            f"vocabulary. Your most common verbs are {v['verbs']}; common little words are {v['small']}. "
            f"About one reply in {v['stock_in']} is just a stock answer such as {v['stock']}, and many replies start "
            "with \"yeah\", \"no\", \"and\" or \"I\".")


def _in10(p: float) -> str:
    return f"about {max(1, min(9, round(p * 10)))} in 10"


def build_teacher_block(age_bin: str, turn: bool = False) -> str:
    """Assemble the label-free, measured-value calibration block for one bin. turn=True states the FORM
    targets at turn grain (what replay scores) instead of per utterance."""
    i = BIN_ORDER.index(age_bin)
    lines = ["", "THIS CHILD'S DEVELOPMENTAL PROFILE (follow it closely):"]
    # FORM
    if turn and i < len(_FORM_TURN["med_len"]):
        t = {k: v[i] for k, v in _FORM_TURN.items()}
        lines.append(
            f"- How you talk (one reply = everything you say in your turn): a typical reply is about {t['med_len']} words, "
            f"average around {t['mean_len']:.1f}, but replies vary a lot -- {_in10(t['short'])} of your replies are just one or "
            f"two words, and some run to {t['p90_len']} or more. In {_in10(t['multi'])} replies you say two or more short "
            "sentences one after another. "
            + ("Almost no subordinate clauses." if _FORM['subord'][i] < 0.06
               else "Some subordinate clauses, but do not over-build sentences."))
    else:
        lines.append(
            f"- How you talk: keep replies short (typical reply about {_FORM['med_len'][i]} words, "
            f"rarely past {_FORM['p90_len'][i]}; average around {_FORM['mlu'][i]:.1f} words). "
            + ("Almost no subordinate clauses." if _FORM['subord'][i] < 0.06
               else "Some subordinate clauses, but do not over-build sentences."
               if _FORM['subord'][i] < 0.15 else "You can use complex, connected sentences."))
    # mental-state talk (relative emphasis, not raw numbers in the text)
    a = _MODE_A
    desire_dom = a["desire"][i] > a["cognition"][i]
    lines.append(
        "- In free talk: "
        + ("you talk about WANTING and LIKING more than about thinking/knowing"
           if desire_dom
           else "you talk about thinking and knowing at least as much as wanting")
        + ". You say 'I think that...' / 'she knows that...' "
        + ("almost never" if a["ccomp"][i] < 1.5
           else "only now and then" if a["ccomp"][i] < 4.0 else "fairly freely")
        + " -- do not overuse it.")
    # Abilities with verbal frequency + failure mode
    lines.append("- What you can and cannot do with other people's minds:")
    for (desc, fail), rates in zip(_ABILITIES, _ABILITY_RATES):
        p = rates[i]
        line = f"    * {desc}: {_freq_phrase(p)}."
        if p < 0.85:
            line += f" When you get it wrong, {fail}."
        lines.append(line)
    return "\n".join(lines)


def build_system_prompt(age_bin: str, lang: str, strategy: str,
                        activity: str | None = None) -> str:
    """The child persona -- one per (bin, strategy, activity).

    `activity` (scripts/activity_tag.py) names the SITUATION the child is in -- mealtime / play / language_test / ...
    -- and adds one scene-setting line. The line describes only the scene, never how to talk, how long to answer or
    how well to do. `None` / `unknown` adds nothing. `lang` is kept for the callers' signature; the prompts are English."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r} (choose from {', '.join(STRATEGIES)})")
    p = BIN_PROFILES[age_bin]
    scene = activity_tag.activity_instruction(activity, lang)
    lines = [
        f"You are role-playing a real child who is {p['age_label']}."
        + (" " + scene if scene else ""),
        "Speak only in English, the way a real child of that age actually talks "
        "in casual conversation -- not a grown-up imitating a child, and not a cartoon. "
        "Use age-appropriate vocabulary, sentence length, and grammar. It is GOOD to be "
        "imperfect in the ways a real child of this age is imperfect.",
        "Reply with only what the child would say out loud -- no narration, no stage "
        "directions, no quotation marks. Keep each reply to what this child would "
        "naturally say (often short).",
    ]
    if strategy in ("teacher", "teacher_turn", "teacher_vocab"):
        lines = [IRON_RULES, ""] + lines + [build_teacher_block(age_bin, turn=strategy in ("teacher_turn", "teacher_vocab"))]
        if strategy == "teacher_vocab":
            lines.append(build_vocab_line(age_bin))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
import threading  # noqa: E402  (stdlib; thread-safe backend stats + concurrent generation)
import time  # noqa: E402  (stdlib; used by the rate-limit retry helper below)
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

# Generation is API-bound: wall-time is dominated by waiting on independent round-trips,
# not compute. The real backends are network-concurrency-safe, so we overlap calls with a
# thread pool. The token cap is deliberately small -- a child turn is short, and an uncapped
# generation lets a model ramble (slow + unchildlike).
DEFAULT_CONCURRENCY = 8
DIALOGUE_MAX_TOKENS = 256


def _map_concurrent(items, worker, concurrency: int):
    """Run worker(item) over items, returning results IN ORDER (like map). concurrency<=1
    or a single item runs sequentially. Exceptions propagate (a failed trial aborts the
    batch -- we want a hard stop on e.g. a bad key, not silent holes in the data)."""
    items = list(items)
    if concurrency <= 1 or len(items) <= 1:
        return [worker(it) for it in items]
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(worker, items))

_RATE_LIMIT_HINTS = ("rate limit", "rate_limit", "ratelimit", "429",
                     "resource_exhausted", "too many requests", "overloaded", "529",
                     # transient server-side outages (esp. Gemini 503) -- retryable, not fatal
                     "503", "unavailable", "service is currently unavailable", "500",
                     "internal error", "deadline",
                     # gateway timeouts on long multi-turn contexts
                     "502", "504", "bad gateway", "gateway timeout")


def _retry_call(fn, *, max_attempts: int = 20, base_delay: float = 4.0, cap: float = 60.0,
                label: str = ""):
    """Call fn(); on a *transient* rate-limit / overload error, sleep with exponential
    backoff and retry (up to max_attempts; a sustained per-minute cap with several concurrent
    workers can throttle the same call many times in a row). Non-rate-limit errors (bad key,
    insufficient_quota, 400s) are NOT retried -- they re-raise immediately so you see the real
    problem fast. Honors a server-provided 'retry in Ns' / retryDelay hint when present."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            # per-DAY quota exhaustion (e.g. Gemini free tier = 20 req/day) and
            # insufficient_quota are NOT transient within a run -- waiting won't recover
            # them, so fail fast instead of burning the backoff budget on doomed retries.
            non_recoverable = ("insufficient_quota" in msg or "perday" in msg
                               or "per day" in msg or "requestsperday" in msg or "daily" in msg)
            transient = any(h in msg for h in _RATE_LIMIT_HINTS) and not non_recoverable
            if not transient or attempt == max_attempts - 1:
                raise
            # prefer the server's own hint, else exponential backoff
            # server hints: Gemini "retryDelay: 12s" / "retry in 12.6s"; OpenAI "try again in 6s" or "in 320ms"
            hint = re.search(r"(?:retry|try again)(?:delay)?[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", msg)
            if hint:
                secs = float(hint.group(1)) / (1000.0 if hint.group(2) == "ms" else 1.0)
                delay = min(secs + 1.0 + random.random(), cap)  # +jitter so 8 workers do not re-collide
            else:
                delay = min(base_delay * (2 ** attempt), cap) * (0.5 + random.random())
            print(f"  [{label or 'api'}] rate-limited (attempt {attempt+1}/{max_attempts}); "
                  f"retrying in {delay:.0f}s")
            time.sleep(delay)


class LLMBackend:
    name = "base"

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> str:
        raise NotImplementedError

    def stats(self) -> dict:
        return {}


class AnthropicBackend(LLMBackend):
    """Anthropic Messages API + prompt caching.

    `anthropic` is imported here (lazily) so the module loads offline. The system
    prompt is sent as a cached block. NOTE: the minimum cacheable prefix is 1,024 tokens on
    recent Claude models, so short prompts silently do not cache (cache_read stays 0); cache
    usage is reported so you can see whether it took. A model that rejects `temperature` is
    called once more without it (recorded in stats()).
    """

    name = "anthropic"

    def __init__(self, model: str = DEFAULT_MODEL, temperature: float | None = 1.0):
        import anthropic  # lazy: only required for the real backend

        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        self.model = model
        self.temperature = temperature  # None = do not send (provider rejected it)
        self._temp_dropped = False
        self._cache_read = 0
        self._cache_write = 0
        self._in = 0
        self._out = 0
        self._calls = 0
        self._lock = threading.Lock()  # guards stat counters under concurrent generation

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> str:
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
        )
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        try:
            resp = _retry_call(lambda: self._client.messages.create(**kwargs), label="anthropic")
        except Exception as e:  # noqa: BLE001 -- some Claude models reject sampling params
            if "temperature" in str(e).lower() and "temperature" in kwargs:
                kwargs.pop("temperature")
                self.temperature, self._temp_dropped = None, True
                resp = _retry_call(lambda: self._client.messages.create(**kwargs), label="anthropic")
            else:
                raise
        u = resp.usage
        with self._lock:
            self._calls += 1
            self._cache_read += getattr(u, "cache_read_input_tokens", 0) or 0
            self._cache_write += getattr(u, "cache_creation_input_tokens", 0) or 0
            self._in += getattr(u, "input_tokens", 0) or 0
            self._out += getattr(u, "output_tokens", 0) or 0
        return "".join(b.text for b in resp.content if b.type == "text").strip()

    def stats(self) -> dict:
        return {
            "calls": self._calls, "model": self.model,
            "input_tokens": self._in, "output_tokens": self._out,
            "cache_read_input_tokens": self._cache_read,
            "cache_creation_input_tokens": self._cache_write,
            "temperature": self.temperature, "temperature_dropped": self._temp_dropped,
        }


def _is_openai_reasoning_model(model: str) -> bool:
    """GPT-5 family + o-series are reasoning models: in Chat Completions they take
    `max_completion_tokens` (not `max_tokens`), fix temperature at 1, and accept
    `reasoning_effort`. gpt-4o / gpt-4.1 and earlier take the classic params."""
    m = model.lower()
    return m.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))   # gpt-6.x listed explicitly (parallel calls raced the fallback)


class OpenAIBackend(LLMBackend):
    """The GPT family via the OpenAI Chat Completions API.

    `openai` is imported LAZILY so the module loads offline. The persona becomes a leading
    system message and `messages` is already in OpenAI's {role, content} shape. GPT-5 / GPT-6
    are REASONING models -- Chat Completions wants `max_completion_tokens`, rejects a custom
    `temperature`, and exposes `reasoning_effort`, which is set to low here. We detect the
    family from the model id; a param-error fallback still flips to the reasoning params at
    runtime, so an unrecognized new id keeps working.
    """

    name = "openai"

    def __init__(self, model: str = "gpt-5.6-luna", temperature: float | None = 1.0):
        import openai  # lazy: only required for the real backend

        self._client = openai.OpenAI()  # reads OPENAI_API_KEY from env
        self.model = model
        self._in = 0
        self._out = 0
        self._reasoning_in = 0
        self._calls = 0
        self._reasoning = _is_openai_reasoning_model(model)
        # reasoning models (GPT-5 family) fix temperature at 1.0 and reject the parameter;
        # non-reasoning models get it explicitly
        self.temperature = temperature
        self._lock = threading.Lock()  # guards stat counters under concurrent generation

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> str:
        msgs = [{"role": "system", "content": system}, *messages]

        def _call(reasoning: bool, budget_mult: int = 4):
            kwargs = dict(model=self.model, messages=msgs)
            if reasoning:
                # max_completion_tokens counts the HIDDEN reasoning tokens too: with short visible-token
                # caps a reasoning model can spend the whole budget thinking and the API then returns 400
                # "max_tokens or model output limit was reached". Give reasoning room; the visible reply
                # stays short because the prompt asks for it, and unused budget costs nothing.
                kwargs["max_completion_tokens"] = max(max_tokens * budget_mult, 1024)
                kwargs["reasoning_effort"] = "low"
            else:
                kwargs["max_tokens"] = max_tokens
                if self.temperature is not None:
                    kwargs["temperature"] = self.temperature  # variation across replicate children
            return self._client.chat.completions.create(**kwargs)

        try:
            resp = _retry_call(lambda: _call(self._reasoning), label="openai")
        except Exception as e:  # noqa: BLE001 -- learn the reasoning-model param swap once
            msg = str(e).lower()
            if "output limit was reached" in msg or "could not finish the message" in msg:
                # reasoning ate the budget even at 4x: one more try with a 16x budget
                resp = _retry_call(lambda: _call(True, budget_mult=16), label="openai")
            elif not self._reasoning and ("max_completion_tokens" in msg
                                          or "max_tokens" in msg or "temperature" in msg
                                          or "reasoning_effort" in msg):
                self._reasoning = True
                resp = _retry_call(lambda: _call(True), label="openai")
            else:
                raise
        u = getattr(resp, "usage", None)
        with self._lock:
            self._calls += 1
            if u is not None:
                self._in += getattr(u, "prompt_tokens", 0) or 0
                self._out += getattr(u, "completion_tokens", 0) or 0
                details = getattr(u, "completion_tokens_details", None)
                if details is not None:
                    self._reasoning_in += getattr(details, "reasoning_tokens", 0) or 0
        return (resp.choices[0].message.content or "").strip()

    def stats(self) -> dict:
        s = {"calls": self._calls, "model": self.model,
             "input_tokens": self._in, "output_tokens": self._out,
             # reasoning models: the API fixes temperature at 1.0 (parameter not accepted)
             "temperature": (1.0 if self._reasoning else self.temperature),
             "reasoning_model": self._reasoning}
        if self._reasoning_in:
            s["reasoning_tokens"] = self._reasoning_in
        return s


GEMINI_THINKING_RESERVE = 512  # output-cap headroom for Gemini's hidden thinking tokens


class GeminiBackend(LLMBackend):
    """The Gemini family via Google's `google-genai` SDK.

    `google.genai` is imported LAZILY so the module loads offline. The persona goes in
    `system_instruction`, assistant turns take the role `model`, and content is a list of
    `parts`, so the shared (system, messages) interface is translated here. Thinking is turned
    off with thinking_budget=0; a model that cannot disable it rejects budget 0, and the call is
    retried once without the thinking_config.
    """

    name = "gemini"

    def __init__(self, model: str = "gemini-3.8-flash", temperature: float | None = 1.0):
        from google import genai  # lazy: only required for the real backend

        self._client = genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY) from env
        self.model = model
        self.temperature = temperature
        self._in = 0
        self._out = 0
        self._cache_read = 0
        self._thoughts = 0
        self._calls = 0
        self._no_think_budget = False  # flips True if a model rejects thinking_budget=0
        self._lock = threading.Lock()  # guards stat counters under concurrent generation

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> str:
        from google.genai import types
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user",
             "parts": [{"text": m["content"]}]}
            for m in messages
        ]

        def _call(with_budget: bool):
            # Gemini counts THINKING tokens against max_output_tokens, and 3.8 Flash still thinks
            # ~40-60 tokens per call even with thinking_budget=0. An 8-token judge cap therefore
            # returned EMPTY verdicts. Reserve room for the thoughts; the visible reply is bounded by
            # the prompt ("exactly one word"), not by this cap.
            cfg = dict(system_instruction=system, max_output_tokens=max_tokens + GEMINI_THINKING_RESERVE)
            if self.temperature is not None:
                cfg["temperature"] = self.temperature
            if with_budget:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            return self._client.models.generate_content(
                model=self.model, contents=contents,
                config=types.GenerateContentConfig(**cfg))

        try:
            resp = _retry_call(lambda: _call(with_budget=not self._no_think_budget), label="gemini")
        except Exception as e:  # noqa: BLE001 -- some models cannot disable thinking
            if not self._no_think_budget and "thinking" in str(e).lower():
                self._no_think_budget = True
                resp = _retry_call(lambda: _call(with_budget=False), label="gemini")
            else:
                raise
        u = getattr(resp, "usage_metadata", None)
        with self._lock:
            self._calls += 1
            if u is not None:
                self._in += getattr(u, "prompt_token_count", 0) or 0
                self._out += getattr(u, "candidates_token_count", 0) or 0
                self._cache_read += getattr(u, "cached_content_token_count", 0) or 0
                self._thoughts += getattr(u, "thoughts_token_count", 0) or 0
        return (resp.text or "").strip()

    def stats(self) -> dict:
        s = {"calls": self._calls, "model": self.model,
             "input_tokens": self._in, "output_tokens": self._out,
             "cache_read_input_tokens": self._cache_read,
             "temperature": self.temperature, "thinking_budget_zero_rejected": self._no_think_budget}
        if self._thoughts:
            s["reasoning_tokens"] = self._thoughts
        return s


GATEWAY_BASE_URL = ""  # set GATEWAY_BASE_URL (.env or environment): any OpenAI-compatible endpoint that serves the Gemini models
GATEWAY_THINKING_RESERVE = 1024  # output-cap headroom: reasoning tokens count against max_tokens


class GatewayBackend(LLMBackend):
    """Gemini (or any catalog model) through an OpenAI-compatible gateway -- Chat Completions at
    GATEWAY_BASE_URL, key GATEWAY_API_KEY. There is no native generateContent path, so the Google
    thinking_budget=0 that GeminiBackend sends does not exist here, and every way of turning thinking off was
    measured to be ignored (reasoning_effort none/minimal, thinking/reasoning extra_body): gemini-3.8-flash spends
    ~90-230 reasoning tokens per short call, and those tokens count against max_tokens -- an 8-token judge cap came
    back EMPTY with finish_reason=length. So: reasoning_effort=low (about half the default), the cap raised by
    GATEWAY_THINKING_RESERVE, and an empty+length reply retried once with 4x the room.

    Checked against the Google-direct judge on 230 ToM-test judge calls: model answers 96.5% agree,
    kappa .93, identical pass rate; children's answers 60/60 identical. The few disagreements are borderline
    explanations, some of which flip between runs on either route."""

    name = "gateway"

    def __init__(self, model: str = "gemini-3.8-flash", temperature: float | None = 1.0):
        import os
        import openai  # lazy
        key = os.environ.get("GATEWAY_API_KEY")
        if not key:
            sys.exit("[gateway] GATEWAY_API_KEY is not set (.env)")
        self._client = openai.OpenAI(api_key=key, base_url=os.environ.get("GATEWAY_BASE_URL", GATEWAY_BASE_URL) or None)
        self.model = model
        self.temperature = temperature
        self._in = self._out = self._reasoning = self._calls = self._empty_retries = self._empty = 0
        self._cost = 0.0
        self._lock = threading.Lock()

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> str:
        msgs = [{"role": "system", "content": system}, *messages]

        def _call(cap):
            kw = dict(model=self.model, messages=msgs, max_tokens=cap)
            if self.temperature is not None:
                kw["temperature"] = self.temperature
            kw["reasoning_effort"] = "low"   # 'none' / 'minimal' are accepted but ignored
            try:
                return self._client.chat.completions.create(**kw)
            except Exception as e:  # noqa: BLE001 -- some catalog models reject temperature
                if "temperature" in str(e).lower() and "temperature" in kw:
                    kw.pop("temperature")
                    return self._client.chat.completions.create(**kw)
                raise

        cap = max_tokens + GATEWAY_THINKING_RESERVE
        resp = _retry_call(lambda: _call(cap), label="gateway")
        text = (resp.choices[0].message.content or "").strip()
        retried = False
        if not text and resp.choices[0].finish_reason == "length":
            retried = True
            resp2 = _retry_call(lambda: _call(cap * 4), label="gateway")
            self._account(resp)
            resp, text = resp2, (resp2.choices[0].message.content or "").strip()
        self._account(resp, retried=retried, empty=not text)
        return text

    def _account(self, resp, retried=False, empty=False):
        u = getattr(resp, "usage", None)
        with self._lock:
            self._calls += 1
            self._empty_retries += int(retried)
            self._empty += int(empty)
            if u is not None:
                self._in += getattr(u, "prompt_tokens", 0) or 0
                self._out += getattr(u, "completion_tokens", 0) or 0
                d = getattr(u, "completion_tokens_details", None)
                self._reasoning += (getattr(d, "reasoning_tokens", 0) or 0) if d is not None else 0
                c = getattr(u, "cost", None)   # gateway field, present on some responses only
                self._cost += c if isinstance(c, (int, float)) else 0.0

    def stats(self) -> dict:
        return {"calls": self._calls, "model": self.model, "route": "gateway", "input_tokens": self._in,
                "output_tokens": self._out, "reasoning_tokens": self._reasoning, "temperature": self.temperature,
                "reasoning_effort": "low",
                "empty_length_retries": self._empty_retries, "empty_replies": self._empty,
                "gateway_cost_reported_usd": round(self._cost, 4)}


REAL_BACKENDS = ("anthropic", "openai", "gemini", "gateway")
BACKEND_CHOICES = ("gemini", "gpt", "openai", "anthropic", "gateway")


_ENV_FILES = (Path(__file__).resolve().parent.parent / ".env",
              Path(__file__).resolve().parent.parent / ".env.keys")


def load_api_keys_from_env_files(paths=_ENV_FILES) -> list[str]:
    """Put `*_API_KEY=...` lines from the repo's gitignored .env / .env.keys into os.environ
    (never overriding a variable that is already set). Returns the names loaded. The SDKs
    read the standard names: ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY (or
    GOOGLE_API_KEY). Values are never printed anywhere in this codebase."""
    import os
    loaded = []
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if (k.endswith("_API_KEY") or k == "GATEWAY_BASE_URL") and v and not os.environ.get(k):
                os.environ[k] = v
                loaded.append(k)
    return loaded


def build_backend(name: str, model: str | None = None,
                  temperature: float | None = 1.0) -> tuple[LLMBackend, str]:
    """Single factory for every backend (the child under test, the LLM judges and the data builders). Resolves the
    per-backend default model when `model` is None. 'gpt' is an alias for 'openai'. `temperature` is sent where the
    provider accepts it (the child at 1.0; judges pass 0.0); a provider that rejects the parameter (reasoning models,
    some Claude models) is called without it and the fact is recorded in stats(). Returns (backend, model)."""
    if name == "gpt":
        name = "openai"
    if name not in REAL_BACKENDS:
        raise ValueError(f"unknown backend {name!r} (choose from {', '.join(BACKEND_CHOICES)})")
    model = model or DEFAULT_MODELS[name]
    load_api_keys_from_env_files()
    if name == "anthropic":
        return AnthropicBackend(model=model, temperature=temperature), model
    if name == "openai":
        return OpenAIBackend(model=model, temperature=temperature), model
    if name == "gemini":
        # GEMINI_ROUTE=gateway sends every Gemini call (judges AND the data builders that hard-code "gemini") through the
        # OpenAI-compatible gateway. Opt-in, so a run never changes route silently; the backend's stats() record route=gateway.
        import os  # noqa: PLC0415
        if os.environ.get("GEMINI_ROUTE", "").lower() == "gateway":
            return GatewayBackend(model=model, temperature=temperature), model
        return GeminiBackend(model=model, temperature=temperature), model
    return GatewayBackend(model=model, temperature=temperature), model


# --------------------------------------------------------------------------- #
# Utterance segmentation + row building
# --------------------------------------------------------------------------- #
_SENT_SPLIT = re.compile(r"[.!?]+|\n+|·|\s\.\s")


def to_utterances(reply: str) -> list[str]:
    parts = [s.strip(" .!?\n\"'") for s in _SENT_SPLIT.split(reply)]
    return [p for p in parts if p]


_REASONING_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_reasoning(text: str) -> str:
    """Drop a model's reasoning block so only the VISIBLE child turn is measured.

    Needed for every LOCAL model; provider-side reasoning never reaches the API response text.
    Qwen3.5's chat template pre-closes the block when thinking is off (the prompt ends
    `<think>\n\n</think>`), but a small model can still re-open one mid-answer, and a bare
    `<think>` / `</think>` line would otherwise be counted as a 1-token child utterance.

    RULE: the child turn is whatever follows the LAST `</think>`; anything before it counts as
    reasoning and is dropped. A block that opens and never closes returns "" -- no visible turn
    was produced, which is also the verdict when a think budget overruns."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif text.lstrip().startswith("<think>"):
        return ""
    return _REASONING_RE.sub("", text).replace("<think>", "").replace("</think>", "").strip()


# The ONE neutral re-ask of the ToM test (saxe_booklet_run.py): the question again, verbatim, behind a fixed neutral
# frame -- no rephrasing (a scaffold), no "are you sure" (negative feedback), no repetition of the story.
NEUTRAL_REASK = "Hmm? Let me ask again. {q}"


def reask_prompt(question: str, lang: str = "eng") -> str:
    """The question again, verbatim, behind a fixed neutral frame. Never rephrase."""
    return NEUTRAL_REASK.format(q=question)


def make_row(utt: str, age_bin: str, lang: str, child_id: str, turn: int,
             model: str, strategy: str) -> dict:
    toks = utt.split()
    return {
        "utterance": utt,
        "tokens": toks,
        "n_tokens": len(toks),
        "speaker": "CHI",
        "age_bin": age_bin,
        "language": lang,
        "source": "generated",
        "model": model,
        "prompt_strategy": strategy,
        "child_id": child_id,
        "turn": turn,
    }


# --------------------------------------------------------------------------- #
# Replay  (CHILDES gold-history next-turn generation)
# --------------------------------------------------------------------------- #
def load_replay_slots(path: str, lang: str, age_bin: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    slots = data.get(lang, {}).get(age_bin, [])
    if not slots:
        sys.exit(f"[replay] no slots for {lang}/{age_bin} in {path} -- rebuild them with run/01_data.sh (step 5)")
    return slots


# Peer turns must be distinguishable from adult turns inside a flat user/assistant
# message list. Only PEER turns are tagged; adult turns are passed as they are.
# The tag is information the real child had (they could see who spoke).
PEER_TAG = "[another kid]"
PEER_NOTE = ("Some turns are marked [another kid]. Those are said by another child about "
             "your own age who is playing with you -- not by a grown-up.")


def _replay_messages(context: list[dict], lang: str) -> list[dict]:
    """Flatten a 3-role context into the API's user/assistant shape.

    Adult and peer turns are both `user`, and they do not merge in the harvester, so
    consecutive `user` entries are possible; they are joined with a newline here because
    some backends reject non-alternating roles. (`lang` is kept for the callers' signature.)"""
    msgs: list[dict] = []
    for t in context:
        if t["role"] == "child":
            role, content = "assistant", t["text"]
        else:
            role = "user"
            content = t["text"] if t["role"] == "adult" else f"{PEER_TAG} {t['text']}"
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n" + content
        else:
            msgs.append({"role": role, "content": content})
    return msgs


def build_replay_system_prompt(age_bin: str, lang: str, strategy: str,
                               context: list[dict], activity: str | None = None) -> str:
    """The COMPLETE system prompt a replay slot gets: persona + activity scene + the peer
    note when the context contains another child.

    One implementation on purpose: scripts/train/sft.py builds its training examples with this
    same function, so what the model is trained on is byte-identical to what it is asked at
    evaluation."""
    system = build_system_prompt(age_bin, lang, strategy, activity)
    if any(t.get("role") == "peer" for t in context):
        system += "\n" + PEER_NOTE
    return system


def generate_replay(backend: LLMBackend, slots: list[dict], age_bin: str, lang: str,
                    strategy: str, model_label: str, max_slots: int | None = None,
                    concurrency: int = 1) -> list[dict]:
    """Drop the child-LLM into REAL CHILDES child slots: the message history is the gold
    transcript (adult AND peer turns = user, the target child's earlier turns = assistant)
    and the model generates only the next child turn. Slots are independent -> parallel, and the
    model's own outputs never enter a history. Each row carries the real child's `gold` turn
    from the same slot, and each slot is prompted with its OWN activity (the scene the real
    child was in)."""
    use = slots[:max_slots] if max_slots else slots

    def run_slot(slot: dict) -> list[dict]:
        ctx = slot["context"]
        messages = _replay_messages(ctx, lang)
        act = slot.get("activity")
        sys_prompt = build_replay_system_prompt(age_bin, lang, strategy, ctx, act)
        reply = backend.complete(sys_prompt, messages, max_tokens=DIALOGUE_MAX_TOKENS)
        rows = []
        for utt in to_utterances(reply):
            row = make_row(utt, age_bin, lang, slot["child_uid"], 0, model_label, strategy)
            row.update({"task": "replay", "slot_id": slot["slot_id"],
                        "gold": slot["gold"], "gold_n_tokens": slot["gold_n_tokens"],
                        "source_file": slot["file"],
                        # who prompted the turn, so the scorer can split peer from adult
                        "prompt_role": slot.get("prompt_role", "adult"),
                        "activity": act,
                        "peer_turns": slot.get("peer_turns", 0),
                        "target_speaker": slot.get("target_speaker", "CHI")})
            rows.append(row)
        return rows

    results = _map_concurrent(use, run_slot, concurrency)
    rows = [r for rs in results for r in rs]
    print(f"  {len(use)} slots -> {len(rows)} generated utts (paired with gold)"
          + (f"  [concurrency={concurrency}]" if concurrency > 1 else ""))
    return rows


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def write_usage_sidecar(out: Path, backend: LLMBackend, stats: dict, args) -> Path:
    """Persist the token usage of one generation run next to its output as `<out>.usage.json`.
    `reasoning_tokens` is present when the backend saw any (hidden reasoning is billed as output)."""
    import datetime as _dt
    rec = {
        "written_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "backend": backend.name, "task": "replay", "bin": args.age_bin, "lang": "eng",
        "strategy": args.strategy, "output": str(out),
        **stats,
    }
    if stats.get("calls"):
        rec["input_tokens_per_call"] = round(stats.get("input_tokens", 0) / stats["calls"], 1)
        rec["output_tokens_per_call"] = round(stats.get("output_tokens", 0) / stats["calls"], 1)
        if stats.get("reasoning_tokens"):
            rec["reasoning_tokens_per_call"] = round(stats["reasoning_tokens"] / stats["calls"], 1)
    path = out.with_name(out.name + ".usage.json")
    path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"usage -> {path}")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="replay", choices=["replay"], help="the one task: replay")
    ap.add_argument("--backend", required=True, choices=list(BACKEND_CHOICES),
                    help="gemini | openai (alias gpt) | anthropic | gateway")
    ap.add_argument("--model", default=None,
                    help="model id (default: " + ", ".join(f"{k}={v}" for k, v in DEFAULT_MODELS.items()) + ")")
    ap.add_argument("--bin", dest="age_bin", default="5-6", choices=BIN_ORDER,
                    help="developmental age the LLM is asked to simulate")
    ap.add_argument("--strategy", default="baseline", choices=list(STRATEGIES),
                    help="baseline = the age prompt; teacher = the ability prompt (measured per-age profile); "
                         "teacher_turn = teacher with the talk profile per turn; teacher_vocab = teacher_turn + vocabulary line")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="sampling temperature where the provider accepts it (reasoning GPT models fix it at 1.0; "
                         "a provider that rejects it is called without it and stats() records that)")
    ap.add_argument("--replay-contexts", default="data/seeds/replay_contexts_v2test.json",
                    help="the replay openings (rebuilt by run/01_data.sh)")
    ap.add_argument("--max-slots", type=int, default=None, help="cap the slots answered (default: all)")
    ap.add_argument("--out", default=None, help="output JSONL (default data/generated/eng/replay_<bin>.jsonl)")
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                    help="parallel in-flight API calls (1 = sequential)")
    args = ap.parse_args()

    lang = "eng"
    backend, model_label = build_backend(args.backend, args.model, temperature=args.temperature)
    slots = load_replay_slots(args.replay_contexts, lang, args.age_bin)
    acts = collections.Counter(s.get("activity", "unknown") for s in slots)
    print(f"[replay] bin={args.age_bin} strategy={args.strategy} "
          f"backend={backend.name} model={model_label}  ({len(slots)} gold slots)")
    print("[replay] activity: " + " ".join(f"{k}={v}" for k, v in acts.most_common()))
    rows = generate_replay(backend, slots, args.age_bin, lang, args.strategy,
                           model_label, args.max_slots, concurrency=args.concurrency)
    out = Path(args.out) if args.out else Path("data/generated") / lang / f"replay_{args.age_bin}.jsonl"

    out.parent.mkdir(parents=True, exist_ok=True)  # --out may name a directory that does not exist yet
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} rows -> {out}")
    s = backend.stats()
    line = f"usage [{s['model']}]: {s['calls']} calls | in {s['input_tokens']} out {s['output_tokens']}"
    if s.get("reasoning_tokens"):
        line += f" (+reasoning {s['reasoning_tokens']}, billed as output)"
    if "cache_read_input_tokens" in s:
        line += f" | cache_read {s['cache_read_input_tokens']}"
    if "cache_creation_input_tokens" in s:
        line += f" cache_write {s['cache_creation_input_tokens']}"
    print(line)
    write_usage_sidecar(out, backend, s, args)


if __name__ == "__main__":
    main()
