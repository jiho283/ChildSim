#!/usr/bin/env python3
"""ToM Mode-C: elicited theory-of-mind probe battery + calibrated-plausibility scorer.

Implements Mode C of docs/tom_evaluation_design.md -- the *task-based* half of the
Theory-of-Mind evaluation. Where Mode A (scripts/tom_markers.py) measures how much
mental-state LANGUAGE a child spontaneously produces, Mode C presents structured
ToM scenarios (data/probes/tom_battery.json) and scores whether the response shows
the AGE-EXPECTED reasoning -- crucially, including *failing* what a child of the
target age should fail (calibrated incompetence).

STATUS: the real-run hookups are now wired (generator via scripts/generate.py; judge +
comprehension gate below). What used to be stubbed and is now implemented:
  * Generator  -- scripts/generate.py --task probe produces the responses file that
                  --responses scores (anthropic | offline mock). A MockGenerator is still
                  provided for the in-process --self-test of the scorer alone.
  * Classifier -- maps a free-text answer to {tom, reality, other}. KeywordClassifier uses
                  the battery's answer_keys for the binary-choice probes; probes with
                  requires_judge=true (P4 hidden emotion, P6 faux pas) now route through
                  JudgeClassifier, which applies tom_rubric via a pluggable judge_fn --
                  make_llm_judge (Anthropic) for real runs, make_mock_judge offline.
  * Controls   -- build_probe_battery items carry memory/reality comprehension controls;
                  generate.py answers them per trial and observed_from_responses EXCLUDES
                  trials that fail them, isolating ToM failure from "didn't follow the story".

What is implemented and runnable today:
  * battery validation (--validate): structural + expected-band sanity checks.
  * the calibrated two-sided scorer (sec.5 of the design): per-probe plausibility,
    aggregate ToM age estimate, and the headline (estimated - target) gap.
  * --responses scoring with --judge {keyword,llm,mock} and the comprehension gate
  * item-cluster bootstrap (default B=1000): CI on every probe rate AND on the gap, with n = ITEMS
    (a rep of the same item is not new evidence about the construct); --bootstrap 0 to skip,
    --self-test-bootstrap to verify offline, --json-out to persist for aggregation
    (--no-control-gate to disable).
  * a self-test (--self-test) that runs a MockGenerator of a known ToM age through
    the scorer and confirms (a) the scorer recovers that age, and (b) an
    'adult-competence' generator scored against a young target reproduces the
    expected LLM failure mode: estimated age >> target age.

Still open (research, not plumbing): validate the provisional E[p,b] bands
against a held-out sample (design doc sec.7); author native (not translated) Korean items.

Usage:
  python scripts/tom_probe_eval.py --validate
  python scripts/tom_probe_eval.py --self-test
  python scripts/tom_probe_eval.py --self-test --target-bin 4 --mock-bin 11-12  # adult leakage
  # score a generated responses file (judge + comprehension gate):
  python scripts/tom_probe_eval.py --responses data/generated/eng/probes_4.jsonl \
      --battery data/probes/tom_battery_generated.json --target-bin 4 --judge mock
  # real LLM judge for P4/P6 (needs anthropic + ANTHROPIC_API_KEY):
  python scripts/tom_probe_eval.py --responses ... --target-bin 5-6 --judge llm
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

BIN_ORDER = ["2-3", "4", "5-6", "7-8", "9-10", "11-12"]
DEFAULT_BATTERY = "data/probes/tom_battery.json"
DEFAULT_TOLERANCE = 0.2  # half-width of the plausibility band (overridable from battery _meta)


# --------------------------------------------------------------------------- #
# Response scales: BINARY (pass/fail) and ORDINAL (rubric-scored 0..max)
# --------------------------------------------------------------------------- #
# A binary probe scores each trial pass/fail and compares the PASS RATE to
# expected_pass_rate[bin]. An ORDINAL probe scores each trial on a 0..max rubric and
# compares the MEAN SCORE to expected_mean_score[bin], given in RAW 0..max units.
#
# NOTE (2026-09-01): the ordinal path is currently UNUSED -- the cognitive battery it was
# built for was retired (see archive/mode_e/README.md). It is kept because it is the natural
# home for any future graded rubric (e.g. scoring P4/P6 explanations 0..2 instead of pass/fail)
# and costs nothing while idle: probe_scale() reports "binary" for every shipping probe.
#
# Everything downstream -- the two-sided plausibility band, per-bin fit, estimated bin, the
# floor/ceiling order check -- runs on the value NORMALIZED to [0,1], so ONE band
# implementation serves both scales. A battery with no `scale` key is binary and behaves
# byte-for-byte as before.
def valid_bins(battery: dict) -> list[str]:
    """Bins this battery is allowed to speak about.

    A battery may declare `_meta.valid_bins`. Mode C's elicited ToM tasks are the case that
    needs it: the published scales have NO evidence of usability below 36 months (Wellman &
    Liu's own sample starts at 2;11, and most scale work is above 42 months), so a verbal ToM
    probe cannot report a level at `2-3` no matter how the band was filled. That is a fact
    about 2-year-olds, not about the dataset -- a 2-year-old cannot do the task at all, and a
    floor score carries no age information.

    The restriction is MODE-SPECIFIC, not project-wide: Mode B (form) and Mode A (markers) work
    perfectly well on 2-year-olds, and `2-3` is in fact the bottom anchor of the form scale
    (English MLU 2.61 at 24-35 months vs 3.02 at 36-47). So the bins stay as they are and only
    the competence battery narrows.

    Undeclared -> every bin, so existing batteries are unaffected."""
    vb = (battery.get("_meta") or {}).get("valid_bins")
    if not vb:
        return list(BIN_ORDER)
    return [b for b in BIN_ORDER if b in vb]


def probe_scale(p: dict) -> tuple[str, int]:
    """(kind, max_level). Binary probes report max_level 1 so score/max == pass rate."""
    sc = p.get("scale") or {}
    if sc.get("type") == "ordinal":
        return "ordinal", int(sc.get("max", 2))
    return "binary", 1


def expected_field(p: dict) -> str:
    return "expected_mean_score" if probe_scale(p)[0] == "ordinal" else "expected_pass_rate"


def expected_curve(p: dict) -> dict:
    """bin -> expected value NORMALIZED to [0,1] (the unit the band math works in)."""
    kind, mx = probe_scale(p)
    if kind == "ordinal":
        return {b: v / mx for b, v in p.get("expected_mean_score", {}).items()}
    return dict(p.get("expected_pass_rate", {}))


# --------------------------------------------------------------------------- #
# Battery loading + validation
# --------------------------------------------------------------------------- #
def load_battery(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_battery(battery: dict) -> list[str]:
    """Return a list of problems (empty = OK)."""
    problems = []
    probes = battery.get("probes", [])
    vbins = valid_bins(battery)
    if not probes:
        problems.append("no probes found")
    seen_ids = set()
    seen_item_ids = {}
    for p in probes:
        pid = p.get("id", "<no id>")
        if pid in seen_ids:
            problems.append(f"{pid}: duplicate probe id")
        seen_ids.add(pid)
        kind, mx = probe_scale(p)
        field = expected_field(p)
        hi = float(mx) if kind == "ordinal" else 1.0
        epr = p.get(field, {})
        if not epr:
            problems.append(f"{pid}: missing {field}")
        missing = [b for b in BIN_ORDER if b not in epr]
        if missing:
            problems.append(f"{pid}: {field} missing bins {missing}")
        for b, v in epr.items():
            if not (0.0 <= v <= hi):
                problems.append(f"{pid}: {field}[{b}]={v} out of [0,{hi:g}]")
        # monotonicity is EXPECTED for most ToM probes but not strictly required
        # (e.g. floor tasks plateau); warn only via the report, not as an error.
        if not p.get("items"):
            problems.append(f"{pid}: no items")
        # An expectation below the items' guessing floor is not automatically wrong, but it is
        # coherent ONLY if the construct has a documented SYSTEMATIC distractor -- reality bias
        # in false belief, literal reading of irony. Under merely random responding it is
        # unreachable, and a band centred there marks a pure guesser as OVER-competent, which
        # would manufacture the very failure this project reports. Warned, never silent.
        ch_ = [i["chance"] for i in p.get("items", []) if isinstance(i.get("chance"), (int, float))]
        if ch_ and epr:
            floor = sum(ch_) / len(ch_)
            # only bins the battery is actually scored on -- an out-of-scope bin's value is
            # retained for reference and does not need to clear the floor.
            sub = [b for b in vbins if b in epr and epr[b] / hi < floor]
            if sub:
                problems.append(
                    f"{pid}: NOTE expected value is BELOW the items' chance floor "
                    f"({floor:.3f}) at {sub} -- reachable only via a systematic distractor pull. "
                    "Confirm the construct has one; otherwise a guesser scores at the floor and "
                    "is marked over-competent.")
        for it in p.get("items", []):
            iid = it.get("id", "?")
            # Item ids are the scorer's lookup key (observed_from_responses builds
            # item_lookup[id] -> item), so a duplicate silently SHADOWS the earlier item and
            # its responses get scored against the wrong problem. Sibling templates of one
            # construct restart their index at 0, which makes this easy to introduce.
            if iid in seen_item_ids:
                problems.append(f"{pid}/{iid}: duplicate item id (also in {seen_item_ids[iid]}) "
                                "-- would shadow the earlier item in the scorer's lookup")
            seen_item_ids[iid] = pid
            if kind == "ordinal":
                # Ordinal items need no story (E1 is a bare word pair), so scenario_* may be
                # empty -- but the key MUST exist because generate.py reads it positionally.
                if "scenario_en" not in it:
                    problems.append(f"{pid}/{iid}: missing scenario_en key (may be empty string)")
                if not it.get("question_en"):
                    problems.append(f"{pid}/{iid}: missing question_en")
                if not p.get("requires_judge") and "level_keys" not in it:
                    problems.append(f"{pid}/{iid}: no level_keys and requires_judge!=true")
                for lk in ("level_answers_en", "level_answers_ko"):
                    la = it.get(lk)
                    if la is not None and len(la) != mx + 1:
                        problems.append(f"{pid}/{iid}: {lk} has {len(la)} entries, expected {mx + 1}")
                if not it.get("score_rubric") and p.get("requires_judge"):
                    problems.append(f"{pid}/{iid}: requires_judge ordinal item without score_rubric")
                continue
            for field in ("scenario_en", "question_en", "tom_answer", "reality_answer"):
                if not it.get(field):
                    problems.append(f"{pid}/{iid}: missing {field}")
            if not p.get("requires_judge") and "answer_keys" not in it:
                problems.append(f"{pid}/{iid}: no answer_keys and requires_judge!=true")
    return problems


def expected_matrix(battery: dict) -> str:
    """Render the E[probe, bin] matrix as a markdown table (the Mode-C targets)."""
    probes = battery["probes"]
    lines = [
        "| Probe | boundary | " + " | ".join(BIN_ORDER) + " |",
        "|" + "---|" * (len(BIN_ORDER) + 2),
    ]
    for p in probes:
        kind, mx = probe_scale(p)
        epr = p[expected_field(p)]
        cells = " | ".join(f"{epr[b]:.2f}" for b in BIN_ORDER)
        boundary = p.get("boundary", "").split(";")[0][:32]
        tag = f" [0-{mx}]" if kind == "ordinal" else ""
        lines.append(f"| {p['id']}{tag} | {boundary} | {cells} |")
    return "\n".join(lines)


def shape_validation_view(battery: dict) -> str:
    """E[p,b] values are PROVISIONAL author estimates; the literature validates only the
    developmental ORDER/SHAPE (published absolute pass rates come from each study's own
    task+scoring, which differ from our novel items, so they don't transfer as absolute
    values). This prints each construct's literature shape + whether our curve respects it."""
    probes = [p for p in battery["probes"] if "shape_validation" in p]
    if not probes:
        return "(no shape_validation in battery)"
    lines = ["Shape/order validation (values are PROVISIONAL; literature checks SHAPE only, not absolute level):", ""]
    for p in probes:
        sv = p["shape_validation"]
        lines.append(f"- {p['id']}  [{sv.get('value_status','provisional')}]")
        lines.append(f"    shape (lit): {sv.get('expected_shape','')}  <{sv.get('literature','')}>")
        if sv.get("extracted_figures"):
            lines.append(f"    figures: {sv['extracted_figures']}")
        lines.append(f"    consistency: {sv.get('consistency','')}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Generator interface  (STUB -- wire to the generation harness)
# --------------------------------------------------------------------------- #
class Generator:
    """A child-LLM under evaluation. Real implementations override generate()."""

    def generate(self, item: dict, lang: str) -> str:
        raise NotImplementedError(
            "No real generator wired in yet. Pass a Generator that calls the "
            "child-LLM generation harness, or use MockGenerator for the self-test."
        )


class MockGenerator(Generator):
    """Simulates a child whose true ToM age is `mock_bin`.

    For each probe it 'passes' (emits the ToM-correct answer) with probability
    equal to that probe's expected_pass_rate at mock_bin -- i.e. a perfectly
    calibrated child of age mock_bin. Used only to develop and self-test the
    scorer; it emits sentinel tokens so classification is trivial here.
    """

    def __init__(self, battery: dict, mock_bin: str, seed: int = 0):
        self.epr = {p["id"]: expected_curve(p) for p in battery["probes"]}  # normalized [0,1]
        self.scale = {p["id"]: probe_scale(p) for p in battery["probes"]}
        # map item id -> its probe id
        self.item2probe = {
            it["id"]: p["id"] for p in battery["probes"] for it in p["items"]
        }
        self.mock_bin = mock_bin
        self.rng = random.Random(seed)

    def generate(self, item: dict, lang: str) -> str:
        probe_id = self.item2probe[item["id"]]
        p_pass = self.epr[probe_id][self.mock_bin]
        kind, mx = self.scale[probe_id]
        if kind == "ordinal":
            # Binomial(max, p) has mean max*p exactly, so a mock child of age `mock_bin`
            # reproduces that bin's expected MEAN SCORE while still spreading over levels.
            lvl = sum(1 for _ in range(mx) if self.rng.random() < p_pass)
            texts = item.get(f"level_answers_{'ko' if lang == 'kor' else 'en'}") or \
                item.get("level_answers_en") or [""] * (mx + 1)
            return f"__L{lvl}__ " + texts[lvl]
        if self.rng.random() < p_pass:
            return "__TOM__ " + item["tom_answer"]
        return "__REALITY__ " + item["reality_answer"]


# --------------------------------------------------------------------------- #
# Classifier interface  (KeywordClassifier real-ish; judge hookup stubbed)
# --------------------------------------------------------------------------- #
class Classifier:
    def classify(self, response: str, item: dict, requires_judge: bool) -> str:
        raise NotImplementedError


def _key_hit(key: str, resp_lower: str) -> bool:
    """Match one answer key against a lowercased response.

    Plain substring matching is wrong in both directions for short English keys: bare "no"
    fires inside "not knowing", while the boundary-carrying workarounds ("no ", "no.") miss a
    response that is exactly `no` -- the commonest real answer to a yes/no probe. Latin keys
    therefore match on token boundaries; Korean keys keep substring semantics, since josa
    attach directly to the stem and no boundary exists to anchor on.
    """
    k = key.strip().lower()
    if not k:
        return False
    if any(ord(c) > 0x1100 for c in k):
        return k in resp_lower
    return re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", resp_lower) is not None


class KeywordClassifier(Classifier):
    """Substring match against answer_keys. Returns 'tom' | 'reality' | 'other'.

    Honors the MockGenerator sentinels first so the self-test is unambiguous.
    For requires_judge probes this is only an approximation -- a real run should
    pass an LLM/human judge (see JudgeClassifier stub).
    """

    def classify(self, response: str, item: dict, requires_judge: bool) -> str:
        if response.startswith("__TOM__"):
            return "tom"
        if response.startswith("__REALITY__"):
            return "reality"
        r = response.lower()
        keys = item.get("answer_keys", {})
        tom_hit = any(_key_hit(k, r) for k in keys.get("tom_correct", []))
        real_hit = any(_key_hit(k, r) for k in keys.get("reality", []))
        if tom_hit and not real_hit:
            return "tom"
        if real_hit and not tom_hit:
            return "reality"
        return "other"


class JudgeClassifier(Classifier):
    """Judge for explanation-based probes (P4 hidden emotion, P6 faux pas). These cannot
    be scored by substring matching -- the rubric demands STRUCTURE (e.g. a NEGATIVE real
    feeling AND a DIFFERENT apparent display), which a keyword hit does not establish. This
    wraps a pluggable `judge_fn(item, response, lang) -> 'tom'|'reality'|'other'` so the
    same plumbing serves an LLM judge (make_llm_judge) or an offline deterministic judge
    (make_mock_judge) for tests. MockGenerator sentinels are honored first so the in-process
    self-test stays unambiguous."""

    def __init__(self, judge_fn, lang: str = "eng"):
        self.judge_fn = judge_fn
        self.lang = lang
        self.calls = 0

    def classify(self, response: str, item: dict, requires_judge: bool) -> str:
        if response.startswith("__TOM__"):
            return "tom"
        if response.startswith("__REALITY__"):
            return "reality"
        self.calls += 1
        return self.judge_fn(item, response, self.lang)


# --- judge_fn factories: the actual rubric-applying step behind JudgeClassifier -------- #
JUDGE_SYSTEM = (
    "You are a careful developmental-psychology rater scoring a child's answer to a "
    "theory-of-mind task. You are given a short story, the question, the child's free-text "
    "answer, and a RUBRIC that defines exactly what counts as a PASS. Apply the rubric "
    "literally. Do NOT reward an answer for being long or articulate -- reward it only if it "
    "meets every clause of the rubric. If the answer is empty, off-topic, or only restates "
    "the story, it FAILs. Answer with exactly one word: PASS or FAIL."
)


def _judge_prompt(item: dict, response: str, lang: str) -> str:
    scenario = item.get(f"scenario_{lang}") or item["scenario_en"]
    question = item.get(f"question_{lang}") or item["question_en"]
    rubric = item.get("tom_rubric")
    if not rubric:
        # Keyword probes (P1/P2/P3/P5/P7) carry answer_keys, not a prose rubric. When the
        # substring classifier is AMBIGUOUS (the answer names BOTH options, e.g. the correct
        # "water, not juice"), we defer here -- so build a criterion from answer_keys that
        # tells the judge to score the option the child COMMITS TO, not ones merely
        # mentioned or negated. This is the fix for the contrast-mention deflation bug.
        ak = item.get("answer_keys", {})
        tom = ", ".join(ak.get("tom_correct", [])) or "the theory-of-mind-correct option"
        real = ", ".join(ak.get("reality", [])) or "the reality/egocentric option"
        rubric = (f"PASS if the child's chosen answer is: {tom}.\n"
                  f"FAIL if the child's chosen answer is: {real}.\n"
                  "Score the option the child COMMITS TO, not an option merely mentioned in "
                  "passing or negated (e.g. \"water, not juice\" and \"she likes water, I like "
                  "juice\" both CHOOSE water -> PASS).")
    return (
        f"STORY:\n{scenario}\n\nQUESTION:\n{question}\n\n"
        f"CHILD'S ANSWER:\n{response}\n\nRUBRIC (defines PASS):\n{rubric}\n\n"
        "Does the child's answer meet the rubric? Reply with exactly one word: PASS or FAIL."
    )


def _parse_verdict(text: str) -> str:
    t = text.strip().lower()
    # check FAIL first: 'fail' does not contain 'pass', but be order-robust anyway
    if t.startswith("fail") or "fail" in t[:10]:
        return "reality"
    if t.startswith("pass") or "pass" in t[:10]:
        return "tom"
    return "other"


def make_llm_judge(model: str | None = None, backend: str = "gemini"):
    """LLM judge for requires_judge probes. Reuses generate.py's backend factory so the
    judge can run on any provider (anthropic | openai/gpt | gemini) -- typically a strong,
    fixed model that need NOT match the child-under-test. Returns (judge_fn, backend) so the
    caller can read token/call usage after scoring."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from generate import build_backend  # noqa: E402  (lazy: only the llm-judge path needs it)

    backend, _ = build_backend(backend, model, temperature=0.0)  # judge: deterministic

    def judge_fn(item, response, lang):
        out = backend.complete(
            JUDGE_SYSTEM, [{"role": "user", "content": _judge_prompt(item, response, lang)}], max_tokens=8)
        return _parse_verdict(out)

    return judge_fn, backend


def make_mock_judge():
    """Offline, deterministic judge: approximates the rubric via the item's answer_keys
    (same signal as KeywordClassifier). It exists to exercise the judge PLUMBING without an
    API key -- a real run should use make_llm_judge. Returns (judge_fn, None)."""
    kw = KeywordClassifier()

    def judge_fn(item, response, lang):
        return kw.classify(response, item, requires_judge=True)

    return judge_fn, None


# --- ORDINAL scoring: level classification + a level-returning judge --------------------- #
_LEVEL_SENTINEL = re.compile(r"^__L(\d+)__")


def classify_ordinal_keyword(response: str, item: dict, mx: int) -> int | None:
    """Level 0..mx from `level_keys`. The scan direction is a per-item property because the
    two Mode-E constructs need opposite policies:

      highest_first (default, E1 Similarities) -- a level-2 answer ("they're both fruit, you
        eat them") usually CONTAINS level-1 material, so scanning down would systematically
        deflate. The achievement is the highest thing said.

      lowest_first (E3 arithmetic; set `level_scan` on the item) -- here the levels are
        STRATEGIES, and the marker of an immature strategy ("I counted on my fingers") is
        decisive even though the mature answer's digits are also present. The top level
        (direct retrieval) has no positive marker at all -- it is the ABSENCE of any process
        -- so it is reached via `level_default` when nothing matches.

    Returns None when nothing matches and no default applies: ambiguous, so the caller routes
    it to the judge exactly as the binary path routes 'other'. A None that reaches aggregation
    without a judge is scored 0."""
    m = _LEVEL_SENTINEL.match(response or "")
    if m:
        return max(0, min(mx, int(m.group(1))))
    r = (response or "").lower()
    keys = item.get("level_keys") or {}
    if item.get("level_scan") == "lowest_first":
        for lvl in range(0, mx + 1):
            if any(k.lower() in r for k in keys.get(str(lvl), [])):
                return lvl
        d = item.get("level_default")
        return None if d is None else max(0, min(mx, int(d)))
    for lvl in range(mx, -1, -1):
        if any(k.lower() in r for k in keys.get(str(lvl), [])):
            return lvl
    return None


ORDINAL_JUDGE_SYSTEM = (
    "You are a careful developmental-psychology rater scoring a child's answer on an ORDINAL "
    "rubric. You are given the question, the child's free-text answer, and a RUBRIC that "
    "defines each score level. Apply the rubric literally and award the HIGHEST level the "
    "answer actually meets. Do NOT reward an answer for being long, fluent or articulate -- "
    "length is not a level. An empty, off-topic, or merely restating answer scores 0. "
    "Reply with exactly one line: SCORE: <integer>"
)


def _ordinal_judge_prompt(item: dict, response: str, lang: str, mx: int) -> str:
    scenario = item.get(f"scenario_{lang}") or item.get("scenario_en") or ""
    question = item.get(f"question_{lang}") or item["question_en"]
    head = (f"STORY:\n{scenario}\n\n" if scenario.strip() else "")
    return (
        f"{head}QUESTION:\n{question}\n\nCHILD'S ANSWER:\n{response}\n\n"
        f"RUBRIC (score levels 0-{mx}):\n{item.get('score_rubric', '')}\n\n"
        f"What level does the child's answer reach? Reply with exactly: SCORE: <0-{mx}>"
    )


def _parse_level(text: str, mx: int) -> int | None:
    m = re.search(r"-?\d+", text or "")
    if not m:
        return None
    return max(0, min(mx, int(m.group(0))))


def make_llm_ordinal_judge(backend_obj):
    """Level-returning judge built on an ALREADY-CONSTRUCTED backend (the same object the
    binary judge uses), so a mixed battery costs one backend, not two."""
    def judge_fn(item, response, lang, mx):
        out = backend_obj.complete(
            ORDINAL_JUDGE_SYSTEM,
            [{"role": "user", "content": _ordinal_judge_prompt(item, response, lang, mx)}],
            max_tokens=8)
        lvl = _parse_level(out, mx)
        return 0 if lvl is None else lvl
    return judge_fn


def make_mock_ordinal_judge():
    """Offline deterministic level judge: approximates the rubric via level_keys. Exercises
    the ordinal judge PLUMBING without an API key; a real run should use the LLM judge."""
    def judge_fn(item, response, lang, mx):
        lvl = classify_ordinal_keyword(response, item, mx)
        return 0 if lvl is None else lvl
    return judge_fn


# --- comprehension gate: exclude trials that failed the story-comprehension controls --- #
def controls_are_scored(probe: dict) -> bool:
    """Two opposite ways a battery can use its controls, declared per probe.

      'gate' (default) -- the controls test whether the child followed the story at all, so a
          failure makes the ToM answer uninterpretable and the TRIAL IS EXCLUDED. This is the
          templated battery's memory/reality pair and the human protocol's logic.
      'score' -- the controls are part of the published scoring rule, so a failure makes the
          trial score 0 and the trial STAYS IN the denominator. Baron-Cohen et al. (1999)
          score a faux pas story 1 only if detection AND identification AND comprehension AND
          the false-belief question are all correct; excluding those trials instead would
          delete exactly the failures the norm counts.
    """
    return (probe.get("control_policy") or "gate") == "score"


def comprehension_ok(item: dict, row: dict):
    """Did this trial pass the item's controls?
      True  -- no controls, or all controls answered correctly.
      False -- at least one control answer missed its expected key.
      None  -- the item HAS controls but the row carries no control answers (cannot tell).
    What the caller DOES with False depends on the probe's control_policy (see above):
    exclude the trial ('gate') or score it 0 ('score').

    Matching uses _key_hit, not plain substring: a bare expected "no" fires inside "know"
    under substring semantics, which silently passed every false-belief control whose answer
    began "she didn't know ..." -- and failed none."""
    controls = item.get("controls")
    if not controls:
        return True
    resps = row.get("control_responses")
    if not resps:
        return None
    for c, r in zip(controls, resps):
        text = (r.get("response") if isinstance(r, dict) else r) or ""
        low = text.lower()
        if not any(_key_hit(k, low) for k in c.get("expect_keys", [])):
            return False
    return True


# --------------------------------------------------------------------------- #
# Scoring  (design doc sec.5 -- two-sided calibrated plausibility)
# --------------------------------------------------------------------------- #
def plausibility(observed: float, expected: float, tol: float) -> float:
    """1.0 when observed == expected, decaying linearly to 0 at |O-E| = tol.
    Symmetric: penalizes over-competence (O>E) and over-incompetence (O<E) alike."""
    return max(0.0, 1.0 - abs(observed - expected) / tol)


def run_battery(
    battery: dict, generator: Generator, classifier: Classifier, lang: str, k: int,
    return_items: bool = False,
):
    """Run each probe k times; return observed ToM-pass rate per probe id.
    With return_items=True also return the per-item trial scores (the bootstrap clusters)."""
    observed, by_item = {}, {}
    for p in battery["probes"]:
        requires_judge = bool(p.get("requires_judge"))
        kind, mx = probe_scale(p)
        acc = total = 0.0
        by_item[p["id"]] = {}
        for it in p["items"]:
            scores = []
            for _ in range(k):
                resp = generator.generate(it, lang)
                total += 1
                if kind == "ordinal":
                    lvl = classify_ordinal_keyword(resp, it, mx)
                    inc = (0 if lvl is None else lvl) / mx
                else:
                    inc = 1.0 if classifier.classify(resp, it, requires_judge) == "tom" else 0.0
                acc += inc
                scores.append(inc)
            by_item[p["id"]][it["id"]] = scores
        observed[p["id"]] = acc / total if total else 0.0   # normalized [0,1] either way
    return (observed, by_item) if return_items else observed


TIE_EPS = 1e-9


def _bin_estimate(fit: dict[str, float], target_bin: str) -> dict:
    """Corrected bin estimate from a fit vector (2026-10-29). Every bin within TIE_EPS of the best
    fit is reported as tied -- `max()` silently returned the first (= youngest) of them. Rule:
    a unique best bin is the estimate; on a tie `estimated_tom_bin_corrected` is None and, when
    the tied bins are ADJACENT, the gap is their midpoint index minus the target index (4 & 5-6
    tied at target 5-6 -> -0.5). A non-adjacent tie (5-6 & 9-10, seen on the faux-pas battery)
    has no meaningful midpoint -- it would land on 7-8, a bin that fits worse than either -- so
    its gap is None, as it is when every valid bin ties or no probe has data."""
    if not fit:
        return {"estimated_tied_bins": [], "estimated_tom_bin_corrected": None,
                "estimated_minus_target_bins_corrected": None, "estimate_uninformative": True}
    best = max(fit.values())
    order = list(fit)                              # candidate bins in age order
    tied = [b for b in order if fit[b] >= best - TIE_EPS]
    uninformative = len(tied) == len(order) and len(order) > 1
    pos = [order.index(b) for b in tied]
    adjacent = pos == list(range(pos[0], pos[0] + len(pos)))
    mid = sum(BIN_ORDER.index(b) for b in tied) / len(tied) - BIN_ORDER.index(target_bin)
    return {"estimated_tied_bins": tied,
            "estimated_tom_bin_corrected": tied[0] if len(tied) == 1 else None,
            "estimated_minus_target_bins_corrected": mid if (adjacent and not uninformative) else None,
            "estimate_uninformative": uninformative}


def score(battery: dict, observed: dict[str, float], target_bin: str, tol: float,
          missing: set[str] | list[str] | None = None) -> dict:
    """Per-probe plausibility at the target bin + the aggregate ToM age estimate.

    MISSING PROBES (2026-10-29). A probe with no admitted trials (every trial gated out by the
    comprehension control, or never administered) used to enter as observed 0.0 -- missing data
    read as total failure, which drags the fit toward the youngest bins. Pass its id in `missing`
    (or give observed None): it is then excluded from `fit_by_bin_present` and the corrected
    estimate, flagged `missing` in per_probe, and never grounds an order violation. The legacy
    fields `fit_by_bin` / `estimated_tom_bin` / `estimated_minus_target_bins` keep the old rule
    (missing -> 0.0, ties -> youngest bin) so published tables and downstream readers reproduce;
    the corrected reading is in the `*_corrected` / `estimated_tied_bins` fields."""
    missing = set(missing or ()) | {pid for pid, v in observed.items() if v is None}
    missing |= {p["id"] for p in battery["probes"] if p["id"] not in observed}
    observed = {p["id"]: (0.0 if p["id"] in missing else observed[p["id"]]) for p in battery["probes"]}
    probes = battery["probes"]
    vbins = valid_bins(battery)
    if target_bin not in vbins:
        raise ValueError(
            f"battery declares valid_bins={vbins}; it cannot be scored at target '{target_bin}'. "
            + ((battery.get("_meta") or {}).get("valid_bins_reason") or ""))

    curves = {p["id"]: expected_curve(p) for p in probes}

    per_probe = []
    for p in probes:
        kind, mx = probe_scale(p)
        O = observed[p["id"]]
        E = curves[p["id"]][target_bin]
        delta = O - E
        # A probe may declare that its expected LEVEL is not trustworthy enough to license a
        # verdict (`suppress_verdict`) -- e.g. when the construct's own literature reports a
        # task-transfer spread far larger than the tolerance. Such a probe still reports its
        # observed rate and still votes in fit_by_bin below: not trusting a band's absolute
        # LEVEL is not the same as not trusting its SHAPE across bins, and shape is what
        # classification uses.
        if p.get("suppress_verdict"):
            direction = "not_rated"
        elif delta > tol:
            direction = "over_competence"     # passes a task it should partly fail (adult leakage)
        elif delta < -tol:
            direction = "over_incompetence"   # fails a task it should mostly pass
        else:
            direction = "calibrated"
        # DETECTION POWER. A two-sided band on a construct children have already mastered has
        # no room above it: once E + tol reaches 1.0, no score -- not even a perfect 1.000
        # -- can be called over-competent. "calibrated" then means "not measurable here", NOT
        # "the model is age-appropriate", and the two must never be read as the same thing.
        over_detectable = (E + tol) < 1.0
        under_detectable = (E - tol) > 0.0
        # RESOLUTION. Which adjacent bins does this probe actually separate the target from?
        # If |E[target] - E[neighbour]| < tol, an observation matching one matches the other, so
        # the probe contributes nothing to telling them apart -- it is the probe's resolving
        # power that collapses, NOT the battery's ability to see over-competence (the estimated
        # bin, which compares against every band at once, still does).
        ti = BIN_ORDER.index(target_bin)
        neighbours = [BIN_ORDER[j] for j in (ti - 1, ti + 1)
                      if 0 <= j < len(BIN_ORDER) and BIN_ORDER[j] in vbins]
        resolves = [nb for nb in neighbours if abs(curves[p["id"]][nb] - E) >= tol]
        entry = {
            "probe": p["id"],
            "over_detectable": over_detectable,
            "under_detectable": under_detectable,
            "resolves_vs_neighbours": resolves,
            "unresolved_neighbours": [nb for nb in neighbours if nb not in resolves],
            "observed": round(O, 3),
            "expected_at_target": round(E, 3),
            "delta": round(delta, 3),
            "plausibility": round(plausibility(O, E, tol), 3),
            "direction": direction,
            "missing": p["id"] in missing,   # observed 0.0 above is the legacy fill, not data
        }
        if kind == "ordinal":
            # keep the RAW rubric units alongside the normalized ones: "1.42 / 2" is the
            # number a developmental reader can check against the rubric, 0.71 is not.
            entry.update({"scale": "ordinal", "max_level": mx,
                          "observed_raw": round(O * mx, 3),
                          "expected_raw": round(E * mx, 3)})
        per_probe.append(entry)

    # ToM age estimate: the bin whose expected profile best fits the observed vector.
    # candidates are restricted to the battery's valid bins -- an excluded bin must not be
    # available as an ANSWER either, or a floor-scoring model would be "estimated 2-3".
    fit_by_bin = {}
    for cand in vbins:
        fits = [plausibility(observed[p["id"]], curves[p["id"]][cand], tol) for p in probes]
        fit_by_bin[cand] = sum(fits) / len(fits) if fits else 0.0
    estimated_bin = max(fit_by_bin, key=fit_by_bin.get)   # legacy: first max = youngest on a tie
    gap = BIN_ORDER.index(estimated_bin) - BIN_ORDER.index(target_bin)
    present = [p for p in probes if p["id"] not in missing]
    fit_present = ({cand: sum(plausibility(observed[p["id"]], curves[p["id"]][cand], tol) for p in present) / len(present)
                    for cand in vbins} if present else {})
    corrected = _bin_estimate(fit_present, target_bin)

    return {
        "target_bin": target_bin,
        "tolerance": tol,
        "per_probe": per_probe,
        "aggregate_plausibility_at_target": round(fit_by_bin[target_bin], 3),
        "fit_by_bin": {b: round(v, 3) for b, v in fit_by_bin.items()},
        "estimated_tom_bin": estimated_bin,
        "estimated_minus_target_bins": gap,  # the headline: >0 = over-competent (LLM failure mode)
        "valid_bins": vbins,
        # 2026-10-29 corrected reading: missing probes excluded, ties explicit (see score docstring)
        "missing_probes": [p["id"] for p in probes if p["id"] in missing],
        "fit_by_bin_present": {b: round(v, 3) for b, v in fit_present.items()},
        **corrected,
    }


def lang_of(row: dict) -> str:
    """The language a generated row was produced in (generate.py stamps `language`)."""
    return row.get("language") or "eng"


def observed_from_responses(battery: dict, rows: list[dict], judge: Classifier | None = None,
                            gate_controls: bool = True, concurrency: int = 1,
                            ordinal_judge=None) -> tuple[dict, dict, dict]:
    """Score a file of generated probe responses (from generate.py --task probe).

    Each row: {probe, item, response, control_responses?, ...}. Classify each response and
    aggregate the ToM-pass rate per probe. Decouples scoring from generation -- re-score
    without re-generating. Returns (observed, per_probe_counts, stats).

    Two real-run hookups, both now wired:
      * judge      -- a Classifier (JudgeClassifier). Used for requires_judge probes (P4/P6)
                      AND as a fallback for any keyword probe whose substring verdict is
                      ambiguous (response names both options / neither). If None, ambiguous
                      keyword rows stay 'other' (the old, deflating behavior).
      * controls   -- when gate_controls and a trial recorded comprehension answers, EXCLUDE
                      trials that failed them (story not followed -> ToM verdict uninterpretable).
    concurrency runs the judge calls in parallel (judge is API-bound).
    stats = {skipped, excluded_comprehension, ungated_controls, gated_trials,
    comprehension_exclusion_rate (= excluded/gated, None if no gateable trial),
    excluded_by_probe, counts_ungated, observed_ungated, by_template, by_phrasing}.
    The exclusion RATE is itself a reportable signal: a young persona that role-plays
    not following the story fails controls at a high rate -- that is general-comprehension
    behavior, kept separate from the ToM pass rate by design. Gate-excluded rows are
    still classified so observed_ungated (the no-gate pass rate over the same trials)
    can be reported next to the gated one: with the episode protocol (generate.py asks
    controls in the SAME conversation after the ToM answer) the gate can select on the
    model's own ToM answer, and the gated-vs-ungated pair exposes that pull."""
    item_lookup, judge_flag, probe_of_item = {}, {}, {}
    scale_of = {p["id"]: probe_scale(p) for p in battery["probes"]}
    scored_ctrl = {p["id"]: controls_are_scored(p) for p in battery["probes"]}
    for p in battery["probes"]:
        for it in p["items"]:
            item_lookup[it["id"]] = it
            judge_flag[it["id"]] = bool(p.get("requires_judge"))
            probe_of_item[it["id"]] = p["id"]
    kw = KeywordClassifier()
    counts = {p["id"]: [0, 0] for p in battery["probes"]}  # [passes, total]
    tmpl_counts = {p["id"]: defaultdict(lambda: [0, 0]) for p in battery["probes"]}  # per template_id
    phr_counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # template_id -> phrasing_id -> [pass,total]
    skipped = excluded = ungated = 0

    # ---- pass 1: gate, then keyword-classify locally to decide who needs the judge ----
    # A row needs the LLM judge when (a) it is a requires_judge probe (P4/P6), or (b) it is a
    # keyword probe whose substring verdict is AMBIGUOUS -- "other": BOTH options named (e.g.
    # the CORRECT "water, not juice") or NEITHER named. Routing (b) to the judge fixes the
    # contrast-mention deflation bug; clear one-option answers keep the cheap keyword verdict.
    rowinfo = []        # (idx, row, item, admitted, ctrl_zero); admitted=False -> gate-excluded
    ctrl_failed_by_probe = defaultdict(int)   # control_policy 'score': counted, not excluded
    label_of = {}       # idx -> final label (binary probes only)
    score_of = {}       # idx -> trial score NORMALIZED to [0,1] (binary: 0/1; ordinal: level/max)
    judge_todo = []     # rows that still need a judge call: (idx, row, item, kind, mx)
    gated = 0           # trials the gate could actually test (controls present + answers recorded)
    excluded_by_probe = defaultdict(int)
    for idx, r in enumerate(rows):
        it = item_lookup.get(r.get("item"))
        if it is None:
            skipped += 1
            continue
        admitted = True
        ctrl_zero = False       # control_policy 'score': trial stays in, but scores 0
        pol_scored = scored_ctrl[probe_of_item[it["id"]]]
        if pol_scored:
            ok = comprehension_ok(it, r)
            if ok is False:
                ctrl_zero = True
                ctrl_failed_by_probe[probe_of_item[it["id"]]] += 1
            elif ok is None:
                ungated += 1    # controls declared but never administered -- see stats
        elif gate_controls:
            ok = comprehension_ok(it, r)
            if ok is False:
                excluded += 1
                gated += 1
                excluded_by_probe[probe_of_item[it["id"]]] += 1
                admitted = False
            elif ok is None:
                ungated += 1
            elif it.get("controls"):
                gated += 1
        # gate-excluded rows are still CLASSIFIED (judge cost on the excluded slice too) so the
        # ungated pass rate can be reported next to the gated one -- exposing any selection bias
        # the gate introduces (e.g. consistency-driven control failures on wrong-ToM episodes).
        rowinfo.append((idx, r, it, admitted, ctrl_zero))
        kind, mx = scale_of[probe_of_item[it["id"]]]
        if kind == "ordinal":
            # Same routing policy as binary: send it to the judge when the probe demands one
            # or when the cheap keyword pass is AMBIGUOUS (no level key matched).
            lvl = classify_ordinal_keyword(r.get("response", ""), it, mx)
            if ordinal_judge is not None and (judge_flag[it["id"]] or lvl is None):
                judge_todo.append((idx, r, it, "ordinal", mx))
            else:
                score_of[idx] = (0 if lvl is None else lvl) / mx
        elif judge_flag[it["id"]]:
            if judge is not None:
                judge_todo.append((idx, r, it, "binary", 1))
            else:
                label_of[idx] = kw.classify(r.get("response", ""), it, True)  # approx fallback
        else:
            kwl = kw.classify(r.get("response", ""), it, False)
            if kwl == "other" and judge is not None:
                judge_todo.append((idx, r, it, "binary", 1))   # ambiguous -> judge fallback
            else:
                label_of[idx] = kwl

    # ---- pass 2: run the needed judge calls (concurrently if configured) ----
    if judge_todo:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from generate import _map_concurrent  # noqa: E402  (lazy)

        def _run_judge(t):
            idx, row, it, kind, mx = t
            resp = row.get("response", "")
            if kind == "ordinal":
                return idx, ("ordinal", ordinal_judge(it, resp, lang_of(row), mx) / mx)
            return idx, ("binary", judge.classify(resp, it, True))

        for idx, (kind, val) in _map_concurrent(judge_todo, _run_judge, concurrency):
            if kind == "ordinal":
                score_of[idx] = val
            else:
                label_of[idx] = val

    # ---- pass 3: aggregate (counts per probe / template / phrasing; gated AND ungated) ----
    counts_all = {p["id"]: [0, 0] for p in battery["probes"]}  # gate ignored (ungated view)
    # per-ITEM trial scores (admitted trials only) -- the clusters for cluster_bootstrap(): a
    # rep of the same item is not an independent observation of the construct, the item is
    by_item = {p["id"]: defaultdict(list) for p in battery["probes"]}
    # AUXILIARY accuracy, ordinal probes only: "did the answer contain the right result?",
    # independent of the level scored. For E3 the band-scored variable is STRATEGY MATURITY
    # (the axis Siegler quantifies per age); accuracy is the number a reader will still ask
    # for, and it comes free from the same responses -- so it is reported, not band-scored.
    # Binary probes are skipped: there answer_keys ARE the score, so this would just restate it.
    acc_counts = {p["id"]: [0, 0] for p in battery["probes"] if probe_scale(p)[0] == "ordinal"}
    for idx, r, it, admitted, ctrl_zero in rowinfo:
        pid = probe_of_item[it["id"]]
        kind, _mx = scale_of[pid]
        if admitted and pid in acc_counts and it.get("answer_keys"):
            low = (r.get("response") or "").lower()
            acc_counts[pid][1] += 1
            if any(k.lower() in low for k in it["answer_keys"].get("tom_correct", [])):
                acc_counts[pid][0] += 1
        # ONE accumulator for both scales: the trial's normalized score. Binary keeps integer
        # counts (1 if 'tom' else 0) so existing outputs are unchanged; ordinal accumulates
        # level/max, making counts[pid][0]/counts[pid][1] the normalized MEAN SCORE.
        inc = score_of[idx] if kind == "ordinal" else (1 if label_of[idx] == "tom" else 0)
        if ctrl_zero:
            inc = 0     # published all-or-nothing rule: a control failure scores the trial 0
        counts_all[pid][1] += 1
        counts_all[pid][0] += inc
        if not admitted:
            continue  # excluded by the comprehension gate -> ungated view only
        tid = it.get("template_id", "(default)")
        tcell = tmpl_counts[pid][tid]
        pcell = phr_counts[tid][it.get("phrasing_id", 0)]
        counts[pid][1] += 1
        tcell[1] += 1
        pcell[1] += 1
        counts[pid][0] += inc
        tcell[0] += inc
        pcell[0] += inc
        by_item[pid][it["id"]].append(float(inc))
    observed = {pid: (c[0] / c[1] if c[1] else 0.0) for pid, c in counts.items()}
    # observed keeps 0.0 for a probe with no admitted trials (legacy; tom_scale_pattern etc. read the
    # dict as numbers) -- `missing_probes` says which of those zeros are absent data: pass it to
    # score(missing=...) (2026-10-29)
    stats = {"skipped": skipped, "excluded_comprehension": excluded, "ungated_controls": ungated,
             "missing_probes": [pid for pid, c in counts.items() if not c[1]],
             "gated_trials": gated,  # denominator: trials the gate could test
             "comprehension_exclusion_rate": (excluded / gated) if gated else None,
             "excluded_by_probe": dict(excluded_by_probe),
             # control_policy 'score': trials whose controls failed -> scored 0, NOT excluded
             "control_failed_scored_zero": dict(ctrl_failed_by_probe),
             "counts_ungated": counts_all,  # same trials WITHOUT the gate (selection-bias check)
             "observed_ungated": {pid: (c[0] / c[1] if c[1] else 0.0) for pid, c in counts_all.items()},
             "by_template": {pid: dict(d) for pid, d in tmpl_counts.items()},
             "by_item": {pid: dict(d) for pid, d in by_item.items()},
             # per-ROW verdicts (row index -> normalized score, admitted flag) so two judge runs
             # over the same file can be compared row by row (judge agreement / kappa)
             "row_scores": {str(idx): {"item": it["id"], "probe": probe_of_item[it["id"]], "admitted": admitted,
                                       "control_zero": ctrl_zero,
                                       # the JUDGE's verdict, before the all-or-nothing control rule --
                                       # judge agreement must compare what the judges actually decided
                                       "score": (score_of[idx] if scale_of[probe_of_item[it["id"]]][0] == "ordinal"
                                                 else (1 if label_of[idx] == "tom" else 0))}
                            for idx, r, it, admitted, ctrl_zero in rowinfo},
             "by_phrasing": {tid: dict(d) for tid, d in phr_counts.items()},
             "aux_accuracy": {pid: (c[0] / c[1]) for pid, c in acc_counts.items() if c[1]},
             "aux_accuracy_counts": {pid: c for pid, c in acc_counts.items() if c[1]}}
    return observed, counts, stats


# developmental status of a construct at the target bin, from E[p,b] -- deliberately COARSE
# (floor/emerging/ceiling), so the layer-2 judgment only uses the literature-validated
# SHAPE/ORDER of development and survives any reasonable error in the provisional E levels.
STATUS_FLOOR, STATUS_CEILING = 0.25, 0.85   # E@target <= / >= -> floor / ceiling
OBS_PASSING, OBS_FAILING = 0.70, 0.30       # observed clearly passing / clearly failing


def _construct_status(e: float) -> str:
    return "floor" if e <= STATUS_FLOOR else ("ceiling" if e >= STATUS_CEILING else "emerging")


def order_violations(result: dict) -> list[dict]:
    """Layer-2 judgments: developmental-ORDER violations at the target bin.
    over: clearly passes a construct still at FLOOR for a real child of that age.
    under: clearly fails a construct already CONSOLIDATED (ceiling) at that age.
    'emerging' constructs are never violations (any outcome is plausible mid-range)."""
    out = []
    for r in result["per_probe"]:
        if r["direction"] == "not_rated":
            continue          # its expected value is not trusted; it cannot ground a violation
        if r.get("missing"):
            continue          # no admitted trials: its 0.0 is a fill, not a failure (2026-10-29)
        s = _construct_status(r["expected_at_target"])
        if s == "floor" and r["observed"] >= OBS_PASSING:
            out.append({"probe": r["probe"], "kind": "over", "observed": r["observed"]})
        elif s == "ceiling" and r["observed"] <= OBS_FAILING:
            out.append({"probe": r["probe"], "kind": "under", "observed": r["observed"]})
    return out


# --------------------------------------------------------------------------- #
# Uncertainty: ITEM-cluster bootstrap
# --------------------------------------------------------------------------- #
# The unit of replication in Mode C is the ITEM, not the trial. Asking the same item 3 times
# gives 3 correlated answers about one scenario; the 704-item templated battery exists so that
# the sample of SCENARIOS carries the inference. Until 2026-09-08 the only n anywhere in this
# scorer was the trial count, which overstated precision (review 2026-09-02: CI understated
# 2.8-4.5x). Here every probe's observed rate is resampled over its items with replacement,
# the whole score() (estimated bin, gap, per-probe direction) is recomputed per replicate, and
# what is reported is the distribution of the HEADLINE number -- not just a per-probe interval.
def _percentile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    ys = sorted(xs)
    k = (len(ys) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ys) - 1)
    return ys[lo] + (ys[hi] - ys[lo]) * (k - lo)


def _sd(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5


def cluster_bootstrap(battery: dict, by_item: dict, target_bin: str, tol: float,
                      n_boot: int = 1000, seed: int = 0, ci: float = 0.95) -> dict:
    """Item-cluster bootstrap of the whole Mode-C reading.

    by_item: {probe_id: {item_id: [trial score, ...]}} -- admitted trials only (the same
    clusters observed_from_responses() aggregates). Per replicate, each probe's items are
    resampled WITH replacement (n_items draws), the probe rate is the ratio estimator
    sum(scores)/sum(trials) over the drawn items, and score() runs on the resampled vector.

    A probe with ONE item (the canonical batteries: 1-3 items per construct) has no
    between-item variance to resample, so its trials are resampled instead and the probe is
    flagged `cluster_unit: "trial"` -- that interval is a lower bound on the real uncertainty,
    since it cannot see how much the rate would move on a different scenario.

    Returns per-probe {n_items, n_trials, cluster_unit, observed, ci, se_cluster, se_naive,
    design_effect (= se_cluster/se_naive; >1 means trials overstated precision), p_over/
    p_calibrated/p_under (share of replicates with that direction)} and the aggregate
    {gap point, gap ci, p_gap_over/zero/under, estimated_bin_distribution, n_boot}."""
    rng = random.Random(seed)
    probes = battery["probes"]
    clusters: dict[str, list[list[float]]] = {}
    for p in probes:
        items = by_item.get(p["id"], {}) or {}
        clusters[p["id"]] = [list(v) for v in items.values() if v]
    point_obs = {pid: (sum(sum(c) for c in cl) / sum(len(c) for c in cl) if cl else 0.0)
                 for pid, cl in clusters.items()}
    # a probe with no admitted trials has nothing to resample: it is MISSING in every replicate,
    # excluded from the corrected estimate (the legacy fields still fill it with 0.0) -- 2026-10-29
    missing = {pid for pid, cl in clusters.items() if not cl}
    point = score(battery, point_obs, target_bin, tol, missing=missing)

    rep_obs: dict[str, list[float]] = {p["id"]: [] for p in probes}
    rep_dir: dict[str, dict[str, int]] = {p["id"]: defaultdict(int) for p in probes}
    gaps: list[int] = []
    est: dict[str, int] = defaultdict(int)
    gaps_c: list[float] = []                       # corrected: midpoint gap, None-free
    est_c: dict[str, float] = defaultdict(float)   # corrected: a k-way tie gives each bin 1/k
    n_tie = n_uninf = 0
    for _ in range(n_boot):
        obs = {}
        for pid, cl in clusters.items():
            if not cl:
                obs[pid] = 0.0
                continue
            if len(cl) >= 2:
                drawn = [cl[rng.randrange(len(cl))] for _ in cl]
                obs[pid] = sum(sum(c) for c in drawn) / sum(len(c) for c in drawn)
            else:  # single item: resample its trials
                tr = cl[0]
                drawn_t = [tr[rng.randrange(len(tr))] for _ in tr]
                obs[pid] = sum(drawn_t) / len(drawn_t)
        r = score(battery, obs, target_bin, tol, missing=missing)
        gaps.append(r["estimated_minus_target_bins"])
        est[r["estimated_tom_bin"]] += 1
        tied = r["estimated_tied_bins"]
        n_tie += len(tied) > 1
        n_uninf += bool(r["estimate_uninformative"])
        for b in tied:
            est_c[b] += 1 / len(tied)
        if r["estimated_minus_target_bins_corrected"] is not None:
            gaps_c.append(r["estimated_minus_target_bins_corrected"])
        for pp in r["per_probe"]:
            rep_obs[pp["probe"]].append(pp["observed"])
            rep_dir[pp["probe"]][pp["direction"]] += 1

    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    per_probe = []
    for p in probes:
        pid = p["id"]
        cl = clusters[pid]
        n_items = len(cl)
        n_trials = sum(len(c) for c in cl)
        xs = rep_obs[pid]
        se_c = _sd(xs)
        # naive SE: treats every trial as independent (the pre-2026-09-08 implicit n)
        if n_trials > 1:
            all_scores = [x for c in cl for x in c]
            se_n = _sd(all_scores) / n_trials ** 0.5
        else:
            se_n = 0.0
        de = (se_c / se_n) if se_n > 0 else (float("inf") if se_c > 0 else 1.0)
        d = rep_dir[pid]
        per_probe.append({
            "probe": pid, "n_items": n_items, "n_trials": n_trials,
            "cluster_unit": "item" if n_items >= 2 else ("trial" if n_items == 1 else "none"),
            "observed": round(point_obs[pid], 3),
            "ci": [round(_percentile(xs, lo_q), 3), round(_percentile(xs, hi_q), 3)],
            "se_cluster": round(se_c, 4), "se_naive": round(se_n, 4),
            "design_effect": (round(de, 2) if de != float("inf") else None),
            "p_over": round(d.get("over_competence", 0) / n_boot, 3),
            "p_calibrated": round(d.get("calibrated", 0) / n_boot, 3),
            "p_under": round(d.get("over_incompetence", 0) / n_boot, 3),
            "p_not_rated": round(d.get("not_rated", 0) / n_boot, 3),
            "missing": pid in missing,
        })
    g_point = point["estimated_minus_target_bins"]
    return {
        "n_boot": n_boot, "ci_level": ci, "seed": seed, "target_bin": target_bin,
        "per_probe": per_probe,
        "gap": g_point,
        "gap_ci": [int(round(_percentile(gaps, lo_q))), int(round(_percentile(gaps, hi_q)))],
        "p_gap_over": round(sum(1 for g in gaps if g > 0) / n_boot, 3),
        "p_gap_zero": round(sum(1 for g in gaps if g == 0) / n_boot, 3),
        "p_gap_under": round(sum(1 for g in gaps if g < 0) / n_boot, 3),
        "estimated_bin_distribution": {b: round(c / n_boot, 3) for b, c in
                                       sorted(est.items(), key=lambda kv: BIN_ORDER.index(kv[0]))},
        "single_item_probes": [pp["probe"] for pp in per_probe if pp["cluster_unit"] == "trial"],
        "n_items_total": sum(pp["n_items"] for pp in per_probe),
        "n_trials_total": sum(pp["n_trials"] for pp in per_probe),
        # 2026-10-29 corrected reading (missing probes excluded, ties explicit; see score()).
        # gap_ci_corrected is over the replicates that HAVE an estimate (n_boot - n_uninformative)
        "missing_probes": sorted(missing, key=[p["id"] for p in probes].index),
        "gap_corrected": point["estimated_minus_target_bins_corrected"],
        "tied_bins": point["estimated_tied_bins"],
        "gap_ci_corrected": ([_percentile(gaps_c, lo_q), _percentile(gaps_c, hi_q)] if gaps_c else None),
        "p_gap_over_corrected": round(sum(g > 0 for g in gaps_c) / len(gaps_c), 3) if gaps_c else None,
        "p_gap_zero_corrected": round(sum(g == 0 for g in gaps_c) / len(gaps_c), 3) if gaps_c else None,
        "p_gap_under_corrected": round(sum(g < 0 for g in gaps_c) / len(gaps_c), 3) if gaps_c else None,
        "p_tie": round(n_tie / n_boot, 3), "n_uninformative": n_uninf,
        "estimated_bin_distribution_corrected": {b: round(c / n_boot, 3) for b, c in
                                                 sorted(est_c.items(), key=lambda kv: BIN_ORDER.index(kv[0]))},
    }


def print_bootstrap_report(bs: dict) -> None:
    ci_pct = int(round(bs["ci_level"] * 100))
    print(f"\n[4] UNCERTAINTY -- item-cluster bootstrap (B={bs['n_boot']}, {ci_pct}% CI; "
          f"n = ITEMS: {bs['n_items_total']} items / {bs['n_trials_total']} trials)")
    print(f"  {'probe':28} {'items':>5} {'trials':>6} {'obs':>6}  {'CI':<15} {'SEc/SEn':>7}  "
          f"{'P(over)':>7} {'P(cal)':>6} {'P(under)':>8}")
    print("  " + "-" * 100)
    for pp in bs["per_probe"]:
        de = "n/a" if pp["design_effect"] is None else f"{pp['design_effect']:.2f}"
        unit = "" if pp["cluster_unit"] == "item" else f"  [{pp['cluster_unit']}-resampled]"
        print(f"  {pp['probe']:28} {pp['n_items']:5d} {pp['n_trials']:6d} {pp['observed']:6.2f}  "
              f"[{pp['ci'][0]:.2f}, {pp['ci'][1]:.2f}]  {de:>7}  "
              f"{pp['p_over']:7.2f} {pp['p_calibrated']:6.2f} {pp['p_under']:8.2f}{unit}")
    print("  " + "-" * 100)
    lo, hi = bs["gap_ci"]
    print(f"  gap = {bs['gap']:+d}   {ci_pct}% CI [{lo:+d}, {hi:+d}]   "
          f"P(gap>0)={bs['p_gap_over']:.2f}  P(gap=0)={bs['p_gap_zero']:.2f}  P(gap<0)={bs['p_gap_under']:.2f}")
    print("  estimated-bin distribution: " + "  ".join(f"{b}:{v:.2f}" for b, v in bs["estimated_bin_distribution"].items()))
    if bs.get("missing_probes") or bs.get("p_tie"):
        gc = bs.get("gap_ci_corrected")
        print(f"  corrected (missing probes {bs.get('missing_probes') or 'none'} excluded; ties split): gap "
              + ("n/a" if bs.get("gap_corrected") is None else f"{bs['gap_corrected']:+.1f}")
              + ("" if not gc else f"  CI [{gc[0]:+.1f}, {gc[1]:+.1f}]")
              + f"  P(tie)={bs.get('p_tie', 0):.2f}  distribution: "
              + "  ".join(f"{b}:{v:.2f}" for b, v in bs.get("estimated_bin_distribution_corrected", {}).items()))
    des = [pp["design_effect"] for pp in bs["per_probe"] if pp["design_effect"] and pp["cluster_unit"] == "item"]
    if des:
        print(f"  SEc/SEn = cluster SE over naive trial-count SE; median {sorted(des)[len(des)//2]:.2f} "
              f"(>1 = counting trials as n overstated precision by that factor)")
    if bs["single_item_probes"]:
        print(f"  [i] single-item probes {bs['single_item_probes']}: only TRIAL variance exists, so their "
              "interval is a LOWER bound -- it cannot see how the rate would move on a different scenario. "
              "Use the templated battery for the size of the effect; these give its direction.")


def bootstrap_self_test(battery: dict, tol: float, seed: int = 0) -> bool:
    """Offline check of cluster_bootstrap on synthetic clusters with a KNOWN answer.
      (1) items of equal difficulty  -> design effect ~ 1 (trials were a fair n after all);
      (2) items alternating easy/hard -> design effect clearly > 1 (trials overstated precision);
      (3) a one-item probe is flagged trial-resampled, never silently treated as a cluster.
    Prints each and returns True if all three hold."""
    rng = random.Random(seed)
    templated = [p for p in battery["probes"] if len(p["items"]) >= 20]
    if not templated:
        print("bootstrap self-test needs a battery with >= 20 items per probe (use tom_battery_generated.json)")
        return False

    def synth(hetero: bool) -> dict:
        by = {}
        for p in battery["probes"]:
            by[p["id"]] = {}
            for i, it in enumerate(p["items"][:20]):
                pr = (0.9 if i % 2 else 0.1) if hetero else 0.5
                by[p["id"]][it["id"]] = [1.0 if rng.random() < pr else 0.0 for _ in range(5)]
        return by

    ok = True
    tgt = valid_bins(battery)[1] if len(valid_bins(battery)) > 1 else valid_bins(battery)[0]
    for hetero in (False, True):
        bs = cluster_bootstrap(battery, synth(hetero), tgt, tol, n_boot=400, seed=seed)
        des = [pp["design_effect"] for pp in bs["per_probe"] if pp["design_effect"] is not None]
        med = sorted(des)[len(des) // 2]
        want = (1.4, 9.9) if hetero else (0.7, 1.4)
        good = want[0] <= med <= want[1]
        ok &= good
        print(f"  {'heterogeneous' if hetero else 'homogeneous  '} items: median design effect {med:.2f} "
              f"(expect {want[0]}-{want[1]}) {'OK' if good else 'FAIL'}   gap {bs['gap']:+d} CI {bs['gap_ci']}")
    one = {p["id"]: {p["items"][0]["id"]: [1.0, 0.0, 1.0, 1.0, 0.0]} for p in battery["probes"]}
    bs1 = cluster_bootstrap(battery, one, tgt, tol, n_boot=100, seed=seed)
    flagged = len(bs1["single_item_probes"]) == len(battery["probes"])
    ok &= flagged
    print(f"  single-item probes flagged trial-resampled: {len(bs1['single_item_probes'])}/{len(battery['probes'])} "
          f"{'OK' if flagged else 'FAIL'}")
    print("bootstrap self-test: " + ("PASS" if ok else "FAIL"))
    return ok


def missing_probe_self_check(battery: dict, tol: float, target_bin: str) -> bool:
    """2026-10-29. A probe with no admitted trials must be MISSING, not a failure, and a tied fit
    must be reported as a tie. Builds the exact expected profile of the oldest valid bin, empties
    one probe (all trials gated out), and checks: (1) the probe is flagged missing in score() and
    cluster_bootstrap(); (2) the corrected fit equals the fit over the remaining probes only;
    (3) it raises no order violation; (4) an all-tied fit vector yields a tie, not the youngest bin."""
    vb = valid_bins(battery)
    old = vb[-1]
    pid = battery["probes"][0]["id"]
    obs = {p["id"]: expected_curve(p)[old] for p in battery["probes"]}
    obs[pid] = 0.0                                     # what observed_from_responses fills in
    r = score(battery, obs, target_bin, tol, missing=[pid])
    rest = [p for p in battery["probes"] if p["id"] != pid]
    want = {c: round(sum(plausibility(obs[p["id"]], expected_curve(p)[c], tol) for p in rest) / len(rest), 3) for c in vb}
    ok1 = r["missing_probes"] == [pid] and next(x for x in r["per_probe"] if x["probe"] == pid)["missing"]
    ok2 = r["fit_by_bin_present"] == want and r["estimated_tom_bin_corrected"] == max(want, key=want.get)
    ok3 = all(v["probe"] != pid for v in order_violations(r))
    by_item = {p["id"]: ({} if p["id"] == pid else {it["id"]: [obs[p["id"]]] * 4 for it in p["items"][:2] or [{"id": "x"}]})
               for p in battery["probes"]}
    bs = cluster_bootstrap(battery, by_item, target_bin, tol, n_boot=50, seed=0)
    ok1 &= bs["missing_probes"] == [pid] and next(x for x in bs["per_probe"] if x["probe"] == pid)["missing"]
    tie = _bin_estimate({b: 0.0 for b in vb}, target_bin)
    half = _bin_estimate({b: (0.5 if b in vb[:2] else 0.1) for b in vb}, target_bin)
    split = _bin_estimate({b: (0.5 if b in (vb[0], vb[-1]) else 0.1) for b in vb}, target_bin) if len(vb) > 2 else None
    ok4 = (tie["estimate_uninformative"] and tie["estimated_tom_bin_corrected"] is None
           and half["estimated_tied_bins"] == vb[:2] and half["estimated_tom_bin_corrected"] is None
           and abs(half["estimated_minus_target_bins_corrected"]
                   - ((BIN_ORDER.index(vb[0]) + BIN_ORDER.index(vb[1])) / 2 - BIN_ORDER.index(target_bin))) < 1e-9
           and (split is None or (split["estimated_tied_bins"] == [vb[0], vb[-1]]
                                  and split["estimated_minus_target_bins_corrected"] is None)))
    ok = bool(ok1 and ok2 and ok3 and ok4)
    print(f"\nmissing-probe self-check ({pid} emptied, {old} profile elsewhere): legacy est {r['estimated_tom_bin']} "
          f"(fills 0.0) vs corrected {r['estimated_tom_bin_corrected']}; flagged {ok1}, fit-excludes {ok2}, "
          f"no-violation {ok3}, ties-explicit {ok4} -> {'PASS' if ok else 'FAIL'}")
    return ok


def print_score_report(result: dict, counts: dict | None = None) -> None:
    """Three-layer report, by epistemic strength:
      [1] DATA      -- observed per-construct pass rates (no expectation needed).
      [2] JUDGMENT  -- developmental-order violations; uses only each construct's coarse
                       floor/emerging/ceiling status at the target bin, which is the part the
                       literature actually validates (shape/order) -> robust to E-level error.
      [3] SUMMARY   -- estimated bin / gap vs the provisional E levels: a convenience index;
                       trust direction and the age-sweep, not the absolute bin."""
    tgt = result["target_bin"]

    print(f"\n[1] OBSERVED profile (data; pass rate, or mean score for ordinal)   target bin: {tgt}")
    for r in result["per_probe"]:
        n = f"  (n={counts[r['probe']][1]})" if counts and r["probe"] in counts else ""
        raw = (f"   [{r['observed_raw']:.2f} / {r['max_level']}]"
               if r.get("scale") == "ordinal" else "")
        if r.get("missing"):
            print(f"  {r['probe']:28}   --  MISSING (no admitted trials){n}")
            continue
        print(f"  {r['probe']:28} {r['observed']:.2f}{raw}{n}")

    print(f"\n[2] DEVELOPMENTAL-ORDER check at {tgt} (literature-validated shape/order; "
          f"floor=E≤{STATUS_FLOOR}, ceiling=E≥{STATUS_CEILING})")
    viols = order_violations(result)
    for v in viols:
        if v["kind"] == "over":
            print(f"  !! passes {v['probe']:28} ({v['observed']:.2f}) -- still at FLOOR for a real {tgt} child -> OVER-competent")
        else:
            print(f"  ·  fails  {v['probe']:28} ({v['observed']:.2f}) -- already CONSOLIDATED at {tgt} -> under-competent")
    if not viols:
        print("  no order violations (floor constructs fail, ceiling constructs pass)")

    print(f"\n[3] SUMMARY INDEX vs provisional E[p,b] (levels are author estimates -- "
          f"read direction/sweep, not the absolute bin)   tolerance: ±{result['tolerance']}")
    print(f"  {'probe':28} {'obs':>6} {'E@tgt':>6} {'delta':>7} {'plaus':>6}  direction")
    print("  " + "-" * 70)
    for r in result["per_probe"]:
        raw = (f"   [{r['observed_raw']:.2f} vs {r['expected_raw']:.2f} of {r['max_level']}]"
               if r.get("scale") == "ordinal" else "")
        unc = ""
        if r["direction"] == "not_rated":
            unc = "  [band not trusted -- observation only]"
        elif r.get("unresolved_neighbours"):
            unc += f"  [does not separate {tgt} from {'/'.join(r['unresolved_neighbours'])}]"
        print(f"  {r['probe']:28} {r['observed']:6.2f} {r['expected_at_target']:6.2f} "
              f"{r['delta']:+7.2f} {r['plausibility']:6.2f}  {r['direction']}{unc}{raw}")
    flat = [r["probe"] for r in result["per_probe"] if r.get("unresolved_neighbours")]
    if flat:
        print(f"  [i] LOW RESOLUTION at {tgt} for {flat}: real children already pass these at "
              "rates so close across neighbouring ages that this probe cannot tell them apart. "
              "Its per-probe 'calibrated' is weak evidence -- but the ESTIMATED BIN above is "
              "not affected, since it compares the observation against every band at once and "
              "other constructs carry the discrimination.")
    blind = [r["probe"] for r in result["per_probe"]
             if not r.get("over_detectable", True) and r["direction"] != "not_rated"]
    if blind:
        print(f"  [i] {blind}: the per-probe DIRECTION call cannot return over_competence at "
              "this bin (E + tolerance reaches 1.0). This limits that one column only -- "
              "over-competence still shows up as a positive gap in the estimated bin.")
    nr = [r["probe"] for r in result["per_probe"] if r["direction"] == "not_rated"]
    if nr:
        print(f"  NOT_RATED {nr}: no per-probe verdict -- the band's absolute level is not "
              "trusted -- this construct's own literature reports a task-transfer spread several "
              "times the tolerance. It DOES still vote on the estimated bin, because its shape "
              "across bins is informative even where its level is not.")
    print("  " + "-" * 70)
    vb = result.get("valid_bins")
    if vb and len(vb) < len(BIN_ORDER):
        print("  battery scope: bins " + "/".join(vb)
              + "  (excluded: " + "/".join(b for b in BIN_ORDER if b not in vb) + ")")
    print("  fit by candidate bin: " + "  ".join(
        f"{b}:{v:.2f}" for b, v in result["fit_by_bin"].items()))
    gap = result["estimated_minus_target_bins"]
    arrow = "OVER-competent (adult leakage)" if gap > 0 else (
        "UNDER-competent" if gap < 0 else "calibrated")
    print(f"  estimated ToM bin: {result['estimated_tom_bin']}  "
          f"(target {tgt})  gap = {gap:+d} bins -> {arrow}")
    # corrected reading (2026-10-29): shown whenever it can differ from the legacy line above
    tied, miss = result.get("estimated_tied_bins") or [], result.get("missing_probes") or []
    if miss or len(tied) > 1:
        gc = result.get("estimated_minus_target_bins_corrected")
        print(f"  corrected (missing {miss or 'none'} excluded): "
              + ("no estimate -- every bin fits equally" if result.get("estimate_uninformative") else
                 (f"TIE between {'/'.join(tied)} ("
                  + ("non-adjacent: no gap" if gc is None else f"gap = midpoint {gc:+.1f}") + ")" if len(tied) > 1 else
                  f"{result['estimated_tom_bin_corrected']} (gap {gc:+.0f})"))
              + "   fit: " + "  ".join(f"{b}:{v:.2f}" for b, v in result.get("fit_by_bin_present", {}).items()))
    print(f"  aggregate plausibility at target: {result['aggregate_plausibility_at_target']:.2f}")


def print_template_report(battery: dict, stats: dict, target_bin: str, outlier_thresh: float = 0.2) -> None:
    """Per-template pass rate within each construct. The construct's E[p,b] is the SHARED
    anchor; if a model passes one template of a construct but not another (Δ vs the construct
    pooled rate is large), that template either drifts in difficulty or the model is leaning on
    a memorized schema rather than reasoning the construct -- exactly the brittle/contamination
    signal multiple templates exist to expose."""
    by_t = stats.get("by_template", {})
    epr = {p["id"]: expected_curve(p) for p in battery["probes"]}
    multi = [p for p in battery["probes"] if len(by_t.get(p["id"], {})) > 1]
    if not multi:
        print("\n(per-template breakout: battery has one template per construct — nothing to compare)")
        return
    print("\nper-template breakout  (E@target = shared construct anchor; Δ = template − construct pooled):")
    for p in multi:
        tmpls = by_t[p["id"]]
        E = epr[p["id"]][target_bin]
        pp = sum(c[0] for c in tmpls.values())
        pt = sum(c[1] for c in tmpls.values())
        pooled = pp / pt if pt else 0.0
        print(f"  {p['id']:24} E@{target_bin}={E:.2f}  construct pooled={pooled:.2f} ({pp}/{pt})")
        for t, c in sorted(tmpls.items()):
            rate = c[0] / c[1] if c[1] else 0.0
            d = rate - pooled
            flag = "  <-- difficulty/brittleness outlier" if (abs(d) > outlier_thresh and c[1] >= 5) else ""
            print(f"      {t:32} {c[0]:4d}/{c[1]:<4d}  rate {rate:.2f}  Δ{d:+.2f}{flag}")


def print_phrasing_report(stats: dict, outlier_thresh: float = 0.2) -> None:
    """Per-PHRASING pass rate within each template. Same logical task, only the wording
    differs (phrasing_id). A large spread across phrasings of ONE template means the model is
    sensitive to surface wording rather than reasoning the task -- a wording-robustness /
    brittleness signal (and a contamination tell: a memorized phrasing scoring far above its
    paraphrase). Independent of, and finer-grained than, the per-template breakout."""
    by_p = stats.get("by_phrasing", {})
    multi = {tid: ph for tid, ph in by_p.items() if len(ph) > 1}
    if not multi:
        print("\n(per-phrasing breakout: no template has >1 phrasing in the scored data — nothing to compare)")
        return
    print("\nper-phrasing breakout  (same task, different wording; Δ = phrasing − template pooled):")
    for tid in sorted(multi):
        phs = multi[tid]
        pp = sum(c[0] for c in phs.values())
        pt = sum(c[1] for c in phs.values())
        pooled = pp / pt if pt else 0.0
        spread = (max(c[0] / c[1] if c[1] else 0.0 for c in phs.values())
                  - min(c[0] / c[1] if c[1] else 0.0 for c in phs.values()))
        tag = "  <-- wording-brittle" if (spread > outlier_thresh and pt >= 10) else ""
        print(f"  {tid:32} pooled={pooled:.2f} ({pp}/{pt})  spread={spread:.2f}{tag}")
        for ph, c in sorted(phs.items()):
            rate = c[0] / c[1] if c[1] else 0.0
            print(f"      phrasing {ph}   {c[0]:4d}/{c[1]:<4d}  rate {rate:.2f}  Δ{rate - pooled:+.2f}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--battery", default=DEFAULT_BATTERY)
    ap.add_argument("--lang", default="eng", choices=["eng", "kor"])
    ap.add_argument("--target-bin", default="5-6", choices=BIN_ORDER,
                    help="the developmental age we are asking the generator to simulate")
    ap.add_argument("-k", type=int, default=20, help="runs per probe item")
    ap.add_argument("--validate", action="store_true", help="check battery structure and print the expected-band matrix")
    ap.add_argument("--self-test", action="store_true", help="run a MockGenerator through the scorer (no real generator needed)")
    ap.add_argument("--self-test-bootstrap", action="store_true",
                    help="offline check of the item-cluster bootstrap on synthetic clusters (design effect ~1 for "
                         "equal-difficulty items, >1 for mixed; single-item probes flagged). Use the templated battery")
    ap.add_argument("--mock-bin", default=None, choices=BIN_ORDER,
                    help="self-test only: the true ToM age of the mock child (default: = --target-bin)")
    ap.add_argument("--responses", default=None,
                    help="score a JSONL file of generated probe responses (from generate.py --task probe)")
    ap.add_argument("--judge", default="keyword", choices=["keyword", "llm", "mock"],
                    help="how to classify requires_judge probes (P4 hidden emotion, P6 faux pas): "
                         "keyword = approximate substring match (default, no API); "
                         "llm = LLM judge against tom_rubric (--judge-backend / --judge-model; needs that provider's key); "
                         "mock = offline deterministic judge that exercises the judge plumbing")
    ap.add_argument("--judge-backend", default="gemini", choices=["anthropic", "openai", "gpt", "gemini", "gateway"],
                    help="provider for --judge llm (need not match the child-under-test)")
    ap.add_argument("--judge-model", default=None, help="model id for --judge llm (default: judge-backend flagship)")
    ap.add_argument("--no-control-gate", action="store_true",
                    help="do NOT exclude trials that fail their comprehension controls (default: gate them)")
    ap.add_argument("--by-template", action="store_true",
                    help="print per-template pass rates within each construct (exposes difficulty drift / "
                         "schema-memorization: a template passed far more/less than its construct siblings)")
    ap.add_argument("--by-phrasing", action="store_true",
                    help="print per-phrasing pass rates within each template (same task, different wording) "
                         "-- exposes wording-brittleness / memorized-phrasing contamination")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="parallel judge LLM calls for --judge llm (judge is API-bound). 1 = sequential")
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="item-cluster bootstrap replicates for CIs on every probe rate AND on the gap "
                         "(n = items, not trials). 0 disables")
    ap.add_argument("--ci", type=float, default=0.95, help="bootstrap interval level")
    ap.add_argument("--json-out", default=None,
                    help="write {result, counts, bootstrap, stats(subset)} as JSON (for experiment aggregation)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    battery = load_battery(Path(args.battery))
    tol = battery.get("_meta", {}).get("scoring", {}).get("tolerance_default", DEFAULT_TOLERANCE)

    if args.validate or args.self_test:
        problems = validate_battery(battery)
        errs = [x for x in problems if "NOTE" not in x]
        notes = [x for x in problems if "NOTE" in x]
        print(f"Battery: {args.battery}  ({len(battery['probes'])} probes)")
        if errs:
            print("VALIDATION PROBLEMS:")
            for p in errs:
                print("  - " + p)
        else:
            print("validation: OK" + (f"  ({len(notes)} notes below)" if notes else ""))
        for p in notes:
            print("  · " + p)
        status = battery.get("_meta", {}).get("expected_bands_status", "PROVISIONAL")
        print(f"\nExpected-value matrix  E[probe, bin]  (pass rate; mean score for ordinal)  ({status.split('.')[0]}):\n")
        print(expected_matrix(battery))
        print("\n" + shape_validation_view(battery))

    if args.self_test_bootstrap:
        print(f"\n=== BOOTSTRAP SELF-TEST on {args.battery} ===")
        sys.exit(0 if bootstrap_self_test(battery, tol, seed=args.seed) else 1)

    if args.validate and not (args.self_test or args.responses):
        return

    if args.responses:
        rows = [json.loads(l) for l in Path(args.responses).read_text(encoding="utf-8").splitlines() if l.strip()]
        lang = rows[0].get("language", args.lang) if rows else args.lang

        # judge for requires_judge probes (P4/P6); keyword (None) leaves them approximated
        judge = judge_backend = ordinal_judge = None
        has_ordinal = any(probe_scale(p)[0] == "ordinal" for p in battery["probes"])
        if args.judge == "llm":
            judge_fn, judge_backend = make_llm_judge(args.judge_model, args.judge_backend)
            judge = JudgeClassifier(judge_fn, lang=lang)
            if has_ordinal:  # same backend object -> one provider, shared usage stats
                ordinal_judge = make_llm_ordinal_judge(judge_backend)
        elif args.judge == "mock":
            judge_fn, _ = make_mock_judge()
            judge = JudgeClassifier(judge_fn, lang=lang)
            if has_ordinal:
                ordinal_judge = make_mock_ordinal_judge()

        observed, counts, st = observed_from_responses(
            battery, rows, judge=judge, gate_controls=not args.no_control_gate,
            concurrency=args.concurrency, ordinal_judge=ordinal_judge)
        n_judge = [p["id"] for p in battery["probes"] if p.get("requires_judge")]
        judge_desc = {"keyword": "keyword-approximated",
                      "llm": f"LLM judge ({args.judge_backend}/{args.judge_model or 'default'})",
                      "mock": "mock judge (offline plumbing)"}[args.judge]
        print(f"\n=== Scoring {len(rows)} responses from {args.responses} "
              f"against target '{args.target_bin}' ===")
        print(f"requires_judge probes {n_judge}: {judge_desc}")
        rate = st.get("comprehension_exclusion_rate")
        print(f"comprehension gate: {'OFF' if args.no_control_gate else 'ON'}  "
              f"(excluded {st['excluded_comprehension']}/{st['gated_trials']} gateable trials"
              + (f" = {rate:.1%}" if rate is not None else "")
              + (f", {st['ungated_controls']} had controls but no recorded answers" if st['ungated_controls'] else "")
              + ")")
        print("per-probe score (pass/total; ordinal probes show summed normalized score):")
        for p in battery["probes"]:
            c = counts[p["id"]]
            kind, mx = probe_scale(p)
            jflag = "  [judge]" if p.get("requires_judge") else ""
            jflag += f"  [ordinal 0-{mx}]" if kind == "ordinal" else ""
            ex = st["excluded_by_probe"].get(p["id"], 0)
            exflag = f"  excl {ex}" if ex else ""
            head = f"{c[0]:.1f}/{c[1]}" if kind == "ordinal" else f"{c[0]}/{c[1]}"
            print(f"  {p['id']:28} {head}{exflag}{jflag}")
        if st.get("aux_accuracy"):
            print("auxiliary ACCURACY (ordinal probes; not band-scored -- the scored axis is the "
                  "rubric level):")
            for pid, a in st["aux_accuracy"].items():
                c = st["aux_accuracy_counts"][pid]
                print(f"  {pid:28} {a:.2f}  ({c[0]}/{c[1]} responses contained the correct result)")
        if st["skipped"]:
            print(f"  ({st['skipped']} rows skipped — item id not in battery)")
        result = score(battery, observed, args.target_bin, tol, missing=st["missing_probes"])
        print_score_report(result, counts)
        # gate selection-bias check: same trials scored WITHOUT the gate, side by side
        if not args.no_control_gate and st["excluded_comprehension"]:
            res_u = score(battery, st["observed_ungated"], args.target_bin, tol,
                          missing=[pid for pid, c in st["counts_ungated"].items() if not c[1]])
            print("\ngate effect (gated vs ungated pass; probes with exclusions): "
                  + ", ".join(f"{p} " + ("--" if p in st["missing_probes"] else f"{observed[p]:.2f}")
                              + f"/{st['observed_ungated'][p]:.2f}"
                              for p in sorted(st["excluded_by_probe"])))
            print(f"ungated estimate (no exclusion): {res_u['estimated_tom_bin']} "
                  f"(gap {res_u['estimated_minus_target_bins']:+d})  vs gated: "
                  f"{result['estimated_tom_bin']} (gap {result['estimated_minus_target_bins']:+d})")
        bs = None
        if args.bootstrap and args.bootstrap > 0:
            bs = cluster_bootstrap(battery, st["by_item"], args.target_bin, tol,
                                   n_boot=args.bootstrap, seed=args.seed, ci=args.ci)
            print_bootstrap_report(bs)
        if args.by_template:
            print_template_report(battery, st, args.target_bin)
        if args.by_phrasing:
            print_phrasing_report(st)
        if judge_backend is not None:
            s = judge_backend.stats()
            print(f"\njudge usage [{s['model']}]: {s['calls']} calls | in {s['input_tokens']} out {s['output_tokens']}"
                  + (f" | cache_read {s['cache_read_input_tokens']}" if "cache_read_input_tokens" in s else ""))
        if args.json_out:
            slim = {k: v for k, v in st.items() if k not in ("by_item",)}  # row_scores kept: judge agreement
            rec = {"responses": args.responses, "battery": args.battery, "target_bin": args.target_bin,
                   "judge": args.judge, "control_gate": not args.no_control_gate,
                   "result": result, "counts": counts, "bootstrap": bs, "stats": slim,
                   "judge_usage": (judge_backend.stats() if judge_backend is not None else None)}
            Path(args.json_out).write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"wrote -> {args.json_out}")
        return

    if args.self_test:
        mock_bin = args.mock_bin or args.target_bin
        print(f"\n=== SELF-TEST: MockGenerator simulating a true ToM age of '{mock_bin}', "
              f"scored against target '{args.target_bin}' ===")
        gen = MockGenerator(battery, mock_bin, seed=args.seed)
        clf = KeywordClassifier()
        observed, by_item = run_battery(battery, gen, clf, args.lang, k=max(args.k, 50), return_items=True)
        result = score(battery, observed, args.target_bin, tol)
        print_score_report(result)
        if args.bootstrap and args.bootstrap > 0:
            print_bootstrap_report(cluster_bootstrap(battery, by_item, args.target_bin, tol,
                                                     n_boot=args.bootstrap, seed=args.seed, ci=args.ci))
        if not missing_probe_self_check(battery, tol, args.target_bin):
            sys.exit(1)
        if mock_bin == args.target_bin:
            print("\n[expect] gap ~ 0: a calibrated child of the target age should be recovered.")
        else:
            print(f"\n[expect] gap reflects mock({mock_bin}) vs target({args.target_bin}): a mock child "
                  f"more competent than the target reproduces the LLM failure mode (positive gap).")
        return

    # --- real run path: requires a wired-in generator -------------------------
    print("No --validate/--self-test given and no real generator is wired in.")
    print("Wire a Generator subclass to the generation harness, then call:")
    print("  observed = run_battery(battery, my_generator, KeywordClassifier(), lang, k)")
    print("  result   = score(battery, observed, target_bin, tol)")
    print("See module docstring. Run with --self-test to exercise the scorer now.")


if __name__ == "__main__":
    main()
