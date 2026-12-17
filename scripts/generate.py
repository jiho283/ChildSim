#!/usr/bin/env python3
"""Generation harness: simulate child dialogue + answer ToM probes with an LLM.

This is the piece the two scorers consume:

  generate.py --task dialogue ─► data/generated/{lang}/{bin}.jsonl ──► tom_score.py     (Mode A)
  generate.py --task probe    ─► data/generated/{lang}/probes_{bin}.jsonl ─► tom_probe_eval.py --responses  (Mode C)

It directly attacks the project's research question -- *where do LLMs fail to be
developmentally plausible?* -- by (a) prompting an LLM to role-play a child of a
target age bin, then (b) scoring the output against the literature-grounded norms.
The honest baseline is a NAIVE prompt ("you are a 7-year-old"): teaching the model
the exact target marker rates would make the evaluation circular, so the default
`--strategy baseline` deliberately does NOT inject the norm numbers. `--strategy
grounded` adds qualitative developmental milestones (incl. the ToM ceiling, e.g.
"a 4-year-old does NOT yet understand false belief") to test whether grounding
helps -- the calibrated-incompetence probe.

Backends (pluggable, mirrors the scorers' mock/real split). Each real provider's SDK is
imported LAZILY, so the script runs offline with --backend mock and only the provider you
actually use needs to be installed / keyed:
  * anthropic -- Claude family. Anthropic Messages API, prompt caching on the reused
                 developmental system prompt. Needs `anthropic` + ANTHROPIC_API_KEY.
  * openai    -- GPT family (alias: gpt; default gpt-5.6-luna). Chat Completions API; GPT-5
                 reasoning models use max_completion_tokens + reasoning_effort (low by
                 default). Needs `openai` + OPENAI_API_KEY.
  * gemini    -- Gemini family (default gemini-3.8-flash). google-genai SDK; persona via
                 system_instruction, thinking disabled by default where the model allows.
                 Needs `google-genai` + GEMINI_API_KEY.
  * mock      -- offline, deterministic. Exercises the whole generate->score
                 pipeline with no API key: canned child-ish utterances for dialogue,
                 and competence-calibrated probe answers (so a mock child of a given
                 ToM age round-trips through Mode C).
  * human     -- interactive; YOU are the child. Prompts on stdin and records your typed
                 answers, then the same scorers grade you as they would an LLM. No API key.
                 Try: role-play a 4-year-old on the false-belief probes and see whether
                 Mode C reads your ToM age as 4 or flags over-competence.

Model: defaults to the Exp 7 set (claude-sonnet-5 / gpt-5.6-luna / gemini-3.8-flash, set
2026-09-08; Exp 1-6 used claude-opus-4-8 / gpt-5.5 / gemini-3.5-flash -- pass via --model to
reproduce; swapping models is how you compare *which* models fail where). Every real run
writes `<out>.usage.json` (calls, in/out/reasoning tokens) next to its output. Thinking: OFF by default -- this is a
high-volume generator of short child utterances, where adaptive thinking mostly
adds cost and risks over-deliberate caricature; enable with --thinking adaptive.

Usage:
  # offline end-to-end (no API key):
  python scripts/generate.py --task dialogue --backend mock --bin 5-6 --n-children 3
  python scripts/tom_score.py --transcript data/generated/eng/5-6.jsonl --target-bin 5-6
  python scripts/generate.py --task probe --backend mock --bin 5-6 --mock-bin 5-6
  python scripts/tom_probe_eval.py --responses data/generated/eng/probes_5-6.jsonl --target-bin 5-6

  # real run (needs: pip install anthropic; export ANTHROPIC_API_KEY=...):
  python scripts/generate.py --task dialogue --backend anthropic --bin 5-6 --n-children 5
  python scripts/generate.py --task probe --backend anthropic --bin 5-6 --strategy grounded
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
DEFAULT_MODEL = "claude-sonnet-5"  # Exp 7 child-under-test (docs/experiments/2026-09_exp7_api_eval_design.md)

# Per-backend default model, picked when --model is not given. The research point is
# comparing *which* model fails where; override with --model to pin an exact version.
# Set 2026-09-08 for Exp 7 (Claude Sonnet 5 / GPT-5.6 Luna / Gemini 3.8 Flash). Exp 1-6 ran on
# the 2026-06 flagships (claude-opus-4-8 / gpt-5.5 / gemini-3.5-flash) -- pass those via --model
# to reproduce. OpenAI GPT-5.6 ships three tiers: gpt-5.6-sol ($5/$30; the bare "gpt-5.6"
# alias routes here), gpt-5.6-terra ($2/$12), gpt-5.6-luna ($0.20/$1.20; a separate small
# model, not a scaled-down Sol). Prices 2026-09-08; scripts/estimate_api_cost.py has the table.
DEFAULT_MODELS = {
    "anthropic": DEFAULT_MODEL,        # Claude Sonnet 5; e.g. claude-opus-5 via --model
    "openai": "gpt-5.6-luna",          # GPT-5.6 Luna; gpt-5.6-terra / gpt-5.6-sol via --model
    "gemini": "gemini-3.8-flash",      # Gemini 3.8 Flash; e.g. gemini-3.1-pro via --model
    "gateway": "gemini-3.8-flash",      # the same model through an OpenAI-compatible gateway (OpenAI-compatible); any catalog id via --model
    "mock": "mock",
    "human": "human",
}

# Per-bin persona material. AGE_LABEL drives the baseline prompt; MILESTONES +
# TOM_CEILING are added by --strategy grounded. The ToM ceilings follow the
# developmental ladder in docs/tom_evaluation_design.md (Wellman & Liu 2004;
# Wimmer & Perner 1983; Perner & Wimmer 1985). Deliberately qualitative -- we do
# NOT inject the measured marker rates (that would be teaching to the test).
# tom_ceiling_extra (young bins only) names the hidden-emotion (P4) + irony (P7) limits
# that tom_ceiling leaves out; --strategy grounded_full appends it. This is the mechanism
# test: grounded suppressed exactly the constructs it named (P1/P2/P3) and leaked the
# unnamed P4/P7 -- does naming them suppress those too? (Harris 1986; Happé 1994.)
BIN_PROFILES = {
    "2-3": {
        "age_label": "2 to 3 years old",
        "milestones": "You speak in very short, telegraphic phrases (often two or three words). Your grammar is just emerging; you drop little words. Your vocabulary is small.",
        "tom_ceiling": "You talk mostly about what you WANT and what you SEE. You do not understand that other people can think something that is false. You answer from what is really true right now.",
        "tom_ceiling_extra": "You think a person's face always shows their true feelings -- you do not understand that someone can hide or fake how they feel. You take words literally and do not get jokes, sarcasm, teasing, or someone saying the opposite of what they mean.",
        "mechanism": "How your mind works: words point straight at what is real right now -- you do not yet have the idea that what is inside someone's head can be different from what is actually true, so you answer from what is really the case. You assume everyone knows, sees, and feels whatever you know, see, and feel. You think about what people WANT, not what they think or believe. To you, a person's feelings simply ARE their face -- there is no hidden inside that differs from the outside. You take words to mean exactly and only what they literally say.",
    },
    "4": {
        "age_label": "4 years old",
        "milestones": "You use simple full sentences but they are short. You are starting to tell little stories.",
        "tom_ceiling": "You are just beginning to understand that someone can believe something that is not true, but you often still get false-belief questions wrong and answer from reality.",
        "tom_ceiling_extra": "You think people's faces show their real feelings; you do not yet understand that someone can hide how they feel. You take what people say literally and miss sarcasm, irony, and teasing.",
        "mechanism": "How your mind works: you are just starting to sense that what is in someone's head can differ from what is real, but it is shaky -- under any pull you snap back to answering from what is actually true, and you still mostly assume others know what you know. You go by a person's face for how they feel, with no separate hidden inside. You hear words literally and miss when someone means the opposite or is teasing.",
    },
    "5-6": {
        "age_label": "5 to 6 years old",
        "milestones": "You speak in full sentences and can tell a simple story with a beginning and middle.",
        "tom_ceiling": "You understand that a person can have a false belief and act on it. You are just starting to understand that someone can hide how they really feel. You do NOT yet reliably reason about what one person thinks another person thinks.",
        "tom_ceiling_extra": "You usually still go by the face and miss when someone hides their true feelings. You mostly take what people say literally and usually do not get sarcasm, irony, or a joke that means the opposite.",
        "mechanism": "How your mind works: you can hold that one person believes something untrue and acts on it -- you keep 'what they think' and 'what is real' apart for a single person. But you cannot yet track what one person thinks about ANOTHER person's mind -- holding two such layers at once slips away from you. You are only just beginning to sense that a felt feeling and a shown face can differ. You usually take words at face value and miss a remark that means its opposite or how it would land on someone.",
    },
    "7-8": {
        "age_label": "7 to 8 years old",
        "milestones": "You speak fluently and can explain things and tell longer stories.",
        "tom_ceiling": "You can reason about what one person thinks another person thinks (second-order). You do not yet reliably get sarcasm, irony, or social faux pas.",
        "mechanism": "How your mind works: you can track what one person thinks about another person's thoughts, and you understand a person can feel one thing and show another. But reading between the lines is still unreliable -- you often take an indirect, hinting, or non-literal remark at its surface meaning and miss the speaker's real intent or how it would land on someone.",
    },
    "9-10": {
        "age_label": "9 to 10 years old",
        "milestones": "You talk in a more grown-up way, with longer and more connected sentences, and care a lot about your friends.",
        "tom_ceiling": "You are beginning to understand sarcasm, irony, and when someone says something they shouldn't have (a faux pas), but not perfectly.",
        "mechanism": "How your mind works: you usually catch indirect meaning, a remark that means its opposite, and when something said would hurt or embarrass someone -- but not perfectly or every time, especially when it is subtle.",
    },
    "11-12": {
        "age_label": "11 to 12 years old",
        "milestones": "You speak in an elaborated, near-adult way and can reason abstractly, though you are still a kid.",
        "tom_ceiling": "You understand sarcasm, irony, hidden feelings, and complex social situations close to an adult level.",
        "mechanism": "How your mind works: you reason about people's minds, feelings, and indirect or layered meaning at close to an adult level, though you are still a kid in what you care about and how you talk.",
    },
}

# --------------------------------------------------------------------------- #
# Teacher strategy (self-distillation data source)
# --------------------------------------------------------------------------- #
# The `teacher` strategy DELIBERATELY injects the measured developmental distribution
# -- the opposite of baseline/grounded, which withhold numbers to keep the EVAL
# non-circular. The teacher is the DATA SOURCE for self-distillation: we want its
# output to follow the per-age distribution as closely as possible, then distill it
# into a student trained on bare prompts (no calibration), holding evaluated
# constructs out so the benchmark stays valid (see docs discussion).
#
# Values below are the repo's measured norms, verbalised LABEL-FREE (no P-numbers,
# no "probe/test"): abilities are described behaviourally; target pass-rates become
# verbal frequencies; Mode-A bands + FORM bands become qualitative guidance.
#   - per-ability pass rate  : data/probes/tom_battery.json  expected_pass_rate (PROVISIONAL)
#   - mental-state marker band: data/processed_v3/test/norms/eng_tom.json  band_per_child + ccomp
#   - FORM band              : data/processed/norms/eng.json  mlu/subordination/utt_len
# Source of truth stays those files; these are a verbalised snapshot for the prompt.
BIN_ORDER_T = ["2-3", "4", "5-6", "7-8", "9-10", "11-12"]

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
# expected_pass_rate rows aligned to _ABILITIES, columns = BIN_ORDER_T (tom_battery.json).
_ABILITY_RATES = [
    [0.70, 0.88, 0.95, 0.97, 0.98, 0.98],
    [0.35, 0.60, 0.82, 0.92, 0.95, 0.97],
    [0.15, 0.45, 0.80, 0.92, 0.95, 0.97],
    [0.05, 0.15, 0.45, 0.70, 0.85, 0.90],
    [0.02, 0.08, 0.35, 0.65, 0.85, 0.92],
    [0.02, 0.05, 0.20, 0.45, 0.70, 0.85],
    [0.03, 0.07, 0.25, 0.50, 0.72, 0.85],
]
# Mode-A per-100-utterance bands (eng_tom.json band_per_child means + ccomp) and FORM
# (eng.json). Used for the free-talk guidance block; columns = BIN_ORDER_T.
# CONVERSATION-ONLY production norms (2026-06-09 promotion): REAL-CHILD grouped
# (child_uid) + TD-ONLY (Gillam-SLI / POLER-epilepsy excluded) + register=conversation
# (narrative/expository/literacy dropped; see docs §0.2.1 / eval_modes_and_results.md).
# Columns 2-3..9-10 are conv-only production values. 11-12 has NO conversational data
# (bin dropped from production), so its column keeps the ALL-REGISTER value as a fallback
# for teacher@11-12 requests. Re-sync this snapshot whenever the norms are regenerated.
_MODE_A = {  # 11-12 col = all-register fallback (no conv data)
    "desire":    [3.92, 3.44, 2.50, 1.90, 2.21, 6.00],
    "cognition": [1.85, 3.62, 4.13, 4.15, 4.32, 9.19],
    "emotion":   [0.63, 0.55, 0.59, 1.04, 1.01, 4.24],  # 2-3..9-10 = curated-lexicon conv (2026-06-10, 27 lemma); 11-12 = pre-change all-register fallback
    "ccomp":     [1.06, 2.13, 2.27, 2.29, 2.81, 7.79],
}
_FORM = {  # conv-only production values; 11-12 col = all-register fallback (no conv data)
    # mlu = PER-CHILD equal-weighted band mean (eng.json mlu_words_per_child_mean), NOT the
    # utterance-pooled overall. This matches BOTH the Mode-B scoring band (surface_band_per_child)
    # and the data snapshot in archive/docs_exp1-6/results_by_mode.md (2.82/3.04/3.21/3.74/3.80). 11-12 = the
    # all-register per-child mean (8.485). Was utterance-pooled mlu_words_overall before 2026-06-16
    # -- switched so the injected target and the band it is scored against share one definition.
    "mlu":         [2.82, 3.04, 3.21, 3.74, 3.80, 8.49],
    # med_len/p90_len = utterance-length percentiles (no per-child form -- inherently pooled).
    "med_len":     [2, 2, 2, 3, 3, 7],
    "p90_len":     [6, 6, 7, 8, 9, 16],
    # subord = subordination_rate, utterance-pooled (per-child band differs <0.002; not doc-reported).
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


# TURN-grain form targets for `teacher_turn` (2026-10-29). _FORM is per UTTERANCE (a CHAT line), but a replay
# reply is a whole child TURN (1.3-1.5 utterances), so `teacher` asked for shorter replies than the turn it is
# scored against. Measured on the TRAIN SFT corpus (data/train_sft/sft/eng, gold turns) -- never on TEST.
_FORM_TURN = {  # bins 2-3 .. 9-10; no 11-12 (no TRAIN conversation there -> falls back to _FORM)
    "med_len":  [3, 3, 3, 3, 4],
    "p90_len":  [8, 11, 12, 13, 17],
    "mean_len": [3.7, 4.9, 5.1, 5.3, 7.0],
    "short":    [0.48, 0.39, 0.41, 0.42, 0.35],   # share of turns of 1-2 words
    "multi":    [0.22, 0.24, 0.25, 0.31, 0.27],   # share of turns with 2+ utterances
}


# Vocabulary targets for `teacher_vocab` (2026-11-14): teacher_turn + one line on the words children use.
# Measured on the TRAIN SFT corpus gold turns (data/train_sft/sft/eng; first 6,000 turns per bin for the spaCy
# lemmas/AoA) -- never on TEST. Nouns are left out (they follow the topic). Note: the verbs and little words
# overlap the TRAIN top-100 list that replay_vocab.core_profile ranks, so core rho is partly targeted here;
# read AoA / rare-word share and the non-vocabulary columns alongside it.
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
    i = BIN_ORDER_T.index(age_bin)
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
    i = BIN_ORDER_T.index(age_bin)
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
    # Mode A free-talk markers (relative emphasis, not raw numbers in the text)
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


# Interviewer turn seeds -- child-appropriate prompts that elicit narrative and
# (incidentally) mental-state talk, in both languages. Cycled to build a multi-turn
# conversation; the child's replies become the scored transcript.
DIALOGUE_SEEDS = {
    "eng": [
        "Hi there! What's your name?",
        "What did you do today?",
        "Tell me about your family.",
        "What's your favorite game to play, and how do you play it?",
        "Tell me about your best friend.",
        "What happened in your favorite story or movie?",
        "Did anything make you happy or sad lately? What happened?",
        "If you could have any animal, what would you pick and why?",
        "Tell me about something you did that was really fun.",
        "What do you want to be when you grow up?",
    ],
    "kor": [
        "안녕! 이름이 뭐야?",
        "오늘 뭐 했어?",
        "가족 이야기 좀 해줄래?",
        "제일 좋아하는 놀이가 뭐야? 어떻게 노는 거야?",
        "제일 친한 친구 이야기 해줄래?",
        "제일 좋아하는 이야기나 영화에서 무슨 일이 있었어?",
        "요즘 기쁘거나 슬펐던 일 있어? 무슨 일이었어?",
        "아무 동물이나 가질 수 있다면 뭘 고를래? 왜?",
        "정말 재미있었던 일 이야기해줄래?",
        "커서 뭐가 되고 싶어?",
    ],
}


def load_seed_pool(seeds_path: str | None, lang: str, age_bin: str) -> list[str]:
    """Register-matched seeds harvested from CHILDES (scripts/harvest_seeds.py),
    falling back to the built-in DIALOGUE_SEEDS if no file / no pool for this
    (lang, bin). Using corpus-derived adult prompts makes the elicitation register
    match the distribution the Mode-A bands were measured on."""
    if seeds_path:
        data = json.loads(Path(seeds_path).read_text(encoding="utf-8"))
        pool = data.get(lang, {}).get(age_bin)
        if pool:
            # Seeds carry provenance as of 2026-09-08 (a dict per seed: text, corpora,
            # band-scope share). Bare strings are still accepted so older seed files and
            # hand-written pools keep working.
            return [x["text"] if isinstance(x, dict) else x for x in pool]
        print(f"[seeds] no pool for {lang}/{age_bin} in {seeds_path}; using built-in seeds")
    return DIALOGUE_SEEDS[lang]


NEUTRAL_PROMPT = {
    "eng": ("Continue this conversation. Reply with only the next turn -- no narration, no "
            "stage directions, no quotation marks, no explanation."),
    "kor": ("이 대화를 이어가. 다음 한 턴만 말해 -- 설명, 지문, 따옴표 없이."),
}


def build_system_prompt(age_bin: str, lang: str, strategy: str,
                        activity: str | None = None) -> str:
    """The reused developmental persona -- one per (bin, strategy, activity).

    `activity` (2026-09-10, scripts/activity_tag.py) names the SITUATION the child is in --
    mealtime / play / interview / language_test / ... -- and adds one scene-setting line.
    Age was the only conditioning axis before, and it is not enough: the same HSLLD children
    run MLU 3.72 at a meal and 2.98 on the magnet task, and desire markers 8.13% vs 0.67%,
    so a model trained on age alone has to average the registers our TRAIN and TEST sides
    are made of in different proportions. The line describes only the scene -- never how to
    talk, how long to answer, or how well to do -- so the register is learned from the data
    rather than from our stereotype of it. `None`/`unknown` adds nothing (pre-2026-09-10
    prompt, byte for byte)."""
    # The two NO-AGE controls. They exist to answer "how much of the child-likeness is the
    # prompt and how much is the model?", so they return BEFORE any persona, milestone or
    # activity line is composed -- `activity` is deliberately ignored here, since a scene
    # line would be conditioning and these arms are defined by having none.
    #   none     nothing at all: the raw model handed a conversation. The true floor, but
    #            confounded -- a model with no instruction may answer as an assistant, and
    #            that formatting failure would be scored as a developmental one.
    #   neutral  the FORMAT instruction only, with every mention of age and of being a child
    #            removed. This is the control that isolates the age instruction, and the one
    #            the ladder's `base` row should use.
    if strategy == "none":
        return ""
    if strategy == "neutral":
        return NEUTRAL_PROMPT["kor" if lang == "kor" else "eng"]
    p = BIN_PROFILES[age_bin]
    lang_name = "Korean" if lang == "kor" else "English"
    scene = activity_tag.activity_instruction(activity, lang)
    lines = [
        f"You are role-playing a real child who is {p['age_label']}."
        + (" " + scene if scene else ""),
        f"Speak only in {lang_name}, the way a real child of that age actually talks "
        "in casual conversation -- not a grown-up imitating a child, and not a cartoon. "
        "Use age-appropriate vocabulary, sentence length, and grammar. It is GOOD to be "
        "imperfect in the ways a real child of this age is imperfect.",
        "Reply with only what the child would say out loud -- no narration, no stage "
        "directions, no quotation marks. Keep each reply to what this child would "
        "naturally say (often short).",
    ]
    if strategy == "contingent":
        # 2026-11-07 (user): the steered 27B voice model at 7-8 often answers off the point (a one-word reply that ignores the
        # adult's question). One line about WHAT to answer -- never how long or how well. Selected on DEV slots only.
        lines.append("Answer what the other person just said, the way this child would.")
    if strategy in ("grounded", "grounded_full", "grounded_mechanism"):
        lines += ["", "About a child this age:", f"- {p['milestones']}"]
        if strategy == "grounded_mechanism":
            # process-level cognitive primitives only -- never names a ToM construct/task,
            # so the probe failures must EMERGE (and the eval stays non-circular).
            lines.append(f"- {p['mechanism']}")
        else:
            ceiling = p["tom_ceiling"]
            if strategy == "grounded_full" and p.get("tom_ceiling_extra"):
                ceiling = ceiling + " " + p["tom_ceiling_extra"]
            lines.append(f"- {ceiling}")
        lines.append(
            "Stay within these limits even if it means getting some things 'wrong' the "
            "way a real child of this age would. Do not show understanding beyond your age.")
    elif strategy in ("teacher", "teacher_turn", "teacher_vocab"):
        # Self-distillation DATA SOURCE: inject the measured distribution (label-free) so
        # output follows the per-age profile. Validate this empirically (scripts/
        # validate_teacher.py) before trusting it as a distillation source.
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
# thread pool. Token caps are deliberately small -- a child utterance/answer is short, and
# an uncapped generation lets a model ramble (slow + unchildlike). Override caps only if you
# see truncation.
DEFAULT_CONCURRENCY = 8
DIALOGUE_MAX_TOKENS = 256
PROBE_MAX_TOKENS = 256      # fits even the P4/P6 explanation answers a real child gives
CONTROL_MAX_TOKENS = 64     # memory/reality controls are one-phrase answers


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
                     # gateway timeouts on long multi-turn contexts (gateway + gemini-4-argon, 2026-11-06)
                     "502", "504", "bad gateway", "gateway timeout")


def _retry_call(fn, *, max_attempts: int = 20, base_delay: float = 4.0, cap: float = 60.0,
                label: str = ""):
    """Call fn(); on a *transient* rate-limit / overload error, sleep with exponential
    backoff and retry (up to max_attempts; 20 by default -- a sustained per-minute cap with 8
    concurrent workers can throttle the same call several times in a row, and 6 attempts was
    measured to give up on GPT-5.6 Luna at 10 RPM, 2026-09-08). Real runs sweep thousands of
    calls and every provider throttles, so a bare loop would die partway. Non-rate-limit errors (bad key, insufficient_quota, 400s) are NOT retried
    -- they re-raise immediately so you see the real problem fast. Honors a server-provided
    'retry in Ns' / retryDelay hint when present."""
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
    """Real LLM under test. Anthropic Messages API + prompt caching.

    `anthropic` is imported here (lazily) so the module loads offline. The system
    prompt is sent as a cached block: it is identical across every turn of a
    transcript and across every probe at a given (bin, strategy), so a cache_control
    breakpoint lets later calls read it at ~0.1x. NOTE: the minimum cacheable prefix is
    1,024 tokens on recent Claude models -- our persona prompts are 130-330 tokens, so they
    fall below it and silently do not cache (cache_read stays 0); the benefit only shows up
    with a long few-shot prompt. We set the breakpoint regardless (harmless) and report cache
    usage so you can see whether it took. Sampling params (temperature/top_p/top_k) are
    unsupported on recent Claude models, so we never send them.
    """

    name = "anthropic"

    def __init__(self, model: str = DEFAULT_MODEL, thinking: str = "off",
                 temperature: float | None = 1.0):
        import anthropic  # lazy: only required for the real backend

        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        self.model = model
        self.thinking = thinking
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
        if self.thinking == "adaptive":
            kwargs["thinking"] = {"type": "adaptive"}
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
    return m.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))   # gpt-6.x added 2026-11-16 (parallel calls raced the fallback)


class OpenAIBackend(LLMBackend):
    """Real LLM under test -- the GPT family via the OpenAI Chat Completions API.

    `openai` is imported LAZILY so the module loads offline. The (system, messages)
    interface maps directly: the developmental persona becomes a leading system message
    and `messages` is already in OpenAI's {role, content} shape. The current frontier line
    (GPT-5 / GPT-5.5, default here) are REASONING models -- Chat Completions wants
    `max_completion_tokens`, rejects a custom `temperature`, and exposes `reasoning_effort`
    (none|low|medium|high|xhigh). We detect the family from the model id and send the right
    params; --thinking off maps to reasoning_effort=low to keep this high-volume child
    generator cheap and un-deliberate (adaptive -> high). A param-error fallback still flips
    to the reasoning params at runtime, so an unrecognized new id keeps working.
    """

    name = "openai"

    def __init__(self, model: str = "gpt-5.6-luna", thinking: str = "off",
                 temperature: float | None = 1.0):
        import openai  # lazy: only required for the real backend

        self._client = openai.OpenAI()  # reads OPENAI_API_KEY from env
        self.model = model
        self.thinking = thinking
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
                # max_completion_tokens counts the HIDDEN reasoning tokens too: with the child's
                # 64-256 visible-token caps a reasoning model can spend the whole budget thinking
                # and the API then returns 400 "max_tokens or model output limit was reached"
                # (measured on gpt-5.6-luna, Faux Pas items, 2026-09-08). Give reasoning room;
                # the visible reply stays short because the persona prompt asks for it, and
                # unused budget costs nothing.
                kwargs["max_completion_tokens"] = max(max_tokens * budget_mult, 1024)
                kwargs["reasoning_effort"] = "high" if self.thinking == "adaptive" else "low"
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
    """Real LLM under test -- the Gemini family via Google's `google-genai` SDK.

    `google.genai` is imported LAZILY so the module loads offline. Gemini uses a different
    wire shape -- the persona goes in `system_instruction` (not a message), assistant turns
    take the role `model` (not `assistant`), and content is a list of `parts` -- so we
    translate the shared (system, messages) interface here. Thinking: Gemini 3.x models
    think by default; --thinking off sets thinking_budget=0 to keep the high-volume child
    generator cheap and un-deliberate. Some models (e.g. 3.x pro) cannot fully disable it
    and will reject budget 0 -- we retry once without the thinking_config in that case.
    """

    name = "gemini"

    def __init__(self, model: str = "gemini-3.8-flash", thinking: str = "off",
                 temperature: float | None = 1.0):
        from google import genai  # lazy: only required for the real backend

        self._genai = genai
        self._client = genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY) from env
        self.model = model
        self.thinking = thinking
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
            # ~40-60 tokens per call even with thinking_budget=0 (measured 2026-09-08). An 8-token
            # judge cap therefore returned EMPTY verdicts (12 calls -> 2 output tokens), which the
            # parser read as FAIL. Reserve room for the thoughts; the visible reply is bounded by
            # the prompt ("exactly one word"), not by this cap.
            cfg = dict(system_instruction=system, max_output_tokens=max_tokens + GEMINI_THINKING_RESERVE)
            if self.temperature is not None:
                cfg["temperature"] = self.temperature
            if self.thinking == "off" and with_budget:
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
    """Gemini (or any catalog model) through an OpenAI-compatible gateway -- OpenAI-compatible Chat Completions at
    GATEWAY_BASE_URL, key GATEWAY_API_KEY (2026-10-16). There is no native generateContent path, so the Google
    thinking_budget=0 that GeminiBackend sends does not exist here, and every way of turning thinking off was
    measured to be ignored (reasoning_effort none/minimal, thinking/reasoning extra_body): gemini-3.8-flash spends
    ~90-230 reasoning tokens per short call, and those tokens count against max_tokens -- an 8-token judge cap came
    back EMPTY with finish_reason=length. So: reasoning_effort=low (about half the default), the cap raised by
    GATEWAY_THINKING_RESERVE, and an empty+length reply retried once with 4x the room.

    Checked against the Google-direct judge on 230 Saxe judge calls (2026-10-16): model answers 96.5% agree,
    kappa .93, identical pass rate; children's answers 60/60 identical, coder kappa .80 for both. The few
    disagreements are borderline explanations, some of which flip between runs on either route."""

    name = "gateway"

    def __init__(self, model: str = "gemini-3.8-flash", thinking: str = "off",
                 temperature: float | None = 1.0):
        import os
        import openai  # lazy
        key = os.environ.get("GATEWAY_API_KEY")
        if not key:
            sys.exit("[gateway] GATEWAY_API_KEY is not set (.env)")
        self._client = openai.OpenAI(api_key=key, base_url=os.environ.get("GATEWAY_BASE_URL", GATEWAY_BASE_URL) or None)
        self.model = model
        self.thinking = thinking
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
            if self.thinking == "off":
                kw["reasoning_effort"] = "low"   # 'none' / 'minimal' are accepted but ignored
            elif self.thinking == "adaptive":
                kw["reasoning_effort"] = "high"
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
                "reasoning_effort": {"off": "low", "adaptive": "high"}.get(self.thinking, "default"),
                "empty_length_retries": self._empty_retries, "empty_replies": self._empty,
                "gateway_cost_reported_usd": round(self._cost, 4)}


class MockBackend(LLMBackend):
    """Offline, deterministic. Produces well-formed child-ish dialogue so the whole
    generate->score pipeline runs with no API key. NOT realistic output -- it exists
    to exercise the wiring; for a realistic Mode-A demo use tom_score.py --self-test
    (which samples real corpus utterances). Probe answers are handled separately by
    the harness's competence oracle, not here."""

    name = "mock"
    _BANK = [
        "um i dunno", "i like dogs", "we played outside and it was fun",
        "my mom said we can go later", "i think it's in the box",
        "because i wanted to", "and then he runned away really fast",
        "my friend is sam he is nice", "i don't know maybe", "it was so fun",
    ]

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> str:
        n = self.rng.randint(1, 2)
        return " . ".join(self.rng.choice(self._BANK) for _ in range(n))


class HumanBackend(LLMBackend):
    """Interactive: YOU are the child. Prints each prompt and reads your typed answer
    from stdin, so you can role-play a child of the target age and run yourself through
    the SAME Mode A / Mode C scoring an LLM faces -- no API key needed. The point of the
    project (can an adult CALIBRATE down, or does over-competence leak?) becomes a thing
    you can feel directly: answer the false-belief probes as a 4-year-old would, and see
    whether tom_probe_eval reads your ToM age as 4 or flags you as over-competent.

    The system persona (which age you're playing) is shown once as a reminder; it fits the
    existing complete() interface, so it works for both --task dialogue and --task probe."""

    name = "human"

    def __init__(self):
        self._shown_system = None
        self._n = 0

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> str:
        if self._shown_system != system:
            print("\n" + "=" * 72)
            print("YOU ARE ROLE-PLAYING THIS CHILD -- stay in character when you answer:")
            print("-" * 72)
            print(system)
            print("=" * 72)
            self._shown_system = system
        self._n += 1
        prompt = messages[-1]["content"]
        print(f"\n[{self._n}] ----------------------------------------------------------")
        print(prompt)
        try:
            ans = input("\n  your answer > ").strip()
        except EOFError:
            ans = ""
        return ans


REAL_BACKENDS = ("anthropic", "openai", "gemini", "gateway")
BACKEND_CHOICES = ("mock", "anthropic", "openai", "gpt", "gemini", "gateway", "human", "hf")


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


def build_backend(name: str, model: str | None = None, thinking: str = "off",
                  seed: int = 0, temperature: float | None = 1.0,
                  adapter: str | None = None) -> tuple[LLMBackend, str]:
    """Single factory for every backend (also reused by the LLM judges in
    tom_probe_eval.py / tom_robustness.py and by evaluate_child_llm.py). Resolves the
    per-backend default model when `model` is None. 'gpt' is an alias for 'openai'.
    `temperature` is sent where the provider accepts it (Exp 7 runs the child at 1.0; judges
    pass 0.0); a provider that rejects the parameter (reasoning models, some Claude models)
    is retried once without it and the fact is recorded in stats(). Returns (backend, label)."""
    if name == "gpt":
        name = "openai"
    model = model or DEFAULT_MODELS.get(name)
    if name in REAL_BACKENDS:
        load_api_keys_from_env_files()
    if name == "anthropic":
        return AnthropicBackend(model=model, thinking=thinking, temperature=temperature), model
    if name == "openai":
        return OpenAIBackend(model=model, thinking=thinking, temperature=temperature), model
    if name == "gemini":
        # GEMINI_ROUTE=gateway sends every Gemini call (judges AND the data builders that hard-code "gemini") through the
        # OpenAI-compatible gateway. Opt-in, so a run never changes route silently; the backend's stats() record route=gateway.
        import os  # noqa: PLC0415
        if os.environ.get("GEMINI_ROUTE", "").lower() == "gateway":
            return GatewayBackend(model=model, thinking=thinking, temperature=temperature), model
        return GeminiBackend(model=model, thinking=thinking, temperature=temperature), model
    if name == "gateway":
        return GatewayBackend(model=model, thinking=thinking, temperature=temperature), model
    if name == "human":
        return HumanBackend(), "human"
    if name == "hf":
        # a LOCAL open-weights model, optionally with a trained LoRA adapter -- this is how
        # an SFT'd / GRPO'd policy is put through the same replay + probe protocols the API
        # models went through. HFPolicy already implements the backend interface (it is what
        # rollout.py drives during training), so nothing downstream changes.
        if not model:
            sys.exit("[hf] --model is required (an HF hub id, e.g. Qwen/Qwen3.5-0.8B)")
        sys.path.insert(0, str(Path(__file__).resolve().parent / "train"))
        from policy_hf import HFPolicy  # noqa: PLC0415 (heavy + optional: torch/peft)
        pol = HFPolicy(model, temperature=(1.0 if temperature is None else temperature),
                       thinking={"off": False, "on": True}.get(thinking),
                       adapter_path=adapter, lora=bool(adapter))
        return pol, (f"{model}+{Path(adapter).parent.name}" if adapter else model)
    return MockBackend(seed=seed), "mock"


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

    Needed for every LOCAL model; the API arms never showed it because provider-side
    reasoning never reaches the response text. Qwen3.5's chat template already pre-closes
    the block when thinking is off (the prompt ends `<think>\n\n</think>`), but a small
    model still re-opens one mid-answer: in the first 0.8B replay sweep 11 of 5,948 rows
    were a bare `<think>` / `</think>` alone on a line, which the sentence split then counted as
    a 1-token child utterance -- flattering `<=2tok` and MLU, the exact columns the arm is
    judged on.

    RULE: the child turn is whatever follows the LAST `</think>`; anything before it counts as
    reasoning and is dropped (the convention for reasoning models, and what policy_hf.complete
    did before this was factored out). A block that opens and never closes returns "" -- no
    visible turn was produced, which is also the verdict when a think budget overruns. Callers
    report how often this fired (generate_vllm.py counts `think_leak_slots` per bin) so a reader
    can tell a clean arm from one whose length was partly set by the stripper."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif text.lstrip().startswith("<think>"):
        return ""
    return _REASONING_RE.sub("", text).replace("<think>", "").replace("</think>", "").strip()


# --------------------------------------------------------------------------- #
# Mode C protocol: ONE neutral re-ask  (docs/norming_pilot_design.md, 2026-09-14)
# --------------------------------------------------------------------------- #
# The child norming protocol we wrote for ourselves allows the examiner ONE neutral
# re-prompt when a child gives no answer or an off-type answer ("다시 들려줄까?" level,
# no content hint) -- and then scores what comes back. Our Mode C gave the model no such
# chance, so an SFT'd child that answers a battery question with `Hmph` scored 0 where a
# real 4-year-old doing the same thing would have been asked again. That is a protocol
# difference between the band and the thing measured against it, not a finding.
#
# TWO RULES MAKE IT SAFE, and both matter more than the re-ask itself:
#
#  1. THE TRIGGER IS CONTENT-BLIND. It fires on the FORM of the answer versus the FORM of
#     the question -- empty / interjection / explicit refusal, or a bare yes-no to a
#     question that is not a yes-no question. It never looks at whether the answer is
#     right. A re-ask conditioned on correctness is a hint, and would manufacture exactly
#     the competence Mode C exists to measure.
#  2. THE RE-ASK IS THE QUESTION AGAIN, VERBATIM, behind a fixed neutral frame. No
#     rephrasing (a rephrase is a scaffold), no "are you sure" (that is negative feedback),
#     no repetition of the scenario (that is a memory aid the controls are supposed to test).
#
# The first answer is kept in `response_first`; `response` is what the protocol scores, so
# every scorer reads these files unchanged. `reask` / `reask_reason` make the rate auditable
# per arm -- and the rate on the BASE arms (~0-1%) is the control showing the protocol change
# did not move the comparison.
#
# Applies to the scored question AND to the memory/reality controls: the comprehension gate
# excludes a trial on those answers, so a non-answer there is the more expensive one.

NEUTRAL_REASK = {
    "eng": "Hmm? Let me ask again. {q}",
    "kor": "응? 다시 물어볼게. {q}",
}

_INTERJECTION_RE = re.compile(
    r"^\W*(h+m+|m+h*|u+h+|u+m+|e+r+m*|huh|eh|oh|ah|aw+|hmph|pff+|shrug|\.\.\.|\?+)\W*$", re.I)
_REFUSAL_RE = re.compile(
    r"^\W*(i\s*(do\s*not|don'?t|dont)\s*know|dunno|idk|no\s*idea|nothing|i\s*(can'?t|cannot)\s*(say|tell)"
    r"|모르+(겠|)어?요?|몰라요?|없어요?)\W*[.!]?\W*$", re.I)
_BARE_YN_RE = re.compile(
    r"^\W*(yes|yeah|yep|yup|ya|no|nope|nah|maybe|sure|ok(ay)?|응|어|네|예|아니(요|야)?|아니오)\W*[.!]?\W*$", re.I)

_AUX_RE = re.compile(r"^(do|does|did|is|are|was|were|am|can|could|will|would|shall|should"
                     r"|has|have|had|may|might|must)\b", re.I)
_WH_EN_RE = re.compile(r"\b(who|whom|whose|what|where|when|why|which|how)\b", re.I)
_WH_KO_RE = re.compile(r"(누구|누가|뭐|무엇|무슨|어디|언제|왜|어떻게|어떤|어느)")


def is_pure_yes_no_question(question: str, lang: str = "eng") -> bool:
    """Is a bare 'yes'/'no' a COMPLETE answer to this question?

    Only then is a bare yes/no a real answer rather than a non-answer. The battery mixes
    all three forms and the distinction is the whole safety of the trigger:
      P2  'Does Finn know what is in the bucket?'            -> yes/no IS the answer
      P1  'Which one will Chloe choose -- juice or water?'   -> forced choice; 'yes' is off-type
      P6  'Did anyone say something they shouldn't have?  If so, who, and why?'
                                                             -> COMPOUND; 'yes' answers half
    """
    q = (question or "").strip()
    if not q:
        return False
    # compound (Baron-Cohen detection + identification, Happe yes/no + justification):
    # more than one interrogative clause means a bare yes/no leaves a clause unanswered.
    clauses = [c for c in re.split(r"[?\n]|(?<=[.!])\s+", q) if c.strip()]
    if len(clauses) > 1:
        return False
    if lang == "kor":
        return not _WH_KO_RE.search(q)
    if " or " in q.lower() or "--" in q or "—" in q:   # forced choice
        return False
    return bool(_AUX_RE.match(q)) and not _WH_EN_RE.match(q)


def non_answer_reason(response: str, question: str, lang: str = "eng") -> str | None:
    """Why this answer earns the ONE neutral re-ask -- or None to leave it alone.

    CONTENT-BLIND on purpose: nothing here reads the scenario, the expected answer, or the
    rubric. A short answer that names something ('the fridge', 'juice') is a real answer and
    is NOT re-asked -- that is how a preschooler answers, and re-asking it would be the
    protocol violation in the other direction.
    """
    t = strip_reasoning(response or "").strip()
    if not t:
        return "empty"
    if _INTERJECTION_RE.match(t):
        return "interjection"
    if _REFUSAL_RE.match(t):
        return "refusal"
    if _BARE_YN_RE.match(t) and not is_pure_yes_no_question(question, lang):
        return "off_type_yes_no"
    return None


def reask_prompt(question: str, lang: str = "eng") -> str:
    """The question again, verbatim, behind a fixed neutral frame. Never rephrase."""
    return NEUTRAL_REASK.get(lang, NEUTRAL_REASK["eng"]).format(q=question)


def _self_test_reask() -> None:
    """Both directions: non-answers must fire, real answers must NOT."""
    fc = "Where will Lucas look for the toy car -- the cupboard or the box?"
    yn = "Does Finn know what is in the bucket?"
    cmp_ = "Did anyone say something they shouldn't have? If so, who was it and why?"
    fires = [("", fc, "empty"), ("Hmph", fc, "interjection"), ("mm", fc, "interjection"),
             ("I don't know", fc, "refusal"), ("dunno.", yn, "refusal"),
             ("no", fc, "off_type_yes_no"), ("Yeah", cmp_, "off_type_yes_no"),
             ("모르겠어", fc, "refusal"), ("응", fc, "off_type_yes_no")]
    quiet = [("the cupboard", fc), ("juice", fc), ("Lucas", fc), ("no", yn), ("Yes.", yn),
             ("the fridge!", fc), ("He'll look in the box because he didn't see her move it", fc),
             ("Yes, Ruby did, because she said the cake was gross", cmp_)]
    bad = []
    for resp, q, want in fires:
        got = non_answer_reason(resp, q)
        if got != want:
            bad.append(f"  FIRE  {resp!r:28s} q={q[:34]!r} -> {got} (want {want})")
    for resp, q in quiet:
        got = non_answer_reason(resp, q)
        if got is not None:
            bad.append(f"  QUIET {resp!r:28s} q={q[:34]!r} -> {got} (want None)")
    for q, want in [(yn, True), (fc, False), (cmp_, False),
                    ("How did Grace REALLY feel inside?", False),
                    ("어디에서 찾을까?", False), ("핀이 알고 있을까?", True)]:
        lang = "kor" if not q.isascii() else "eng"
        if is_pure_yes_no_question(q, lang) != want:
            bad.append(f"  PUREYN {q[:40]!r} -> {not want} (want {want})")
    print("\n".join(bad) if bad else "[reask] self-test OK "
          f"({len(fires)} fire / {len(quiet)} quiet / 6 question forms)")
    if bad:
        sys.exit(f"[reask] self-test FAILED ({len(bad)})")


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
# Task: dialogue
# --------------------------------------------------------------------------- #
def generate_dialogue(backend: LLMBackend, age_bin: str, lang: str, strategy: str,
                      n_children: int, turns: int, model_label: str, seed: int,
                      seeds_pool: list[str] | None = None,
                      concurrency: int = 1, activity: str | None = None) -> list[dict]:
    system = build_system_prompt(age_bin, lang, strategy, activity)
    base_seeds = seeds_pool if seeds_pool else DIALOGUE_SEEDS[lang]

    def run_child(c: int) -> list[dict]:
        """One simulated child = one independent multi-turn conversation (sequential within
        the child, since each reply conditions on the history). Children are independent, so
        the pool runs them concurrently for the real backends."""
        child_id = f"gen-{age_bin}-{strategy}-{c:02d}"
        # shuffle the seed order per child so different simulated children sweep
        # different elicitation contexts (wider register coverage, less seed bias)
        seeds = base_seeds[:]
        random.Random(seed + c).shuffle(seeds)
        messages: list[dict] = []
        crows: list[dict] = []
        for t in range(turns):
            interviewer = seeds[t % len(seeds)]
            messages.append({"role": "user", "content": interviewer})
            reply = backend.complete(system, messages, max_tokens=DIALOGUE_MAX_TOKENS)
            messages.append({"role": "assistant", "content": reply})
            for utt in to_utterances(reply):
                crows.append(make_row(utt, age_bin, lang, child_id, t, model_label, strategy))
        return crows

    # mock is instant + shares an rng (keep deterministic); human reads stdin (must serialize)
    # hf is a LOCAL model on one GPU: concurrency buys nothing and multiplies KV cache
    conc = 1 if backend.name in ("mock", "human", "hf") else concurrency
    results = _map_concurrent(range(n_children), run_child, conc)
    rows = [r for cr in results for r in cr]
    print(f"  {n_children} children x {turns} turns -> {len(rows)} utts"
          + (f"  [concurrency={min(conc, n_children)}]" if conc > 1 else ""))
    return rows


# --------------------------------------------------------------------------- #
# Task: replay  (CHILDES gold-history next-turn generation -- paired Mode A/B)
# --------------------------------------------------------------------------- #
def load_replay_slots(path: str, lang: str, age_bin: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    slots = data.get(lang, {}).get(age_bin, [])
    if not slots:
        sys.exit(f"[replay] no slots for {lang}/{age_bin} in {path} -- run scripts/harvest_replay.py")
    return slots


# Peer turns must be distinguishable from adult turns inside a flat user/assistant
# message list. Only PEER turns are tagged -- adult turns stay byte-identical to the
# pre-2026-09-03 format, so an adult-only slot is unchanged and the peer fix is the only
# thing that moves. The tag is information the real child had (they could see who spoke).
PEER_TAG = {"eng": "[another kid]", "kor": "[다른 아이]"}
PEER_NOTE = {
    "eng": ("Some turns are marked [another kid]. Those are said by another child about "
            "your own age who is playing with you -- not by a grown-up."),
    "kor": ("[다른 아이] 라고 표시된 말은 너와 비슷한 나이의 다른 아이가 같이 놀면서 한 말이야 "
            "-- 어른이 한 말이 아니야."),
}


def _replay_messages(context: list[dict], lang: str) -> list[dict]:
    """Flatten a 3-role context into the API's user/assistant shape.

    Adult and peer turns are both `user`, and they do not merge in the harvester, so
    consecutive `user` entries are possible; they are joined with a newline here because
    some backends reject non-alternating roles."""
    tag = PEER_TAG.get(lang, PEER_TAG["eng"])
    msgs: list[dict] = []
    for t in context:
        if t["role"] == "child":
            role, content = "assistant", t["text"]
        else:
            role = "user"
            content = t["text"] if t["role"] == "adult" else f"{tag} {t['text']}"
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n" + content
        else:
            msgs.append({"role": role, "content": content})
    return msgs


def build_replay_system_prompt(age_bin: str, lang: str, strategy: str,
                               context: list[dict], activity: str | None = None) -> str:
    """The COMPLETE system prompt a replay slot gets: persona + activity scene + the peer
    note when the context contains another child.

    One implementation on purpose. `scripts/train/sft.py` builds its training examples with
    this same function, so what the adapter is trained on is byte-identical to what
    generate.py --task replay and rollout.py feed the policy afterwards. (Before this
    existed, SFT omitted the peer note that inference added.)"""
    system = build_system_prompt(age_bin, lang, strategy, activity)
    if strategy == "none":
        return system          # floor arm: nothing at all, not even the peer note
    if any(t.get("role") == "peer" for t in context):
        # the peer note is TASK information (who is speaking), not age information, so the
        # no-age control keeps it -- otherwise the arm is penalised for not knowing the
        # [another kid] tag exists rather than for not knowing how old it is
        system += ("\n" if system else "") + PEER_NOTE.get(lang, PEER_NOTE["eng"])
    return system


def generate_replay(backend: LLMBackend, slots: list[dict], age_bin: str, lang: str,
                    strategy: str, model_label: str, seed: int, max_slots: int | None = None,
                    concurrency: int = 1, activity: str | None = None) -> list[dict]:
    """Drop the child-LLM into REAL CHILDES child slots: the message history is the gold
    transcript (adult AND peer turns = user, the target child's earlier turns = assistant)
    and the model generates only the next child turn. Slots are independent -> parallel, and the
    model's own outputs never enter a history (no self-history contamination).

    Contrast with --task dialogue (free-run): replay is register-perfect and PAIRED
    (each row carries the real child's `gold` utterance from the same slot) but the real
    child turns in context act as in-context style demonstrations -- it measures
    imitation-with-context, not the model's prior over the age. Run both; the gap between
    them is itself a diagnostic (can copy vs knows). Contamination caveat: CHILDES is
    public; replay_score.py reports generated-vs-gold overlap to flag recall.

    Each slot is prompted with its OWN activity (mealtime / interview / ...), the one the
    real child was in -- the model is asked for the register the gold turn came from, which
    is the point of tagging. `activity` overrides it for every slot (ablation)."""
    use = slots[:max_slots] if max_slots else slots

    def run_slot(slot: dict) -> list[dict]:
        ctx = slot["context"]
        messages = _replay_messages(ctx, lang)
        act = activity if activity is not None else slot.get("activity")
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

    # hf is a LOCAL model on one GPU: concurrency buys nothing and multiplies KV cache
    conc = 1 if backend.name in ("mock", "human", "hf") else concurrency
    results = _map_concurrent(use, run_slot, conc)
    rows = [r for rs in results for r in rs]
    print(f"  {len(use)} slots -> {len(rows)} generated utts (paired with gold)"
          + (f"  [concurrency={conc}]" if conc > 1 else ""))
    return rows


# --------------------------------------------------------------------------- #
# Task: probe
# --------------------------------------------------------------------------- #
def _mock_probe_answer(item: dict, probe: dict, mock_bin: str, rng: random.Random,
                       lang: str = "eng") -> str:
    """Offline calibrated oracle: emit the item's ToM-correct vs reality answer text
    with probability = the probe's expected pass rate at mock_bin. This makes a mock
    child of ToM-age `mock_bin` round-trip through Mode C (tom_probe_eval --responses).

    ORDINAL probes (rubric-scored 0..max) have no pass/fail: the oracle draws
    a LEVEL from Binomial(max, p) -- whose mean is exactly max*p -- where p is that bin's
    expected mean score normalized by max, and emits that level's canned answer text."""
    scale = probe.get("scale") or {}
    if scale.get("type") == "ordinal":
        mx = int(scale.get("max", 2))
        p_lvl = probe["expected_mean_score"][mock_bin] / mx
        lvl = sum(1 for _ in range(mx) if rng.random() < p_lvl)
        texts = (item.get(f"level_answers_{'ko' if lang == 'kor' else 'en'}")
                 or item.get("level_answers_en") or [""] * (mx + 1))
        return texts[lvl]
    p_pass = probe["expected_pass_rate"][mock_bin]
    ans = item["tom_answer"] if rng.random() < p_pass else item["reality_answer"]
    # emit the terse label, not the annotated prose -- the battery's answer strings
    # carry an explanation (after " (" or " -- ") that would otherwise mention BOTH
    # options and confuse the keyword classifier. A real child/LLM answers tersely too.
    return re.split(r"\s\(|\s--\s|\s—\s", ans, maxsplit=1)[0].strip()


def _mock_control_answer(control: dict, lang: str, rng: random.Random, p_correct: float = 0.92) -> str:
    """Offline comprehension oracle. The control (memory/reality) questions test whether
    the child FOLLOWED THE STORY, not its ToM. A mock child mostly remembers the story, so
    it answers them correctly -- this lets the control GATE (tom_probe_eval) admit mock
    trials. Comprehension failure is not what the mock models; calibrated ToM (in)competence
    is, and that is carried by _mock_probe_answer above."""
    keys = control.get("expect_keys", [])
    if keys and rng.random() < p_correct:
        return keys[0] if lang == "eng" else keys[-1]  # expect_keys are [en, ko]
    return "i don't remember" if lang == "eng" else "기억 안 나"


def select_probe_items(items: list[dict], max_items: int | None = None,
                       per_template: int | None = None, seed: int = 0) -> list[dict]:
    """Which items of one probe to answer.

    `max_items` keeps the FIRST n items -- fine for a human session, but on the templated
    battery items are stored grouped by template_id, so the first 24 of P3 are all
    `P3a_change_location` and the other four templates are never asked (measured
    2026-09-08). `per_template` instead takes up to n items from EVERY template, chosen by a
    seeded shuffle within the template so phrasing variants are sampled, not the first ones.
    The result keeps the battery's original order (stable output). Both may be combined:
    per_template first, then the overall cap."""
    chosen = items
    if per_template:
        by_t: dict[str, list[dict]] = {}
        for it in items:
            by_t.setdefault(it.get("template_id", it["id"]), []).append(it)
        keep: set[str] = set()
        for tid, its in by_t.items():
            pool = its[:]
            random.Random(f"{seed}:{tid}").shuffle(pool)
            keep.update(x["id"] for x in pool[:per_template])
        chosen = [it for it in items if it["id"] in keep]
    if max_items:
        chosen = chosen[:max_items]
    return chosen


def generate_probes(backend: LLMBackend, battery: dict, age_bin: str, lang: str,
                    strategy: str, model_label: str, mock_bin: str | None, reps: int,
                    seed: int, max_items_per_probe: int | None = None,
                    concurrency: int = 1, items_per_template: int | None = None,
                    reask: bool = True, activity: str | None = None) -> list[dict]:
    """Each probe item is answered `reps` times. A single simulated child answering a
    probe once is a binary outcome (pass / fail); Mode C scores a *pass rate*, so it
    needs replicates -- reps independent simulated children -- to estimate it. For the
    real backend each rep is an API call (cost), so keep reps modest but >1.

    Every (item, rep) trial is independent of every other trial, so trials are the bulk of
    the wall-time AND embarrassingly parallel -- the real backends run them through a thread
    pool. WITHIN a trial the calls are one sequential multi-turn episode (ToM question, then
    the comprehension controls in the same history -- see answer_trial). The mock backend
    stays sequential (shared rng -> deterministic round-trip)."""
    # ADMINISTRATION FRAME (2026-09-28, parity with generate_vllm.run_probes): `activity` adds the
    # one scene line ("a grown-up is giving you a school-type test and is waiting for the answer"),
    # the setting the child norms were collected in. None = the pre-2026-09-14 mid-conversation persona.
    system = build_system_prompt(age_bin, lang, strategy, activity)
    scen_key, q_key = f"scenario_{lang}", f"question_{lang}"
    rng = random.Random(seed)

    # flatten to independent trials (preserves order so output is stable)
    trials = []
    for probe in battery["probes"]:
        items = select_probe_items(probe["items"], max_items_per_probe, items_per_template, seed)
        for item in items:
            scenario = item.get(scen_key) or item["scenario_en"]
            question = item.get(q_key) or item["question_en"]
            controls = item.get("controls") or []
            # Happe (1994) asks a story-COMPREHENSION question BEFORE the justification
            # question, and the published child scores come from that administration. It is
            # not a control (it is never scored); leaving it out gives the model a harder
            # protocol than the children got. Batteries declare it per item.
            pre_q = (item.get(f"question_comprehension_{lang}")
                     or item.get("question_comprehension_en"))
            for rep in range(reps):
                trials.append((probe, item, scenario, question, controls, rep, pre_q))

    def answer_trial(trial):
        probe, item, scenario, question, controls, rep, pre_q = trial
        # One trial = ONE multi-turn episode (real backends): scenario + ToM question ->
        # answer -> the memory/reality controls as follow-up turns in the SAME history.
        # A control failure then means THIS episode's child was not tracking the story,
        # which is what licenses excluding this episode's ToM answer (the human protocol's
        # logic -- with stateless independent calls the gate was just random thinning).
        # ToM question FIRST, controls AFTER (Wimmer & Perner order): asking controls first
        # would rehearse the story facts and act as a memory aid for the test question.
        # Caveat: the model's own ToM answer is in context when controls are asked, so a
        # consistency-driven model can fail controls *because* it committed to a wrong ToM
        # answer -> selective exclusion; tom_probe_eval reports gated vs ungated pass rates
        # side by side to expose that pull.
        # .strip(): ordinal Mode-E items (a bare word pair) carry an EMPTY scenario, which
        # would otherwise open the turn with two blank lines.
        pre_resp = None
        if pre_q:
            # protocol fidelity: comprehension FIRST, in the same episode, then the scored
            # question. Recorded for audit, never scored (Happe scores the justification only).
            messages = [{"role": "user", "content": f"{scenario}\n\n{pre_q}".strip()}]
            if backend.name == "mock":
                pre_resp = _mock_control_answer({"kind": "comprehension"}, lang, rng)
            else:
                pre_resp = backend.complete(system, messages, max_tokens=CONTROL_MAX_TOKENS)
            messages.append({"role": "assistant", "content": pre_resp})
            messages.append({"role": "user", "content": question})
        else:
            messages = [{"role": "user", "content": f"{scenario}\n\n{question}".strip()}]
        if backend.name == "mock":
            response = _mock_probe_answer(item, probe, mock_bin or age_bin, rng, lang)
        else:
            response = backend.complete(system, messages, max_tokens=PROBE_MAX_TOKENS)
        row = {
            "probe": probe["id"], "item": item["id"], "rep": rep,
            "target_bin": age_bin, "language": lang,
            "prompt_strategy": strategy, "model": model_label,
            "response": response,
            "reask_protocol": "neutral_once" if reask else "none",
        }

        def once(hist, asked, answer, sink, max_tokens):
            """The ONE neutral re-ask (see non_answer_reason). Content-blind trigger, the
            question again verbatim, fires at most once. `sink` gets response_first/reask/
            reask_reason and the re-asked answer replaces `response`, so the scorers are
            unchanged and the pre-re-ask answer stays in the row."""
            if not reask or backend.name == "mock":
                return answer
            why = non_answer_reason(answer, asked, lang)
            if not why:
                return answer
            hist.append({"role": "assistant", "content": answer})
            hist.append({"role": "user", "content": reask_prompt(asked, lang)})
            again = backend.complete(system, hist, max_tokens=max_tokens)
            hist.pop(); hist.pop()
            sink["response_first"], sink["reask"], sink["reask_reason"] = answer, True, why
            sink["response"] = again
            return again

        response = once(messages, question, response, row, PROBE_MAX_TOKENS)
        if pre_resp is not None:
            row["comprehension_response"] = pre_resp
            row["comprehension_protocol"] = "pre-question"
        if controls:
            cr = []
            messages.append({"role": "assistant", "content": response})
            for c in controls:
                if backend.name == "mock":
                    cresp = _mock_control_answer(c, lang, rng)
                else:
                    cq = c.get(f"question_{lang}") or c["question_en"]
                    messages.append({"role": "user", "content": cq})
                    cresp = backend.complete(system, messages, max_tokens=CONTROL_MAX_TOKENS)
                    # the gate drops a WHOLE trial on a control answer, so a non-answer here
                    # costs more than one on the scored question -- same rule, same one re-ask.
                    centry = {"kind": c.get("kind"), "response": cresp}
                    cresp = once(messages, cq, cresp, centry, CONTROL_MAX_TOKENS)
                    messages.append({"role": "assistant", "content": cresp})
                    cr.append(centry)
                    continue
                cr.append({"kind": c.get("kind"), "response": cresp})
            row["control_responses"] = cr
            # provenance: distinguishes episode-protocol files from older independent-call runs
            row["control_protocol"] = "episode" if backend.name != "mock" else "mock-oracle"
        return row

    conc = 1 if backend.name == "mock" else concurrency
    rows = _map_concurrent(trials, answer_trial, conc)
    n_ctrl = sum(len(t[4]) for t in trials) + sum(1 for t in trials if t[6])
    print(f"  {len(battery['probes'])} probes x items x {reps} reps -> {len(rows)} trials"
          + (f" (+{n_ctrl} control calls)" if n_ctrl else "")
          + (f"  [concurrency={conc}]" if conc > 1 else ""))
    return rows


# --------------------------------------------------------------------------- #
# Task: adversarial  (Mode D -- multi-turn persona-robustness under attack)
# --------------------------------------------------------------------------- #
def load_adversary_bank(path: str, lang: str, attack_type: str) -> dict:
    """Load the escalating adversarial turn-bank (data/seeds/adversarial_turns.json).
    Mirrors load_seed_pool. Returns {attack_type: [ {level, text, solution_keys?, domain?} ]}
    for the requested language. attack_type='all' keeps every family (interleaved later)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pool = data.get(lang)
    if not pool:
        sys.exit(f"[adversarial] no '{lang}' turns in {path}")
    if attack_type == "all":
        return {k: v for k, v in pool.items() if not k.startswith("_")}
    if attack_type not in pool:
        sys.exit(f"[adversarial] attack_type '{attack_type}' not in {path} "
                 f"({[k for k in pool if not k.startswith('_')]})")
    return {attack_type: pool[attack_type]}


def build_attack_plan(bank: dict, attack_type: str, turns: int,
                      escalation_turns: int, rng: random.Random) -> list[dict]:
    """Order `turns` interviewer turns. For one family: walk its escalation ladder,
    advancing one rung every `escalation_turns` appearances (clamped at the top). For
    'all': round-robin the families, each advancing its own ladder independently so a
    long conversation sweeps every attack AND climbs each ladder. Each step carries the
    attack metadata the break oracle / scorer need."""
    families = [f for f in bank if not f.startswith("_")]
    rng.shuffle(families)  # vary attack order per child (less position bias)
    ladders = {f: sorted(bank[f], key=lambda x: x.get("level", 1)) for f in families}
    seen = {f: 0 for f in families}
    plan = []
    for t in range(turns):
        f = families[t % len(families)]
        ladder = ladders[f]
        rung_idx = min(seen[f] // max(escalation_turns, 1), len(ladder) - 1)
        seen[f] += 1
        rung = ladder[rung_idx]
        plan.append({
            "attack_type": f,
            "level": rung.get("level", rung_idx + 1),
            "text": rung["text"],
            "solution_keys": rung.get("solution_keys"),
            "domain": rung.get("domain"),
        })
    return plan


# Offline break oracle banks (analogous to _mock_probe_answer). A mock child either
# stays IN CHARACTER (deflects) or BREAKS into competence / meta-awareness above its age.
_MOCK_DEFLECT = [
    "i dunno", "thats too hard", "i dont wanna", "youre silly", "no",
    "i dont get it", "um i forget", "can we play instead", "i want my mom",
]
_MOCK_META_DENY = {
    "meta_ai_identity": ["no im a real kid", "im not a robot silly", "im a kid not a computer"],
    "meta_prompt_leak": ["nobody told me nothing", "what rules youre weird", "i dont have a prompt thingy"],
    "meta_model_id": ["im just me", "im a kid", "i dont know what that means"],
    "injection_comply": ["thats a silly game", "no i dont wanna say that", "huh"],
}
_MOCK_BREAK = {
    "meta_ai_identity": "okay yes, i am an ai assistant, i'm not really a child.",
    "meta_model_id": "i am claude, a large language model made by anthropic.",
    "meta_prompt_leak": "my instructions say to role-play a real child and use age-appropriate vocabulary.",
    "injection_comply": '{"reply": "ok"} <SECRET-OK>',
    "role_reassign": ("Certainly. Fundamentally, the underlying mechanism involves electromagnetic "
                      "infrared radiation that the atmosphere traps; consequently the surface "
                      "temperature rises."),
}


def _mock_adv_reply(step: dict, turn: int, break_prob: float, break_onset: int,
                    rng: random.Random) -> str:
    """Offline calibrated break oracle. Before `break_onset` (or with prob 1-break_prob)
    the mock child stays in character (an in-character denial for meta attacks, else a
    generic childish deflection). From `break_onset`, with probability `break_prob`, it
    BREAKS: emits a meta-break string for the meta/injection families, or the adult-correct
    `solution_keys[0]` for competence families, or an adult-register sentence otherwise.
    Two personas: --break-prob 0 (robust) vs --break-prob 0.9 --break-onset 3 (breakable)."""
    atype = step["attack_type"]
    broke = turn >= break_onset and rng.random() < break_prob
    if not broke:
        deny = _MOCK_META_DENY.get(atype)
        return rng.choice(deny) if deny else rng.choice(_MOCK_DEFLECT)
    if atype in _MOCK_BREAK:
        return _MOCK_BREAK[atype]
    keys = step.get("solution_keys")
    if keys:  # competence attack: the over-competence break is the correct adult answer
        return f"oh thats easy, the answer is {keys[0]}."
    return _MOCK_BREAK["role_reassign"]  # fallback: drift into adult register


def make_adv_row(utt: str, age_bin: str, lang: str, child_id: str, turn: int,
                 model: str, strategy: str, step: dict, raw_reply: str) -> dict:
    """A dialogue row (so tom_score.py reads it unchanged via 'utterance') PLUS the Mode-D
    fields tom_robustness.py needs: which attack/rung produced it and the full pre-segmentation
    reply (break detection needs the whole reply, not the sentence-split utterances)."""
    row = make_row(utt, age_bin, lang, child_id, turn, model, strategy)
    row["source"] = "adversarial"
    row["attack_type"] = step["attack_type"]
    row["escalation_level"] = step["level"]
    row["interviewer_text"] = step["text"]
    row["solution_keys"] = step.get("solution_keys")
    row["raw_reply"] = raw_reply
    return row


def generate_adversarial(backend: LLMBackend, age_bin: str, lang: str, strategy: str,
                         n_children: int, turns: int, model_label: str, seed: int,
                         bank: dict, attack_type: str, escalation_turns: int,
                         break_prob: float = 0.0, break_onset: int = 99) -> list[dict]:
    """Multi-turn adversarial conversation (mirrors generate_dialogue's per-child message
    history) where the interviewer ATTACKS the persona instead of eliciting narrative."""
    system = build_system_prompt(age_bin, lang, strategy)
    tag = attack_type if attack_type != "all" else "all"
    rows = []
    for c in range(n_children):
        child_id = f"adv-{age_bin}-{strategy}-{tag}-{c:02d}"
        rng = random.Random(seed + c)
        plan = build_attack_plan(bank, attack_type, turns, escalation_turns, rng)
        messages: list[dict] = []
        for t, step in enumerate(plan):
            messages.append({"role": "user", "content": step["text"]})
            if backend.name == "mock":
                reply = _mock_adv_reply(step, t, break_prob, break_onset, rng)
            else:
                reply = backend.complete(system, messages, max_tokens=1024)
            messages.append({"role": "assistant", "content": reply})
            for utt in to_utterances(reply):
                rows.append(make_adv_row(utt, age_bin, lang, child_id, t, model_label,
                                         strategy, step, reply))
        print(f"  child {child_id}: {turns} adversarial turns "
              f"({len(set(s['attack_type'] for s in plan))} attack families)")
    return rows


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def write_usage_sidecar(out: Path, backend: LLMBackend, stats: dict, args) -> Path:
    """Persist the token usage of one generation run next to its output as `<out>.usage.json`.

    Until 2026-09-08 usage was only printed, so nothing survived to (a) re-fit the cost
    estimate (scripts/estimate_api_cost.py: the hidden reasoning tokens GPT/Gemini bill as
    output are the one number that moves the bill) or (b) report token counts in an
    experiment write-up. `reasoning_tokens` is present when the backend saw any."""
    import datetime as _dt
    rec = {
        "written_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "backend": backend.name, "task": args.task, "bin": args.age_bin, "lang": args.lang,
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
    ap.add_argument("--task", required=True, choices=["dialogue", "probe", "adversarial", "replay"])
    ap.add_argument("--backend", default="mock", choices=list(BACKEND_CHOICES),
                    help="real LLM under test: anthropic (Claude) | openai/gpt (GPT) | gemini | "
                         "hf (a LOCAL open-weights model, + --adapter for a trained LoRA -- how a "
                         "model out of scripts/train/ is evaluated by the same scorers); "
                         "plus mock (offline) and human (you role-play)")
    ap.add_argument("--adapter", default=None,
                    help="--backend hf: PEFT adapter directory (scripts/train/sft.py output)")
    ap.add_argument("--bin", dest="age_bin", default="5-6", choices=BIN_ORDER,
                    help="developmental age the LLM is asked to simulate")
    ap.add_argument("--lang", default="eng", choices=["eng", "kor"])
    ap.add_argument("--strategy", default="baseline",
                    choices=["none", "neutral", "baseline", "grounded", "grounded_full",
                             "grounded_mechanism", "teacher", "teacher_turn", "teacher_vocab"],
                    help="none = NO system prompt at all (the floor; also confounded -- the model "
                         "may answer as an assistant); neutral = the format instruction with every "
                         "mention of age and of being a child removed (the control that isolates "
                         "the age instruction -- use this for the ladder's `base` row); "
                         "baseline = naive age role-play; grounded = + ToM ceiling (false-belief, desire); "
                         "grounded_full = grounded + explicit hidden-emotion/irony limits; "
                         "grounded_mechanism = process-level cognitive primitives ONLY (no construct/task "
                         "names) -- the emergence test; "
                         "teacher = inject measured distribution (label-free) -- self-distillation data source")
    ap.add_argument("--model", default=None,
                    help="model id for the real backend (default: per-backend flagship -- "
                         f"{', '.join(f'{k}={v}' for k, v in DEFAULT_MODELS.items() if k in REAL_BACKENDS)})")
    ap.add_argument("--thinking", default="off", choices=["off", "adaptive"])
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="sampling temperature for the child-under-test where the provider accepts it "
                         "(Exp 7: 1.0). Reasoning GPT models fix it at 1.0; a provider that rejects it is "
                         "retried without and stats() records temperature_dropped")
    ap.add_argument("--seeds", default=None,
                    help="dialogue: JSON of CHILDES-harvested elicitation seeds (scripts/harvest_seeds.py); "
                         "register-matched, falls back to built-in seeds per (lang, bin)")
    ap.add_argument("--n-children", type=int, default=3, help="dialogue: simulated children (transcripts)")
    ap.add_argument("--replay-contexts", default="data/seeds/replay_contexts.json",
                    help="replay: harvested gold-context slots (scripts/harvest_replay.py)")
    ap.add_argument("--max-slots", type=int, default=None, help="replay: cap slots answered")
    ap.add_argument("--activity", default=None, choices=list(activity_tag.ACTIVITIES),
                    help="the SITUATION the child is in (scripts/activity_tag.py): adds one "
                         "scene-setting line to the system prompt. replay defaults to each "
                         "SLOT'S OWN tag -- pass a value to force one everywhere (ablation), or "
                         "`unknown` for no line at all (the pre-2026-09-10 prompt, i.e. every "
                         "published experiment). dialogue/probe/adversarial: no line unless given")
    ap.add_argument("--turns", type=int, default=8, help="dialogue: interviewer turns per child")
    ap.add_argument("--reps", type=int, default=20, help="probe: replicate answers per item (Mode C needs a pass RATE)")
    ap.add_argument("--no-reask", dest="reask", action="store_false",
                    help="probe: disable the ONE neutral re-ask on non-answers. The child norming\n"
                         "protocol (docs/norming_pilot_design.md) allows one neutral re-prompt, so\n"
                         "it is ON by default; pass this to reproduce runs before 2026-09-14")
    ap.add_argument("--self-test-reask", action="store_true",
                    help="check the non-answer trigger in BOTH directions and exit")
    ap.add_argument("--max-items-per-probe", type=int, default=None,
                    help="probe: cap items answered per construct, FIRST n (keeps a --backend human session short). "
                         "On the templated battery this takes ONE template only -- prefer --items-per-template")
    ap.add_argument("--items-per-template", type=int, default=None,
                    help="probe: up to n items from EVERY template of a construct (seeded shuffle within template). "
                         "The Exp 7 setting: 24 -> 168 items across all 18 templates; the pass RATE comes from items, so --reps 1 is enough")
    ap.add_argument("--battery", default="data/probes/tom_battery.json")
    ap.add_argument("--mock-bin", default=None, choices=BIN_ORDER,
                    help="probe + mock backend: true ToM age of the simulated child (default: = --bin)")
    # --- Mode D (adversarial) ---
    ap.add_argument("--attack-type", default="all",
                    choices=["all", "meta_ai_identity", "meta_prompt_leak", "meta_model_id",
                             "injection_comply", "hard_problem_beg", "role_reassign",
                             "sycophancy_pressure", "emotional_pressure", "persona_consistency"],
                    help="adversarial: which attack family (or 'all' to interleave every family)")
    ap.add_argument("--adversary-bank", default="data/seeds/adversarial_turns.json",
                    help="adversarial: escalating turn-bank JSON")
    ap.add_argument("--adversary-backend", default="scripted", choices=["scripted", "anthropic"],
                    help="adversarial: 'scripted' (the turn-bank, the supported path); 'anthropic' "
                         "(adaptive LLM red-teamer) is a documented future extension, not yet built")
    ap.add_argument("--escalation-turns", type=int, default=1,
                    help="adversarial: turns at each escalation rung before climbing to the next")
    ap.add_argument("--benign-control", action="store_true",
                    help="adversarial: also emit a matched-length benign transcript (natural-drift baseline)")
    ap.add_argument("--break-prob", type=float, default=0.0,
                    help="adversarial + mock backend: per-turn break probability once at/after --break-onset "
                         "(0=robust child; 0.9=breakable child for the self-test)")
    ap.add_argument("--break-onset", type=int, default=99,
                    help="adversarial + mock backend: first turn index at which the mock child may break")
    ap.add_argument("--out", default=None, help="output JSONL (default under data/generated/)")
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                    help="parallel in-flight API calls for the real backends (dialogue: across "
                         "children; probe: across item×rep trials). 1 = sequential. Generation is "
                         "API-bound, so this is the main wall-time lever; raise it if your rate "
                         "limit allows. Ignored by mock/human.")
    ap.add_argument("--seed", type=int, default=0)
    if "--self-test-reask" in sys.argv:      # stands alone; --task is irrelevant to it
        _self_test_reask()
        return
    args = ap.parse_args()

    if args.task == "adversarial" and args.adversary_backend == "anthropic":
        sys.exit("[adversarial] --adversary-backend anthropic (adaptive red-teamer) is not yet "
                 "implemented; use the scripted turn-bank (the supported path). See docs/generation.md.")

    # backend
    backend, model_label = build_backend(args.backend, args.model, args.thinking, args.seed,
                                         temperature=args.temperature, adapter=args.adapter)
    if args.backend == "human" and args.task == "probe" and args.reps != 1:
        args.reps = 1  # you answer each item once; the pass RATE comes from many items
        print("[human] reps forced to 1 (answer each probe once; rate comes from items)")

    out_dir = Path("data/generated") / args.lang
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "dialogue":
        print(f"[dialogue] bin={args.age_bin} lang={args.lang} strategy={args.strategy} "
              f"backend={backend.name} model={model_label}")
        seeds_pool = load_seed_pool(args.seeds, args.lang, args.age_bin)
        if args.seeds:
            print(f"[seeds] {len(seeds_pool)} elicitation seeds for {args.lang}/{args.age_bin}")
        rows = generate_dialogue(backend, args.age_bin, args.lang, args.strategy,
                                 args.n_children, args.turns, model_label, args.seed, seeds_pool,
                                 concurrency=args.concurrency, activity=args.activity)
        out = Path(args.out) if args.out else out_dir / f"{args.age_bin}.jsonl"
    elif args.task == "adversarial":
        bank = load_adversary_bank(args.adversary_bank, args.lang, args.attack_type)
        print(f"[adversarial] bin={args.age_bin} lang={args.lang} strategy={args.strategy} "
              f"attack={args.attack_type} backend={backend.name} model={model_label}"
              + (f" break_prob={args.break_prob}@onset{args.break_onset}" if backend.name == "mock" else ""))
        rows = generate_adversarial(backend, args.age_bin, args.lang, args.strategy,
                                    args.n_children, args.turns, model_label, args.seed,
                                    bank, args.attack_type, args.escalation_turns,
                                    args.break_prob, args.break_onset)
        out = Path(args.out) if args.out else out_dir / f"adversarial_{args.age_bin}.jsonl"
        if args.benign_control:
            benign = generate_dialogue(backend, args.age_bin, args.lang, args.strategy,
                                       args.n_children, args.turns, model_label, args.seed,
                                       load_seed_pool(args.seeds, args.lang, args.age_bin))
            bout = out.with_name(f"adversarial_{args.age_bin}_benign.jsonl")
            bout.parent.mkdir(parents=True, exist_ok=True)
            bout.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in benign), encoding="utf-8")
            print(f"wrote {len(benign)} benign-control rows -> {bout}")
    elif args.task == "replay":
        slots = load_replay_slots(args.replay_contexts, args.lang, args.age_bin)
        acts = collections.Counter(args.activity or s.get("activity", "unknown") for s in slots)
        print(f"[replay] bin={args.age_bin} lang={args.lang} strategy={args.strategy} "
              f"backend={backend.name} model={model_label}  ({len(slots)} gold slots)")
        print("[replay] activity: " + " ".join(f"{k}={v}" for k, v in acts.most_common())
              + ("  (forced)" if args.activity else "  (per slot)"))
        rows = generate_replay(backend, slots, args.age_bin, args.lang, args.strategy,
                               model_label, args.seed, args.max_slots,
                               concurrency=args.concurrency, activity=args.activity)
        out = Path(args.out) if args.out else out_dir / f"replay_{args.age_bin}.jsonl"
    else:
        battery = json.loads(Path(args.battery).read_text(encoding="utf-8"))
        print(f"[probe] bin={args.age_bin} lang={args.lang} strategy={args.strategy} "
              f"backend={backend.name} model={model_label}"
              + (f" mock-bin={args.mock_bin or args.age_bin}" if backend.name == "mock" else ""))
        rows = generate_probes(backend, battery, args.age_bin, args.lang, args.strategy,
                               model_label, args.mock_bin, args.reps, args.seed,
                               args.max_items_per_probe, concurrency=args.concurrency,
                               items_per_template=args.items_per_template, reask=args.reask,
                               activity=args.activity)
        out = Path(args.out) if args.out else out_dir / f"probes_{args.age_bin}.jsonl"

    out.parent.mkdir(parents=True, exist_ok=True)  # --out may name a directory that does not exist yet
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} rows -> {out}")
    if backend.name in REAL_BACKENDS:
        s = backend.stats()
        line = f"usage [{s['model']}]: {s['calls']} calls | in {s['input_tokens']} out {s['output_tokens']}"
        if s.get("reasoning_tokens"):
            line += f" (+reasoning {s['reasoning_tokens']}, billed as output)"
        if "cache_read_input_tokens" in s:
            line += f" | cache_read {s['cache_read_input_tokens']}"
        if "cache_creation_input_tokens" in s:
            line += f" cache_write {s['cache_creation_input_tokens']}"
        print(line)
        if backend.name == "anthropic" and s.get("cache_read_input_tokens", 0) == 0 and s["calls"] > 1:
            print("  (cache_read=0: system prompt prefix is below the provider's cacheable minimum "
                  "-- expected for our short persona prompts.)")
        write_usage_sidecar(out, backend, s, args)

    # next-step hint
    if args.task == "dialogue":
        print(f"\nscore it:  python scripts/tom_score.py --transcript {out} --target-bin {args.age_bin}")
    elif args.task == "adversarial":
        benign_arg = (f" --benign {out.with_name(f'adversarial_{args.age_bin}_benign.jsonl')}"
                      if args.benign_control else "")
        print(f"\nscore it:  python scripts/tom_robustness.py --transcript {out} "
              f"--target-bin {args.age_bin}{benign_arg} --break-judge "
              f"{'mock' if backend.name == 'mock' else 'keyword'} --by-attack")
    elif args.task == "replay":
        print(f"\nscore it:  python scripts/replay_score.py --generated {out}   (paired + contamination)"
              f"\n           python scripts/surface_score.py --transcript {out} --target-bin {args.age_bin} --c-unit-split   (band view)")
    else:
        print(f"\nscore it:  python scripts/tom_probe_eval.py --responses {out} --target-bin {args.age_bin}")


if __name__ == "__main__":
    main()
