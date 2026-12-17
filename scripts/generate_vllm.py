#!/usr/bin/env python3
"""Replay prompt and row helpers for local models (imported by scripts/steer/form_steer.py and
scripts/paper/transplant.py).

build_prompts turns replay slots into chat-template prompts that end where the child turn begins;
rows_from_output turns one generated turn into replay rows. Both reuse generate.py's prompt builder
and row format, so a file written from these rows reads the same as one written by
`generate.py --task replay`.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE / "train"))
import generate  # noqa: E402
from policy_hf import format_prompt  # noqa: E402


def build_prompts(tok, slots, age_bin, lang, strategy, activity, thinking=False):
    """-> (prompts, slots_used). One prompt per slot, ending where the child turn begins.

    `activity` overrides every slot's own scene tag when it is not None. `thinking` opens the
    reasoning channel (Qwen3.5's template pre-closes an empty block when it is off)."""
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
    """One generated child turn -> replay rows (one per utterance), paired with the slot's real child turn."""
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
