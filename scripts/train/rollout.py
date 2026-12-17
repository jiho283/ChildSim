"""M1 - the conversation that gets scored.

A rollout is a multi-turn dialogue between an ADULT SIMULATOR and the CHILD POLICY
(the model under training). It is seeded from a real CHILDES context to stay
on-distribution (so the discriminator reward is valid) and is checked for overlap with
the held-out ToM battery (so the battery stays held out). See design doc S8.

The adult simulator is a PROMPTED LLM (not a trained model): a bin-aware "warm adult"
persona, few-shot-anchored on REAL CHILDES adult turns (dialogue_seeds.json) so its
register matches the corpus, that rotates through naturalistic developmental themes
(feelings / wants / surprise / what-someone-thinks / jokes) WITHOUT ever posing the lab
battery. Its register can (and should) be checked with adult_validate.validate_adult.

Reuses generate.py verbatim: backends, build_system_prompt, to_utterances, make_row, seed/
replay loaders. The child's turns become `child_rows` (generate's row schema), consumed
unchanged by the scorers/reward.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SCRIPTS))
import generate  # noqa: E402

CHILD_MAX_TOKENS = 96
ADULT_MAX_TOKENS = 80

# arm (b): the prompt-side capacity constraint. The DECODING-level half now lives in
# policy_hf.HFPolicy(thinking=...): arm (a) = enable_thinking on + max_think_tokens budget,
# arm (b) = enable_thinking off = ZERO reasoning-token budget (Qwen3.5 chat template;
# no-op on models without the toggle, e.g. Gemma 4). train.py wires cfg.resolve_thinking()
# into the hf child. This block remains the prompt scaffold (also covers API/mock backends);
# AoA-gated decoding is still an open extension.
_ARM_B_BLOCK = (
    "\n\nThink the way a child this age really thinks: keep only ONE thing in mind at a "
    "time, reason about what is right in front of you (not what someone else might be "
    "thinking), and do not work out clever explanations. If a question needs holding two "
    "people's points of view at once, you simply can't yet — answer from your own view."
)

# Rotating naturalistic themes — the everyday situations in which a child's developmental
# level shows. These are the OPEN-WORLD superset the P1-P7 battery formalizes; the adult
# raises them conversationally, never as a test (keeps the battery held out).
_THEMES = [
    "how someone felt, or why they felt that way",
    "something surprising or unexpected that happened",
    "what someone wanted — or didn't want",
    "what another person thought, knew, or didn't know",
    "a little joke, or something silly someone said",
    "what they did, and what happened next",
]

_ADULT_SYSTEM_TMPL = (
    "You are a warm, familiar grown-up (a parent or teacher) chatting WITH a {age_label} "
    "child in ordinary everyday conversation — not an interview, not a lesson. Talk the way "
    "the real grown-up turns below talk to children this age: short, plain, warm, and "
    "contingent on what the child just said. Reply in ONE or two short sentences, then stop.\n"
    "Real grown-up turns to children this age (match this register and length):\n{examples}\n"
    "Keep the conversation going, and when it feels natural, gently bring up {theme} — the "
    "ordinary stuff of a child's day. But NEVER quiz the child, NEVER explain or correct an "
    "answer, NEVER mention being an AI or a model. Just be a real person talking with a kid."
)

# used only when no register-matched seeds are available for a bin
_FALLBACK_SEEDS = [
    "Hi! What did you do today?", "Ooh, tell me more about that.",
    "How did that make you feel?", "What happened next?",
    "Who were you playing with?", "And then what did they say?",
]


def apply_arm(system: str, arm: str, age_bin: str) -> str:
    """arm 'a' = high-capacity reasoner, no prompt constraint (passthrough; on an hf child
    it also gets a budgeted thinking block — see policy_hf).
    arm 'b' = capacity-limited reasoning: this prompt scaffold + (hf child) thinking OFF
    at decode time = zero reasoning-token budget."""
    if arm == "a":
        return system
    return system + _ARM_B_BLOCK


def _invert(history: list[dict]) -> list[dict]:
    """Child-perspective history (adult=user, child=assistant) -> adult-perspective."""
    flip = {"user": "assistant", "assistant": "user"}
    return [{"role": flip[m["role"]], "content": m["content"]} for m in history]


def _age_label(age_bin: str) -> str:
    prof = getattr(generate, "BIN_PROFILES", {}).get(age_bin, {})
    return prof.get("age_label") or f"{age_bin}-year-old"


class ChildPolicy:
    """The model under training, wrapped over a generate.py backend."""

    def __init__(self, backend, model_label: str, arm: str, strategy: str):
        self.backend, self.model_label, self.arm, self.strategy = backend, model_label, arm, strategy

    def turn(self, history: list[dict], age_bin: str, lang: str,
             activity: str | None = None) -> str:
        """`activity` is the register tag of the replay slot this rollout was seeded from
        (scripts/activity_tag.py), so the child is conditioned exactly as it was in SFT.
        CAVEAT: only the OPENER is that slot's; after it the adult simulator improvises and
        the register drifts toward generic adult-child chat, so the tag describes the start
        of the conversation, not all of it. `adult_validate.py` is where that gap is measured."""
        system = apply_arm(generate.build_system_prompt(age_bin, lang, self.strategy, activity),
                           self.arm, age_bin)
        return self.backend.complete(system, history, max_tokens=CHILD_MAX_TOKENS)


class AdultSimulator:
    """Bin-aware elicitor: a warm-adult persona few-shot-anchored on real CHILDES adult
    turns (so its register matches the corpus), rotating naturalistic developmental themes.
    Validate it with adult_validate.validate_adult before trusting the reward."""

    def __init__(self, backend, seeds_by_bin: dict[str, list[str]] | None = None):
        self.backend = backend
        self.seeds_by_bin = seeds_by_bin or {}

    def pool(self, age_bin: str) -> list[str]:
        return self.seeds_by_bin.get(age_bin) or _FALLBACK_SEEDS

    def _examples(self, age_bin: str, k: int, rng: random.Random) -> str:
        pool = self.pool(age_bin)
        ex = rng.sample(pool, min(k, len(pool)))
        return "\n".join(f'  - "{e}"' for e in ex)

    def system(self, age_bin: str, turn_idx: int, rng: random.Random) -> str:
        return _ADULT_SYSTEM_TMPL.format(
            age_label=_age_label(age_bin),
            examples=self._examples(age_bin, 6, rng),
            theme=_THEMES[turn_idx % len(_THEMES)])

    def opening(self, seed_context: dict | None, age_bin: str, rng: random.Random) -> str:
        """Replay-seeded opener: the last real ADULT line of a CHILDES prefix (maximally
        on-distribution). Falls back to a register-matched seed."""
        if seed_context:
            ctx = seed_context.get("context") or seed_context.get("history") or []
            for m in reversed(ctx):
                role, txt = m.get("role"), (m.get("text") or m.get("content"))
                if role in ("adult", "user") and txt:
                    return txt
        return rng.choice(self.pool(age_bin))

    def turn(self, history: list[dict], age_bin: str, lang: str, turn_idx: int,
             rng: random.Random) -> str:
        return self.backend.complete(self.system(age_bin, turn_idx, rng),
                                     _invert(history), max_tokens=ADULT_MAX_TOKENS)


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.lower().split()), set(b.lower().split())
    return len(sa & sb) / len(sa | sb) if (sa or sb) else 0.0


def battery_contaminated(text: str, battery_terms: list[str], thresh: float = 0.6) -> bool:
    """Held-out guard: drop a turn that paraphrases a battery item (design doc S8 #2)."""
    return any(_jaccard(text, t) >= thresh for t in battery_terms)


def rollout_conversation(adult: AdultSimulator, child: ChildPolicy, age_bin: str, lang: str,
                         turns: int, *, child_id: str, seed: int,
                         seed_context: dict | None = None,
                         battery_terms: list[str] | None = None) -> dict:
    """One adult<->child conversation. Returns the child-perspective transcript plus
    `child_rows` (all child utterances, generate row schema) and `turn_rows`
    (per-turn row lists, for the drift term)."""
    rng = random.Random(seed)
    history: list[dict] = [{"role": "user", "content": adult.opening(seed_context, age_bin, rng)}]
    child_rows: list[dict] = []
    turn_rows: list[list[dict]] = []

    activity = (seed_context or {}).get("activity")
    for t in range(turns):
        reply = child.turn(history, age_bin, lang, activity)
        history.append({"role": "assistant", "content": reply})
        rows_t = [generate.make_row(u, age_bin, lang, child_id, t, child.model_label, child.strategy)
                  for u in generate.to_utterances(reply)]
        child_rows.extend(rows_t)
        turn_rows.append(rows_t)
        if t < turns - 1:
            adv = adult.turn(history, age_bin, lang, turn_idx=t, rng=rng)
            if battery_terms and battery_contaminated(adv, battery_terms):
                adv = rng.choice(adult.pool(age_bin))  # resample off the battery
            history.append({"role": "user", "content": adv})

    return {"child_id": child_id, "age_bin": age_bin, "lang": lang,
            "history": history, "child_rows": child_rows, "turn_rows": turn_rows}


# --------------------------------------------------------------------------- #
# seed / context loading helpers (graceful if files are absent)
# --------------------------------------------------------------------------- #
def load_seeds_by_bin(cfg) -> dict[str, list[str]]:
    """Real CHILDES adult turns per bin (dialogue_seeds.json) for few-shot register
    anchoring + the contamination resample pool. {} (-> fallback openers) if absent."""
    out: dict[str, list[str]] = {}
    for b in cfg.bins:
        try:
            pool = generate.load_seed_pool(cfg.dialogue_seeds, cfg.lang, b)
            if pool:
                out[b] = pool
        except Exception:  # noqa: BLE001 - seeds are optional
            continue
    # TRAIN-side gap: 9-10 in the TRAIN split is 100% OCSC, whose adult turns are task-battery
    # prompts and are excluded from the seed pool (harvest_seeds --exclude-corpus OCSC), so the
    # bin has NO register-matched adult seeds. Borrow the nearest younger bin's pool rather than
    # fall to the generic openers -- and say so, because it means the 9-10 adult register is 7-8's.
    order = ["2-3", "4", "5-6", "7-8", "9-10"]
    for b in cfg.bins:
        if b not in out:
            younger = [x for x in order[:order.index(b)] if x in out] if b in order else []
            if younger:
                out[b] = out[younger[-1]]
                print(f"[rollout] no adult seeds for bin {b} (TRAIN side has none outside OCSC) -> "
                      f"borrowing {younger[-1]}'s pool; the adult register for {b} is NOT bin-matched")
    if not out:
        print("[rollout] dialogue seeds unavailable; adult simulator uses fallback openers")
    return out


def load_replay_contexts(cfg, age_bin: str) -> list[dict]:
    """Real CHILDES prefixes for replay-seeded starts; [] if unavailable (-> free-seeded)."""
    try:
        return generate.load_replay_slots(cfg.replay_contexts, cfg.lang, age_bin)
    except SystemExit:
        return []
    except Exception:  # noqa: BLE001
        return []
