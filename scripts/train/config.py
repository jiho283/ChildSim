"""Run configuration for the child-LLM training backbone.

One dataclass = the single source of truth for a training run, so every module
(reward, rollout, trainer, eval, sft) reads the same paths/weights/bins. Paths resolve
relative to the repo root so the package is runnable from anywhere.

Data-side invariants (2026-09-10, docs/child_llm_training_plan_2026-09.md):
  * EVERYTHING the training loop reads comes from the TRAIN corpora (data/processed_v3/train):
    reward bands, adult-simulator few-shot seeds, rollout openers, SFT pairs. The TEST side
    (data/processed_v3/test = the PRODUCTION bands the scorers use) is evaluation material;
    a reward that looks at TEST statistics makes the TEST evaluation circular. __post_init__
    refuses TEST paths. (Corrected 2026-09-10 -- an earlier version of this file pointed the
    reward at the production/TEST bands.)
  * Known cost of TRAIN bands: school-age TRAIN is 90%+ OCSC (interview register), so the
    reward pushes toward interview-style answers; the resulting corpus-transfer penalty shows
    up honestly in the TEST evaluation instead of being hidden (docs/data/mlu.md 7.5).
  * The ToM battery is held out: it appears only in eval_transfer.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

# repo root = .../childsim ; this file is .../childsim/scripts/train/config.py
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from paths import PRODUCTION_NORMS_DIR, SPLIT_DIR  # noqa: E402

# TRAIN-side bands = the reward's yardstick. PRODUCTION (= TEST) bands are for EVALUATION only.
TRAIN_NORMS_DIR = f"{SPLIT_DIR}/train"

# conversation-only production bins (11-12 dropped; see docs/norms.md)
DEFAULT_BINS = ["2-3", "4", "5-6", "7-8", "9-10"]

# --------------------------------------------------------------------------- #
# Model presets — the recommended open-weights, locally-trainable child models
# (2026-07 model-selection discussion). Keys are launcher/CLI names; child_model
# is the EXACT HF hub id (verified against the hub API 2026-07-05). All Apache-2.0.
#
#   qwen3.5-*   dense capacity ladder 0.8B->27B, one family/tokenizer/recipe ->
#               the capacity axis reads clean. Native chat-template thinking
#               toggle => arm (a)/(b) becomes a DECODING-level reasoning-budget
#               contrast (see policy_hf.HFPolicy(thinking=...)).
#   gemma-4-*   cross-family control (different pretraining distribution).
#               No thinking toggle (enable_thinking is ignored by its template);
#               arms differ by prompt scaffold + think budget only.
#
# Memory. `vram_gb` = the single-GPU budget the bf16-LoRA recipe needs (weights + LoRA
# states + grad-ckpt activations + a G=8 rollout KV cache; ~1.6x the bf16 weights).
# `qlora_below_gb`: on a GPU with less than this, the launcher/CLI switch the preset to
# 4-bit NF4 QLoRA automatically (bitsandbytes) -- that is how 27B fits a 48GB A6000.
#   A100-80GB : everything bf16-LoRA except gemma-4-31b (QLoRA by default)
#   A6000-48GB: <=12B bf16-LoRA; 27B and 31B -> QLoRA (auto)
# --------------------------------------------------------------------------- #
MODEL_PRESETS: dict[str, dict] = {
    "qwen3.5-0.8b": {"child_model": "Qwen/Qwen3.5-0.8B", "vram_gb": 6},
    "qwen3.5-2b":   {"child_model": "Qwen/Qwen3.5-2B", "vram_gb": 10},
    "qwen3.5-4b":   {"child_model": "Qwen/Qwen3.5-4B", "vram_gb": 16},
    "qwen3.5-9b":   {"child_model": "Qwen/Qwen3.5-9B", "vram_gb": 32},
    "qwen3.5-27b":  {"child_model": "Qwen/Qwen3.5-27B", "gradient_checkpointing": True,
                     "vram_gb": 72, "qlora_below_gb": 70},
    "gemma-4-12b":  {"child_model": "google/gemma-4-12B-it", "gradient_checkpointing": True,
                     "vram_gb": 42},
    "gemma-4-31b":  {"child_model": "google/gemma-4-31B-it", "qlora": True,
                     "gradient_checkpointing": True, "vram_gb": 40},

    # --- THIS BOX (2026-09-11): 8x RTX A6000 48GB --
    # The qwen3.5-* ladder above is the real Qwen3.5 dense line (0.8B/2B/4B/9B/27B, verified
    # against the hub 2026-09-11) and is what we train: start at 0.8B and climb. 0.8B/2B/4B/9B
    # are pulled into the NFS cache; 27B needs QLoRA on a 48GB card (resolve_preset flips it).
    # Qwen3.5 is model_type `qwen3_5` -> needs transformers >= 5.x, which is why training and
    # vLLM eval run in the dedicated `childsim` conda env, not `ysllama` (transformers 4.52).
    # The qwen3-* entries are the older Qwen3 line, kept because they load on transformers 4.52
    # (`Qwen3-4B` is cached weights-only, so the usable 4B there is Instruct-2507).
    "qwen2.5-1.5b":     {"child_model": "Qwen/Qwen2.5-1.5B-Instruct", "vram_gb": 8},
    "qwen3-4b":         {"child_model": "Qwen/Qwen3-4B-Instruct-2507", "vram_gb": 16},
    "qwen3-8b":         {"child_model": "Qwen/Qwen3-8B", "vram_gb": 30},
    "qwen3-14b":        {"child_model": "Qwen/Qwen3-14B", "gradient_checkpointing": True,
                         "vram_gb": 44},
    "qwen3.6-27b":      {"child_model": "Qwen/Qwen3.6-27B", "gradient_checkpointing": True,
                         "vram_gb": 72, "qlora_below_gb": 70},
}


def resolve_preset(name: str, vram_gb: float | None) -> dict:
    """Preset dict adjusted for the GPU actually present: flips `qlora` on when the card is
    below the preset's `qlora_below_gb`, and records the decision under `_note` so the run
    summary says which recipe ran. `vram_gb=None` (no GPU info) returns the preset as is."""
    p = dict(MODEL_PRESETS[name])
    p.pop("vram_gb", None)
    below = p.pop("qlora_below_gb", None)
    if vram_gb is not None and below is not None and vram_gb < below and not p.get("qlora"):
        p["qlora"] = True
        p["gradient_checkpointing"] = True
        p["_note"] = (f"{name}: GPU has {vram_gb:.0f}GB < {below}GB -> bf16-LoRA does not fit, "
                      f"switched to 4-bit QLoRA (NF4). Report this recipe, not 'bf16 LoRA'.")
    return p


def _p(*parts: str) -> str:
    return str(REPO_ROOT.joinpath(*parts))


@dataclass
class TrainConfig:
    # --- what / who ---
    lang: str = "eng"
    bins: list[str] = field(default_factory=lambda: list(DEFAULT_BINS))
    arm: str = "b"                  # 'a' = high-capacity reasoner; 'b' = capacity-limited (see rollout.apply_arm)
    strategy: str = "baseline"      # child system-prompt strategy (generate.build_system_prompt)

    # --- backends (generate.build_backend names: mock|anthropic|gpt|gemini) ---
    child_backend: str = "mock"
    child_model: str | None = None
    adapter: str | None = None      # PEFT adapter dir to WARM-START from (e.g. the Stage-2 SFT output)
    adult_backend: str = "mock"
    adult_model: str | None = None

    # --- reward model ---
    discriminator: str = "surface"  # surface | marker | mock | learned  (reward.make_predictor)
    # composite reward:  R = w_disc*disc + w_band*band - w_drift*drift  ( - beta_kl*KL in trainer )
    # ONE TERM AT A TIME (2026-09-10): stage 1 = disc only. Turn a term on only after a run with the
    # previous reward showed the failure it fixes, and say why in reward_notes (lands in run_summary).
    w_disc: float = 1.0
    w_band: float = 0.0              # off until needed (surface guardrail)
    w_drift: float = 0.0             # off until needed (per-turn persona drift)
    reward_notes: str = ""           # WHY the non-default terms are on, e.g. "band on: stage-1 run X went to MLU 9"
    beta_kl: float = 0.02            # KL-to-reference leash in the GRPO loss
    grpo_clip: float = 0.2           # PPO/GRPO ratio clip epsilon
    grpo_inner_epochs: int = 1       # optimizer passes per sampled group
    lr: float = 1e-5                 # policy learning rate (hf child)

    # --- hf child policy (policy_hf.HFPolicy; ignored on API/mock backends) ---
    lora: bool = True                # LoRA adapters; ref = adapters-DISABLED base (no 2nd copy)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    qlora: bool = False              # 4-bit NF4 base (bitsandbytes) under LoRA; implies lora
    gradient_checkpointing: bool = False
    thinking: str = "auto"           # auto|on|off — Qwen3.5 thinking toggle at decode time;
    #                                  auto: arm a -> on (reasoning budget), arm b -> off (zero budget)
    max_think_tokens: int = 256      # extra decode cap for the <think> block when thinking is on
    max_new_tokens: int = 64         # one child turn
    device: str | None = None        # cuda|cpu|None(auto); grid launcher pins CUDA_VISIBLE_DEVICES
    save_policy: bool = True         # save adapter/weights to out_dir/policy_final after training

    # --- rollout / RL ---
    turns: int = 4                  # child turns per conversation
    group_size: int = 8             # GRPO group (rollouts sharing a context, scored relative to each other)
    steps: int = 50                 # optimizer steps
    eval_every: int = 10            # run transfer eval every N steps (0 = only at end)
    eval_reps: int = 1              # reps per probe item in the transfer eval (items are the replicates)
    eval_items_per_template: int = 8  # transfer eval size: 18 templates x N items per bin (0 = whole battery)
    eval_judge: str = "mock"        # mock (keyword approximation, offline) | llm (real judge for P4/P6)
    eval_judge_backend: str = "gemini"
    adult_validate_n: int = 40      # adult turns sampled for the register-validation check
    seed: int = 0

    # --- data / artifacts: ALL TRAIN side (see module docstring) ---
    norms_path: str = _p(*TRAIN_NORMS_DIR.split("/"), "norms", "eng.json")          # reward surface bands
    tom_norms_path: str = _p(*TRAIN_NORMS_DIR.split("/"), "norms", "eng_tom.json")  # reward marker bands (build: tom_markers.py --processed-dir data/processed_v3/train)
    replay_contexts: str = _p("data", "train_sft", "dev_replay_contexts.json")   # rollout openers, on-distribution
    dialogue_seeds: str = _p("data", "seeds", "dialogue_seeds_train.json")       # adult few-shot anchors harvested from TRAIN corpora
    sft_dir: str = _p("data", "train_sft")                                       # sft/eng/*.jsonl + dev/eng/*.jsonl
    # battery is HELD OUT of training; used only by eval_transfer (M4).
    battery_path: str = _p("data", "probes", "tom_battery_generated.json")
    out_dir: str = _p("data", "train_runs")

    def __post_init__(self) -> None:
        if self.arm not in ("a", "b"):
            raise ValueError(f"arm must be 'a' or 'b', got {self.arm!r}")
        if self.thinking not in ("auto", "on", "off"):
            raise ValueError(f"thinking must be auto|on|off, got {self.thinking!r}")
        if self.eval_judge not in ("mock", "llm"):
            raise ValueError(f"eval_judge must be mock|llm, got {self.eval_judge!r}")
        if self.qlora:
            self.lora = True  # a 4-bit base is not trainable directly; adapters carry the update
        for b in self.bins:
            if b not in DEFAULT_BINS:
                raise ValueError(f"bin {b!r} not in production bins {DEFAULT_BINS}")
        # guards: nothing the training loop reads may come from the TEST side
        if "replay_contexts_v2test" in self.replay_contexts or "/seeds/replay_contexts" in self.replay_contexts:
            raise ValueError(
                "replay_contexts points at an EVALUATION seed file; training must be seeded from the "
                "TRAIN side (data/train_sft/dev_replay_contexts.json). See docs/data/sft_corpus.md.")
        test_dir = str(REPO_ROOT / PRODUCTION_NORMS_DIR)
        for name in ("norms_path", "tom_norms_path"):
            if str(getattr(self, name)).startswith(test_dir):
                raise ValueError(
                    f"{name} points at the TEST/production bands ({PRODUCTION_NORMS_DIR}); a reward that "
                    f"reads TEST statistics makes the TEST evaluation circular. Use {TRAIN_NORMS_DIR}/norms/.")
        if self.dialogue_seeds.endswith("dialogue_seeds.json"):
            raise ValueError(
                "dialogue_seeds.json was harvested from the TEST/band corpora (Gleason, Wells, Fletcher, HSLLD ...); "
                "the adult simulator must be anchored on TRAIN adult turns: data/seeds/dialogue_seeds_train.json "
                "(harvest_seeds.py --processed-dir data/processed_v3/train ...).")

    def resolve_thinking(self) -> bool:
        """auto: arm (a) thinks (budgeted reasoning), arm (b) doesn't (zero reasoning budget)."""
        return {"auto": self.arm == "a", "on": True, "off": False}[self.thinking]
