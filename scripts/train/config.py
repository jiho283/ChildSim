"""Model presets and the repo root for scripts/train/sft.py."""
from __future__ import annotations

from pathlib import Path

# repo root = .../childsim ; this file is .../childsim/scripts/train/config.py
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# age bins of the SFT corpus
DEFAULT_BINS = ["2-3", "4", "5-6", "7-8", "9-10"]

# The Qwen3.5 sizes the paper trains (exact HF hub ids). `qlora_below_gb`: on a GPU with less memory than this the preset
# switches to 4-bit NF4 QLoRA (bitsandbytes) -- that is how 27B fits a 48 GB card.
MODEL_PRESETS: dict[str, dict] = {
    "qwen3.5-2b":   {"child_model": "Qwen/Qwen3.5-2B"},
    "qwen3.5-4b":   {"child_model": "Qwen/Qwen3.5-4B"},
    "qwen3.5-9b":   {"child_model": "Qwen/Qwen3.5-9B"},
    "qwen3.5-27b":  {"child_model": "Qwen/Qwen3.5-27B", "gradient_checkpointing": True, "qlora_below_gb": 70},
}


def resolve_preset(name: str, vram_gb: float | None) -> dict:
    """Preset dict adjusted for the GPU actually present: flips `qlora` on when the card is
    below the preset's `qlora_below_gb`, and records the decision under `_note` so the run
    summary says which recipe ran. `vram_gb=None` (no GPU info) returns the preset as is."""
    p = dict(MODEL_PRESETS[name])
    below = p.pop("qlora_below_gb", None)
    if vram_gb is not None and below is not None and vram_gb < below and not p.get("qlora"):
        p["qlora"] = True
        p["gradient_checkpointing"] = True
        p["_note"] = (f"{name}: GPU has {vram_gb:.0f}GB < {below}GB -> bf16-LoRA does not fit, "
                      f"switched to 4-bit QLoRA (NF4). Report this recipe, not 'bf16 LoRA'.")
    return p
