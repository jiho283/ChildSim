"""The chat-prompt formatter shared by training, generation and steering, and the trainable LoRA / QLoRA model sft.py uses.

  format_prompt   (system, child-perspective messages) -> one prompt string ending where the child's turn begins,
                  through the tokenizer's chat template with Qwen3.5's thinking toggle
  think_markers   how a reasoning trace continues a thinking prompt (open, close, empty block)
  HFPolicy        base model + LoRA adapters (QLoRA: a 4-bit NF4 base), with an AdamW optimizer on the adapter weights

torch / transformers / peft / bitsandbytes are imported only when HFPolicy is built.
"""
from __future__ import annotations

from pathlib import Path


def think_markers(tokenizer) -> tuple[str, str, str]:
    """(open, close, empty) for a reasoning trace in Qwen3.5's own channel, as a continuation of
    format_prompt(..., thinking=True): the thinking prompt already ends `<think>\\n`, so a trace is `{trace}\\n</think>\\n\\n`
    and an empty block is `\\n</think>\\n\\n`."""
    return ("", "\n</think>\n\n", "\n</think>\n\n")


def format_prompt(tokenizer, system: str, messages: list[dict], thinking: bool | None) -> str:
    """(system, child-perspective messages) -> ONE prompt string ending where the child's turn begins (the chat
    template with the generation prompt; `thinking` sets Qwen3.5's enable_thinking, None leaves the template default).

    sft.py builds its training prompts with THIS function, so the adapter sees exactly the string generation feeds it."""
    msgs = [{"role": "system", "content": system}] + messages
    kw = {} if thinking is None else {"enable_thinking": thinking}
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


class HFPolicy:
    """Trainable local model for sft.py: ONE base with LoRA adapters (optimizer states only on adapter params);
    qlora=True loads the base in 4-bit NF4 (bitsandbytes) under bf16 adapters."""

    def __init__(self, model_name: str, *, device: str | None = None, lr: float = 1e-5,
                 lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05, qlora: bool = False,
                 gradient_checkpointing: bool = False,
                 lora_target_modules: str | list[str] | None = None,
                 lora_exclude_modules: str | list[str] | None = None):
        """`lora_target_modules` / `lora_exclude_modules`: comma-separated names (or lists), default
        "all-linear" / nothing. Needed for the hybrid Qwen3.5 models: 18 of 24 layers are
        `linear_attn` (gated-delta, not attention) and the checkpoint also carries an `mtp`
        speculative head and a `visual` tower -- "all-linear" puts adapters on all of them, and
        vLLM can only SERVE LoRA on the standard q/k/v/o + gate/up/down projections, so the
        eval-side constraint decides the training-side target set."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.qlora = bool(qlora)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if str(self.device).startswith("cuda") else torch.float32
        load_kw: dict = {}
        if self.qlora:
            from transformers import BitsAndBytesConfig  # needs bitsandbytes at load time
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
            load_kw["device_map"] = {"": self.device}
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **load_kw)
        except TypeError:  # transformers < 4.56 spelling
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **load_kw)
        if not self.qlora:
            self.model = self.model.to(self.device)

        if self.qlora:
            self.model = prepare_model_for_kbit_training(
                self.model, use_gradient_checkpointing=gradient_checkpointing)
        elif gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()  # peft + checkpointing need input grads

        def _mods(v):
            if v is None:
                return None
            return [m.strip() for m in v.split(",") if m.strip()] if isinstance(v, str) else list(v)

        tgt = _mods(lora_target_modules) or "all-linear"
        if isinstance(tgt, list) and len(tgt) == 1 and tgt[0] == "all-linear":
            tgt = "all-linear"
        kw = {"exclude_modules": _mods(lora_exclude_modules)} if lora_exclude_modules else {}
        self.model = get_peft_model(self.model, LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=tgt, task_type="CAUSAL_LM", **kw))

        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=lr)

    def stats(self) -> dict:
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        return {"device": str(self.device), "model": self.model_name, "qlora": self.qlora,
                "trainable_params": trainable, "total_params": total}

    def save(self, out_dir: str) -> str:
        """Save the LoRA adapter (MBs; reload with peft over the base) and the tokenizer."""
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(p))
        self.tokenizer.save_pretrained(str(p))
        return str(p)
