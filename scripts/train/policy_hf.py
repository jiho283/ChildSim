"""Local Hugging Face causal-LM policy — the TRAINABLE child for real GRPO.

API backends (Claude/GPT/Gemini) cannot be RL-trained: no logprobs, no gradients, no weight
updates. So the trainable child policy must be a local model. This wraps one as an
LLMBackend-compatible object (duck-typed `.name`/`.complete`/`.stats`, so it drops into the
rollout + generate harness unchanged) AND exposes the completion-logprob scoring that the
GRPO loss needs, plus a frozen reference for the KL term and an optimizer.

Training modes (memory on one A100-80GB; weights dominate — rollouts are short):
  full-param (lora=False)  two bf16 copies (policy + frozen ref) + AdamW states
                           -> ~0.8B-2B models.
  LoRA       (lora=True)   ONE base + small adapters; the frozen reference is the SAME
                           base with adapters DISABLED (`disable_adapter()`), so no second
                           copy and optimizer states only on adapter params
                           -> dense ~27B bf16.
  QLoRA      (qlora=True)  4-bit NF4 base (bitsandbytes) + bf16 LoRA adapters
                           -> dense ~31B+.

Arm (a)/(b) at DECODE time (the "real capacity limit" hook rollout.apply_arm points at):
  thinking=True   Qwen3.5 chat-template `enable_thinking` on + `max_think_tokens` extra
                  decode budget for the <think> block (stripped from the visible turn).
  thinking=False  enable_thinking off -> ZERO reasoning-token budget.
  Models without the toggle (Gemma 4) ignore `enable_thinking` in their template; for them
  the arms differ by the prompt scaffold only.

Optional deps (the rest of childsim has no torch dependency; imports are gated):
    pip install torch transformers        # base
    pip install peft                      # LoRA / QLoRA
    pip install bitsandbytes              # QLoRA 4-bit quantization
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SCRIPTS))

try:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    _HAVE_TORCH = True
except Exception:  # noqa: BLE001 - torch is an optional training dep
    _HAVE_TORCH = False

try:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    _HAVE_PEFT = True
except Exception:  # noqa: BLE001 - peft is an optional training dep
    _HAVE_PEFT = False


def have_torch() -> bool:
    return _HAVE_TORCH




def think_markers(tokenizer) -> tuple[str, str, str]:
    """(open, close, empty) for a reasoning trace in the model family's OWN channel, as a continuation of
    format_prompt(..., thinking=True):
      Qwen3.5  the thinking prompt already ends `<think>\n`  -> ("", "\n</think>\n\n", "\n</think>\n\n")
      gemma-4  the prompt ends `<|turn>model\n`; a trace is `<|channel>thought\n{t}\n<channel|>` and the template's own
               no-thinking form is `<|channel>thought\n<channel|>`  -> that open / close / empty."""
    cached = getattr(tokenizer, "_childsim_think_markers", None)
    if cached is None:                        # get_vocab() rebuilds a 150k-260k dict: once per tokenizer, not per example
        cached = (("<|channel>thought\n", "\n<channel|>", "<|channel>thought\n<channel|>") if "<|channel>" in tokenizer.get_vocab()
                  else ("", "\n</think>\n\n", "\n</think>\n\n"))
        try:
            tokenizer._childsim_think_markers = cached
        except Exception:  # noqa: BLE001
            pass
    return cached


def format_prompt(tokenizer, system: str, messages: list[dict], thinking: bool | None) -> str:
    """(system, child-perspective messages) -> ONE prompt string ending where the child's
    turn begins. Uses the tokenizer's chat template when available (passing the thinking
    toggle through -- templates without it, e.g. Gemma 4, ignore the extra variable), else
    a plain role-tagged fallback (works on bare base models too).

    Module-level on purpose: sft.py builds its training prompts with THIS function, so the
    SFT'd adapter sees exactly the string GRPO rollouts and the transfer eval will feed it."""
    if getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "system", "content": system}] + messages
        kw = {} if thinking is None else {"enable_thinking": thinking}
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        except Exception:  # noqa: BLE001 - e.g. a template that rejects the system role
            pass
    parts = [f"[system] {system}"]
    for m in messages:
        who = "Child" if m["role"] == "assistant" else "Grown-up"
        parts.append(f"{who}: {m['content']}")
    parts.append("Child:")
    return "\n".join(parts)


class _AdapterDisabledRef:
    """Sentinel for the frozen reference in LoRA mode: logprobs are computed on the SAME
    base weights with the adapters disabled — no second model copy in memory."""

    def __init__(self, policy: "HFPolicy"):
        self.policy = policy


class HFPolicy:
    """Trainable local-model child policy. `complete()` generates a turn (used by rollout /
    generate); `completion_logprobs()` scores logπ(turn | context) under the policy or the
    frozen reference (used by grpo.grpo_update)."""

    name = "hf"

    # generate.py's LLMBackend interface keys concurrency/logging off `.name`; a local
    # model runs one call at a time, like mock.
    name = "hf"

    def __init__(self, model_name: str, *, device: str | None = None, lr: float = 1e-5,
                 max_new_tokens: int = 64, temperature: float = 1.0,
                 lora: bool = False, lora_r: int = 16, lora_alpha: int = 32,
                 lora_dropout: float = 0.05, qlora: bool = False,
                 gradient_checkpointing: bool = False,
                 thinking: bool | None = None, max_think_tokens: int = 256,
                 adapter_path: str | None = None,
                 lora_target_modules: str | list[str] | None = None,
                 lora_exclude_modules: str | list[str] | None = None,
                 lora_layers: list[int] | None = None):
        """`adapter_path`: a saved PEFT adapter dir (e.g. sft.py's output) to WARM-START
        from -- the Stage-2 -> Stage-4 handoff. It is loaded trainable on top of the base;
        the KL reference is still the adapters-DISABLED base, so KL is measured from the
        pretrained model, not from the SFT point (the leash stays on the base).

        `lora_target_modules` / `lora_exclude_modules`: comma-separated names (or lists), default
        "all-linear" / nothing. Needed for the hybrid Qwen3.5 models: 18 of 24 layers are
        `linear_attn` (gated-delta, not attention) and the checkpoint also carries an `mtp`
        speculative head and a `visual` tower -- "all-linear" puts adapters on all of them, and
        vLLM can only SERVE LoRA on the standard q/k/v/o + gate/up/down projections. An adapter
        that cannot be served cannot be evaluated by the same code path it was trained for, so
        the eval-side constraint decides the training-side target set."""
        if not _HAVE_TORCH:
            raise RuntimeError("HFPolicy needs torch+transformers: pip install torch transformers")
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lora, self.qlora = bool(lora or qlora or adapter_path), bool(qlora)
        self.adapter_path = adapter_path
        self.thinking, self.max_think_tokens = thinking, max_think_tokens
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
        self.model = self._from_pretrained(model_name, dtype, **load_kw)
        if not self.qlora:
            self.model = self.model.to(self.device)

        if self.lora:
            if not _HAVE_PEFT:
                raise RuntimeError("LoRA/QLoRA needs peft: pip install peft"
                                   + (" bitsandbytes" if self.qlora else ""))
            if self.qlora:
                self.model = prepare_model_for_kbit_training(
                    self.model, use_gradient_checkpointing=gradient_checkpointing)
            elif gradient_checkpointing:
                self.model.gradient_checkpointing_enable()
                self.model.enable_input_require_grads()  # peft + checkpointing need input grads
            if adapter_path:
                from peft import PeftModel
                self.model = PeftModel.from_pretrained(self.model, adapter_path, is_trainable=True)
            else:
                def _mods(v):
                    if v is None:
                        return None
                    return [m.strip() for m in v.split(",") if m.strip()] if isinstance(v, str) else list(v)

                tgt = _mods(lora_target_modules) or "all-linear"
                if isinstance(tgt, list) and len(tgt) == 1 and tgt[0] == "all-linear":
                    tgt = "all-linear"
                kw = {"exclude_modules": _mods(lora_exclude_modules)} if lora_exclude_modules else {}
                if lora_layers:                     # restrict the adapter to these decoder layers (LoRA placement ablation)
                    kw["layers_to_transform"] = list(lora_layers); kw["layers_pattern"] = "layers"
                self.model = get_peft_model(self.model, LoraConfig(
                    r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                    target_modules=tgt, task_type="CAUSAL_LM", **kw))
            self.ref = _AdapterDisabledRef(self)
        else:
            if gradient_checkpointing:
                self.model.gradient_checkpointing_enable()
            self.ref = self._from_pretrained(model_name, dtype).to(self.device)
            for p in self.ref.parameters():
                p.requires_grad_(False)
            self.ref.eval()

        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=lr)
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        self._calls = 0

    @staticmethod
    def _from_pretrained(name: str, dtype, **kw):
        try:
            return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw)
        except TypeError:  # transformers < 4.56 spelling
            return AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kw)

    # --- LLMBackend interface (generation) ------------------------------ #
    def _format(self, system: str, messages: list[dict]) -> str:
        return format_prompt(self.tokenizer, system, messages, self.thinking)

    def complete(self, system: str, messages: list[dict], max_tokens: int | None = None) -> str:
        self._calls += 1
        self.model.eval()
        prompt = self._format(system, messages)
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        # thinking on (or template default) gets extra decode cap for the <think> block;
        # thinking=False is the hard zero-reasoning-budget arm.
        budget = (max_tokens or self.max_new_tokens) + (self.max_think_tokens if self.thinking is not False else 0)
        with torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=budget,
                do_sample=True, temperature=self.temperature,
                # STOP AT THE CHAT TURN END, not at the config's eos. Qwen3.5 ships
                # text_config.eos_token_id = <|endoftext|> (248044) while its chat template ends a
                # turn with <|im_end|> (248046, = tokenizer.eos_token): generate() defaults to the
                # config id, runs straight through the turn boundary and continues the dialogue as
                # the user. Measured on the SFT'd 0.8B: 76.7 tokens and 20.8 "utterances" per turn
                # with role headers ('user', 'assistant') leaking into the text, vs 14.5 tokens
                # through vLLM, which stops correctly. The first-line truncation below used to mask
                # this, which is why HF-path turn lengths were not comparable to vLLM ones.
                eos_token_id=[i for i in {self.tokenizer.eos_token_id,
                                          getattr(self.model.config, "eos_token_id", None)}
                              if isinstance(i, int)],
                pad_token_id=self.tokenizer.pad_token_id)
        text = self.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        # strip the reasoning block: only the visible turn enters the transcript/reward.
        # ONE implementation, shared with the vLLM eval path (imported late: generate.py
        # imports this module lazily, so a module-level import here would be circular).
        import generate  # noqa: PLC0415
        # Keep the WHOLE turn, newlines included. This used to return only the first line, a
        # workaround for generation running past <|im_end|> (fixed above by naming the stop token) --
        # and once sft.py could train on utterance boundaries (--utt-sep newline) that workaround
        # started deleting real content: a child turn averages 1.5 utterances and the model now emits
        # them newline-separated, so first-line-only cut every multi-utterance turn down to its first
        # fragment. It also made this path disagree with the vLLM eval path, which keeps everything.
        return generate.strip_reasoning(text).strip()

    def stats(self) -> dict:
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        return {"calls": self._calls, "device": str(self.device), "model": self.model_name,
                "lora": self.lora, "qlora": self.qlora, "thinking": self.thinking,
                "adapter_path": self.adapter_path,
                "trainable_params": trainable, "total_params": total}

    # --- training: per-token completion logprobs ------------------------ #
    def completion_logprobs(self, prompt: str, completion: str, *, model):
        """Per-token logπ(completion | prompt) under `model` (self.model for grad,
        self.ref for the KL baseline — in LoRA mode the ref sentinel routes to the same
        base with adapters disabled). Returns a [T] tensor, or None if the completion
        tokenizes to nothing."""
        if isinstance(model, _AdapterDisabledRef):
            with torch.no_grad(), self.model.disable_adapter():
                return self._logprobs(prompt, completion, self.model)
        return self._logprobs(prompt, completion, model)

    def _logprobs(self, prompt: str, completion: str, model):
        p_ids = self.tokenizer(prompt, truncation=True, max_length=1024).input_ids
        c_ids = self.tokenizer(completion, add_special_tokens=False,
                               truncation=True, max_length=256).input_ids
        if not c_ids or not p_ids:
            return None
        ids = torch.tensor(p_ids + c_ids, device=self.device).unsqueeze(0)
        logits = model(ids).logits[0]                              # [L, V]
        logp = F.log_softmax(logits[:-1].float(), dim=-1)          # predicts ids[1:]; fp32 for stability
        tok_logp = logp.gather(-1, ids[0, 1:].unsqueeze(-1)).squeeze(-1)  # [L-1]
        return tok_logp[len(p_ids) - 1:]                           # completion tokens only

    # --- persistence ------------------------------------------------------ #
    def save(self, out_dir: str) -> str:
        """Save the trained policy: LoRA -> adapter only (MBs, reload with peft over the
        base); full-param -> full weights."""
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(p))
        self.tokenizer.save_pretrained(str(p))
        return str(p)
