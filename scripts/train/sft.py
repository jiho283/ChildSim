#!/usr/bin/env python3
"""Fine-tune the child-style model: a LoRA / QLoRA adapter on (conversation -> reasoning trace -> one real child turn),
plus ToM story episodes and the two-option story rows.

Training rows: <--sft-dir>/sft/eng/{bin}.jsonl (build_sft_corpus.py; episode_data.py / agegraded_episodes.py add the
episode rows), each {age_bin, activity, context:[{role: adult|peer|child, text}], gold, gold_utts}. Dev rows:
<--sft-dir>/dev/eng (held-out children of the training corpora).

How a row becomes a training example -- IDENTICAL to the prompt the model sees at inference:
  prompt = policy_hf.format_prompt(tokenizer,
             generate.build_replay_system_prompt(age_bin, "eng", strategy, context, activity),   # age + scene line
             generate._replay_messages(context, "eng"),                # adult/peer -> user, child -> assistant
             thinking=bool(--trace-dir))
  target = [trace + "\\n</think>\\n\\n"] + the child's utterances joined by newlines + eos
With --trace-dir the trace is joined on slot_id (data/train_sft/rationale/<name>/eng/*.jsonl) and the trace and turn
tokens carry equal loss mass whatever their lengths (paper Eq. 1); without it the target is the turn alone (the
turns-only model). --drop-rejected trains only on slots whose trace the rationale filter kept (paper Eq. 2);
--slots-file restricts training to a fixed slot list. --story-rows child adds one row per two-option story and age
whose target is the child-voice trace alone (data/steer/kl/story_traces_child.json).

Multi-GPU: torchrun --nproc_per_node N; every rank takes every N-th micro-batch of an optimizer step and the LoRA gradients
are summed, so a step is the same batch-size x grad-accum sequences as on one GPU.

  torchrun --nproc_per_node 4 scripts/train/sft.py --preset qwen3.5-27b --qlora ... --out-dir data/train_runs/<run>   (run/02_train.sh)
  python scripts/train/sft.py --preset qwen3.5-9b ... --dry-run          # counts tokens, no model load
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))   # scripts/
sys.path.insert(0, str(_HERE))          # scripts/train
import generate  # noqa: E402
from config import DEFAULT_BINS, MODEL_PRESETS, resolve_preset, REPO_ROOT  # noqa: E402

LANG = "eng"


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_pairs(sft_dir: Path, split: str, lang: str, bins: list[str], per_bin_cap: int | None,
               seed: int, min_context: int = 1, keep_slots: set[str] | None = None) -> list[dict]:
    """Rows of one split, shuffled with `seed` and capped per bin. keep_slots restricts the pool BEFORE the cap, so the
    rows that carry a trace and the rows that are trained are the same set by construction (the trace corpus samples
    its rows independently, and two samplers on the same seed do not pick the same rows)."""
    rng = random.Random(seed)
    out = []
    for b in bins:
        f = sft_dir / split / lang / f"{b}.jsonl"
        if not f.exists():
            print(f"[sft] {split}: no file for bin {b} ({f}) -- skipped")
            continue
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        rows = [r for r in rows if r.get("gold") and len(r.get("context") or []) >= min_context]
        if keep_slots is not None:
            rows = [r for r in rows if r.get("slot_id") in keep_slots]
        rng.shuffle(rows)
        if per_bin_cap:
            rows = rows[:per_bin_cap]
        for r in rows:
            r["age_bin"] = r.get("age_bin", b)
        out.extend(rows)
    rng.shuffle(out)
    return out


_SEAM_WARNED = False


def _seam_ok(tokenizer, prefix: str, turn: str) -> bool:
    """Does tokenize(prefix)+tokenize(turn) == tokenize(prefix+turn)?"""
    a = (tokenizer(prefix, add_special_tokens=False).input_ids
         + tokenizer(turn, add_special_tokens=False).input_ids)
    return a == tokenizer(prefix + turn, add_special_tokens=False).input_ids


def build_example(tokenizer, row: dict, strategy: str, max_len: int, format_prompt,
                  use_trace: bool = False, turn_share: float = 0.5) -> dict | None:
    """-> {"input_ids", "labels", "weights", "turn_mask"}; labels = -100 on the prompt, ids on the target.
    Left-truncates the PROMPT (drops the oldest context) so the target always survives.

    The system prompt comes from `generate.build_replay_system_prompt`, the SAME function the replay generation calls,
    so the training prompt is byte-identical to the inference one, including the row's scene (activity) line and the
    peer note."""
    system = generate.build_replay_system_prompt(
        row["age_bin"], LANG, strategy, row["context"], row.get("activity"))
    messages = generate._replay_messages(row["context"], LANG)
    # With a trace the prompt opens Qwen3.5's own reasoning channel (the template ends at `<think>\n`) and the target
    # closes it; without one the template writes the closed empty block itself.
    prompt = format_prompt(tokenizer, system, messages, True if use_trace else False)
    p_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    # A turn can hold several utterances; CHAT has no sentence punctuation, so they are rebuilt from `gold_utts` and
    # joined by newlines, which lets the model mark where the child breaks between utterances.
    target = "\n".join(u.strip() for u in (row.get("gold_utts") or [row["gold"]]) if u.strip())
    t_ids = tokenizer(target, add_special_tokens=False).input_ids
    eos = tokenizer.eos_token_id

    # The target becomes `{trace}\n</think>\n\n{turn}`. The child turn's median length is a few tokens while a trace
    # runs to tens, so a flat mean over target tokens would give the child's words a small share of the gradient.
    # lambda restores a fixed share `s` per example:
    #
    #     lambda = (n_r / n_u) * (s / (1 - s))     =>     lambda*n_u / (n_r + lambda*n_u) = s
    #
    # An EMPTY trace closes the block at once, which is byte-identical to what the template writes with thinking off.
    r_ids: list[int] = []
    n_trace = 0
    trace = (row.get("trace") or "").strip() if use_trace else ""
    if use_trace:
        from policy_hf import think_markers  # noqa: PLC0415
        t_open, t_close, t_empty = think_markers(tokenizer)
        pre = f"{t_open}{trace}{t_close}" if trace else t_empty
        r_ids = tokenizer(pre, add_special_tokens=False).input_ids
        # lambda is set by the REASONING tokens only; the closing tag is format, not supervision.
        n_trace = len(tokenizer(trace, add_special_tokens=False).input_ids) if trace else 0
        # The ids are concatenated, so the trace/turn SEAM must tokenize as the one continuous string the model emits
        # at inference. True on Qwen3.5; checked once.
        if not _seam_ok(tokenizer, pre, target):
            global _SEAM_WARNED
            if not _SEAM_WARNED:
                print("[sft] WARNING: this tokenizer does not join <think>...</think> and the "
                      "child turn the same way as one string -- the training seam differs from "
                      "the inference one. Qwen3.5 is fine; check before trusting another family.")
                _SEAM_WARNED = True
    if eos is not None:
        t_ids = t_ids + [eos]
    if not t_ids:
        return None
    room = max_len - len(t_ids) - len(r_ids)
    if room < 16:
        return None
    if len(p_ids) > room:
        p_ids = p_ids[-room:]
    n_r, n_u = len(r_ids), len(t_ids)
    lam = (n_trace / n_u) * (turn_share / (1.0 - turn_share)) if (n_trace and n_u) else 1.0
    return {"input_ids": p_ids + r_ids + t_ids,
            "labels": [-100] * len(p_ids) + r_ids + t_ids,
            "weights": [0.0] * len(p_ids) + [1.0] * n_r + [lam] * n_u,
            # marks the CHILD TURN tokens only: the dev loss on these is comparable across models, since the target
            # string is the same whatever the trace
            "turn_mask": [0] * (len(p_ids) + n_r) + [1] * n_u,
            "n_trace_tok": n_trace, "lam": lam}


def collate(batch: list[dict], pad_id: int):
    import torch
    L = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    wt = torch.zeros((len(batch), L), dtype=torch.float)
    tm = torch.zeros((len(batch), L), dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        ids[i, :n] = torch.tensor(x["input_ids"])
        lab[i, :n] = torch.tensor(x["labels"])
        att[i, :n] = 1
        wt[i, :n] = torch.tensor(x.get("weights") or [1.0] * n)
        tm[i, :n] = torch.tensor(x.get("turn_mask") or [1] * n)
    return {"input_ids": ids, "labels": lab, "attention_mask": att,
            "weights": wt, "turn_mask": tm}


def weighted_loss(model, batch):
    """Per-token weighted CE, normalised PER EXAMPLE (each example divided by its own weight mass, so a long-trace
    example does not dominate a batch). cross_entropy runs on the target positions only, so the fp32 [n, vocab]
    tensor is much smaller than logits.float() over the whole sequence. With weights all 1 and one example per
    batch it reduces to the HF loss."""
    import torch
    import torch.nn.functional as F  # noqa: PLC0415
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = out.logits[:, :-1]
    labels = batch["labels"][:, 1:]
    w = batch["weights"][:, 1:].to(logits.device)
    mask = labels != -100
    if not bool(mask.any()):
        return logits.sum() * 0.0
    bi, ti = mask.nonzero(as_tuple=True)
    ll = F.cross_entropy(logits[bi, ti].float(), labels[bi, ti], reduction="none")
    ll = ll * w[bi, ti]
    n = labels.shape[0]
    num = torch.zeros(n, device=ll.device, dtype=ll.dtype).index_add_(0, bi, ll)
    den = torch.zeros(n, device=ll.device, dtype=ll.dtype).index_add_(0, bi, w[bi, ti])
    keep = den > 0
    return (num[keep] / den[keep]).mean()


def _story_system(b: str) -> str:
    return generate.build_system_prompt(b, LANG, "baseline", "language_test")


def story_examples(tok, format_prompt, kd: Path) -> list[dict]:
    """--story-rows child: one example per TRAIN two-option story x age whose target is the child-voice trace closed
    with </think> -- no answer tokens; the trace tokens are trained with CE."""
    traces = json.loads((kd / "story_traces_child.json").read_text())
    out = []
    for s in json.loads((kd / "stories.json").read_text()):
        if s["split"] != "train":
            continue
        for b in ["4", "5-6", "7-8", "9-10"]:
            t = (traces.get(f"{s['id']}|{b}") or "").strip()
            if not t:
                continue
            p = tok(format_prompt(tok, _story_system(b), [{"role": "user", "content": f"{s['story']}\n\n{s['question']}"}], True),
                    add_special_tokens=False).input_ids
            from policy_hf import think_markers  # noqa: PLC0415
            o, c, _ = think_markers(tok)
            r = tok(o + t + c, add_special_tokens=False).input_ids
            out.append({"input_ids": p + r, "labels": [-100] * len(p) + r, "weights": [0.0] * len(p) + [1.0] * len(r),
                        "turn_mask": [0] * (len(p) + len(r)), "n_trace_tok": len(r), "lam": 1.0, "story": True})
    return out


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #
def gpu_vram_gb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 2**30
    except Exception:  # noqa: BLE001
        pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(MODEL_PRESETS), default=None)
    ap.add_argument("--model", default=None, help="HF id (overrides preset's child_model)")
    ap.add_argument("--bins", nargs="+", default=list(DEFAULT_BINS), choices=DEFAULT_BINS)
    ap.add_argument("--strategy", default="baseline",
                    help="system prompt used for conditioning (must match what generation uses)")
    ap.add_argument("--sft-dir", default=None, help="default: data/train_sft")
    ap.add_argument("--trace-dir", default=None,
                    help="attach reasoning traces from this corpus (data/train_sft/rationale/<name>), joined on slot_id; "
                         "rows still come from --sft-dir")
    ap.add_argument("--drop-rejected", action="store_true",
                    help="with --trace-dir: train only on slots that have a non-empty trace (pairs the rationale filter "
                         "kept). Dev is left whole")
    ap.add_argument("--turn-share", type=float, default=0.5,
                    help="fraction of each example's loss mass on the CHILD TURN (vs the trace). "
                         "lambda = (n_r/n_u)*(s/(1-s)) per example; 0.5 splits it evenly")
    ap.add_argument("--per-bin-cap", type=int, default=None, help="max training pairs per bin (balance)")
    ap.add_argument("--dev-cap", type=int, default=400, help="dev pairs per bin for the loss check")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N optimizer steps (overrides epochs)")
    ap.add_argument("--batch-size", type=int, default=8, help="micro-batch (sequences)")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--lr", type=float, default=2e-4, help="LoRA SFT lr (adapters tolerate ~1e-4..3e-4)")
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-target-modules", default=None,
                    help="comma-separated module suffixes to adapt (default: all-linear). Use the "
                         "vLLM-servable set on Qwen3.5 -- it has 18/24 layers of `linear_attn` plus an "
                         "`mtp` head and a `visual` tower, and vLLM serves LoRA only on q/k/v/o + gate/up/down: "
                         "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--lora-exclude-modules", default=None,
                    help="comma-separated names never to adapt (e.g. mtp,visual)")
    ap.add_argument("--qlora", action=argparse.BooleanOptionalAction, default=None,
                    help="4-bit NF4 base; default = preset/VRAM decision (resolve_preset)")
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--eval-every", type=int, default=200, help="dev loss every N steps (0 = end only)")
    ap.add_argument("--save-every", type=int, default=0, help="checkpoint adapter every N steps (0 = end only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None, help="default: data/train_runs/sft_<preset>")
    ap.add_argument("--slots-file", default=None, help="JSON list of slot ids: train ONLY on these rows (same rows across runs)")
    ap.add_argument("--story-rows", choices=["none", "child"], default="none",
                    help="child: add the two-option story rows whose target is the child-voice trace (data/steer/kl/)")
    ap.add_argument("--dry-run", action="store_true", help="load data, count tokens, print the plan; no model")
    a = ap.parse_args()

    if not a.preset and not a.model:
        sys.exit("need --preset or --model")
    vram = gpu_vram_gb()
    preset = resolve_preset(a.preset, vram) if a.preset else {}
    model_name = a.model or preset["child_model"]
    qlora = a.qlora if a.qlora is not None else bool(preset.get("qlora", False))
    gckpt = (a.gradient_checkpointing if a.gradient_checkpointing is not None
             else bool(preset.get("gradient_checkpointing", False)))
    if preset.get("_note"):
        print(f"[sft] {preset['_note']}")

    sft_dir = Path(a.sft_dir or (REPO_ROOT / "data" / "train_sft"))
    tag = (a.preset or model_name.split("/")[-1]).replace("/", "_")
    out_dir = Path(a.out_dir or (REPO_ROOT / "data" / "train_runs" / f"sft_{tag}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    traces: dict[str, str] = {}
    if a.trace_dir:
        # Load BEFORE the rows: the trace corpus's slot ids select them.
        for f in sorted(Path(a.trace_dir).glob("eng/*.jsonl")):
            for line in f.open(encoding="utf-8"):
                r = json.loads(line)
                if r.get("slot_id") is not None:
                    traces[r["slot_id"]] = r.get("trace") or ""
        if not traces:
            sys.exit(f"[sft] --trace-dir {a.trace_dir} has no eng/*.jsonl rows")

    keep = set(traces) if traces else None
    # --drop-rejected removes the slots without a trace from TRAINING only. Dev is not filtered, so its loss stays
    # comparable across runs.
    keep_train = keep
    if traces and a.drop_rejected:
        keep_train = {k for k, v in traces.items() if v.strip()}
        print(f"[sft] --drop-rejected: training on {len(keep_train):,} traced slots of "
              f"{len(traces):,} ({1 - len(keep_train)/len(traces):.1%} rejected, dropped). "
              "Dev is left whole so its loss stays comparable to the other runs.")
    if a.slots_file:
        sub = set(json.loads(Path(a.slots_file).read_text()))
        keep_train = sub if keep_train is None else (keep_train & sub)
        print(f"[sft] --slots-file: {len(keep_train):,} slots")
    train_rows = load_pairs(sft_dir, "sft", LANG, a.bins, a.per_bin_cap, a.seed,
                            keep_slots=keep_train)
    dev_rows = load_pairs(sft_dir, "dev", LANG, a.bins, a.dev_cap, a.seed + 1, keep_slots=keep)

    if a.trace_dir:
        for rows in (train_rows, dev_rows):
            for r in rows:
                r["trace"] = traces.get(r.get("slot_id"), "")
        hit = sum(1 for r in train_rows if r.get("slot_id") in traces)
        n_empty = sum(1 for r in train_rows if not r.get("trace"))
        if hit != len(train_rows):
            print(f"[sft] WARNING: {len(train_rows)-hit:,} train rows have no trace ENTRY. "
                  "keep_slots should have made this 0 -- the trace corpus and the SFT corpus "
                  "have drifted apart; rebuild them.")
        print(f"[sft] traces from {a.trace_dir}: {len(traces):,} available, "
              f"{hit:,}/{len(train_rows):,} train rows matched, "
              f"{n_empty/max(len(train_rows),1):.1%} empty (rejected)")
        d_hit = sum(1 for r in dev_rows if r.get("trace"))
        if d_hit == 0 and dev_rows:
            print("[sft] WARNING: no dev row has a trace. The trace corpus was built on `sft` only, so dev "
                  "measures a different condition (no trace) than training. Build dev traces before reading "
                  "dev loss as anything but a crash check.")
    by_bin = {b: sum(1 for r in train_rows if r["age_bin"] == b) for b in a.bins}
    by_act = collections.Counter(r.get("activity", "unknown") for r in train_rows)
    n_untagged = by_act["unknown"] + sum(1 for r in train_rows if "activity" not in r)
    print(f"[sft] model={model_name} qlora={qlora} grad_ckpt={gckpt} vram={vram and round(vram)}GB")
    print(f"[sft] train pairs {len(train_rows):,} {by_bin} | dev pairs {len(dev_rows):,} | out {out_dir}")
    print("[sft] activity tags: " + " ".join(f"{k}={v:,}" for k, v in by_act.most_common()))
    if n_untagged > len(train_rows) * 0.2:
        print(f"[sft] WARNING {n_untagged:,} pairs carry no activity tag -- rebuild the corpus with scripts/build_sft_corpus.py")

    # tokenizer + formatter (the same function generation uses)
    from transformers import AutoTokenizer
    from policy_hf import format_prompt
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    t0 = time.time()
    _be = lambda r: build_example(tok, r, a.strategy, a.max_len, format_prompt, bool(a.trace_dir), a.turn_share)
    train_ex = [e for e in (_be(r) for r in train_rows) if e]
    dev_ex = [e for e in (_be(r) for r in dev_rows) if e]
    if a.story_rows == "child":
        sx = story_examples(tok, format_prompt, Path(REPO_ROOT) / "data/steer/kl")
        print(f"[sft] --story-rows child: +{len(sx):,} ToM-story trace rows")
        train_ex += sx
    if a.trace_dir:
        lams = [e["lam"] for e in train_ex if e["n_trace_tok"]]
        rtok = [e["n_trace_tok"] for e in train_ex if e["n_trace_tok"]]
        if lams:
            print(f"[sft] trace tokens median {statistics.median(rtok):.0f} | "
                  f"lambda median {statistics.median(lams):.1f} "
                  f"(turn share target {a.turn_share:.0%})")
    n_tok = sum(len(e["input_ids"]) for e in train_ex)
    n_tgt = sum(sum(1 for l in e["labels"] if l != -100) for e in train_ex)
    steps_per_epoch = math.ceil(len(train_ex) / (a.batch_size * a.grad_accum))
    total_steps = a.max_steps or math.ceil(steps_per_epoch * a.epochs)
    print(f"[sft] examples {len(train_ex):,} (dropped {len(train_rows) - len(train_ex)}) | "
          f"tokens {n_tok:,} of which target {n_tgt:,} ({n_tgt / max(n_tok, 1):.1%}) | "
          f"mean len {n_tok / max(len(train_ex), 1):.0f} | tokenized in {time.time() - t0:.0f}s")
    print(f"[sft] plan: {steps_per_epoch} steps/epoch x {a.epochs} epochs -> {total_steps} optimizer steps "
          f"(micro {a.batch_size} x accum {a.grad_accum} = {a.batch_size * a.grad_accum} seqs/step)")
    ex0 = train_ex[0]
    print("[sft] example 0 prompt tail -> target:\n   ...", repr(tok.decode(ex0["input_ids"][-60:]))[-260:])
    if a.dry_run:
        (out_dir / "sft_plan.json").write_text(json.dumps({
            "model": model_name, "qlora": qlora, "train_examples": len(train_ex), "by_bin": by_bin,
            "tokens": n_tok, "target_tokens": n_tgt, "steps": total_steps, "args": vars(a)}, indent=1))
        print("[sft] dry run -- nothing trained.")
        return

    # ---- model ----
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from policy_hf import HFPolicy
    # multi-GPU (torchrun --nproc_per_node N): every rank loads the model, takes every N-th micro-batch of each optimizer
    # step, and the LoRA gradients are summed before clipping. Rank 0 alone runs dev loss / saves.
    world = int(os.environ.get("WORLD_SIZE", "1")); rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        lr_ = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lr_); a.device = f"cuda:{lr_}"
        dist.init_process_group("nccl", timeout=timedelta(hours=3))
    pol = HFPolicy(model_name, device=a.device, lr=a.lr, qlora=qlora,
                   lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                   gradient_checkpointing=gckpt,
                   lora_target_modules=a.lora_target_modules,
                   lora_exclude_modules=a.lora_exclude_modules)
    model, dev = pol.model, pol.device
    train_params = [p for p in model.parameters() if p.requires_grad]
    if world > 1:
        for p in train_params:
            dist.broadcast(p.data, 0)
    st = pol.stats()
    print(f"[sft] trainable {st['trainable_params']:,} / {st['total_params']:,} on {dev}")
    opt = pol.optimizer
    warm = max(1, int(total_steps * a.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, total_steps - warm)))))
    use_amp = str(dev).startswith("cuda") and not qlora

    def dev_loss() -> tuple[float, float]:
        """(weighted training objective, child-turn tokens only). The second is comparable across models: every model
        predicts the same turn, whereas the first depends on the trace."""
        import torch.nn.functional as F  # noqa: PLC0415
        model.eval()
        tot = n = 0.0
        turn_tot = turn_n = 0.0
        with torch.no_grad():
            for i in range(0, len(dev_ex), a.batch_size):
                b = collate(dev_ex[i:i + a.batch_size], tok.pad_token_id)
                b = {k: v.to(dev) for k, v in b.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
                logits, labels = out.logits[:, :-1], b["labels"][:, 1:]
                mask = labels != -100
                bi, ti = mask.nonzero(as_tuple=True)
                if bi.numel() == 0:
                    continue
                ll = F.cross_entropy(logits[bi, ti].float(), labels[bi, ti], reduction="none")
                w = b["weights"][:, 1:][bi, ti]
                tot += float((ll * w).sum()); n += float(w.sum())
                tsel = b["turn_mask"][:, 1:][bi, ti].bool()
                if bool(tsel.any()):
                    turn_tot += float(ll[tsel].sum()); turn_n += int(tsel.sum())
        model.train()
        return tot / max(n, 1e-6), turn_tot / max(turn_n, 1)

    log = []
    rng = random.Random(a.seed)
    step = 0
    model.train()
    if dev_ex and rank == 0:
        l0, t0 = dev_loss()
        print(f"[sft] dev loss before: {l0:.4f} (ppl {math.exp(min(l0, 20)):.1f}) | "
              f"child-turn-only {t0:.4f}")
        log.append({"step": 0, "dev_loss": l0, "dev_loss_turn": t0})
    t0 = time.time()
    done = False
    while not done:
        rng.shuffle(train_ex)
        for i in range(0, len(train_ex), a.batch_size * a.grad_accum):
            chunk = train_ex[i:i + a.batch_size * a.grad_accum]
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for j in range(0, len(chunk), a.batch_size):
                if (j // a.batch_size) % world != rank:
                    continue
                b = collate(chunk[j:j + a.batch_size], tok.pad_token_id)
                b = {k: v.to(dev) for k, v in b.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    loss = weighted_loss(model, b) / a.grad_accum
                loss.backward()
                loss_acc += float(loss.detach())
            if world > 1:
                for p in train_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                sc = torch.tensor([loss_acc], device=dev); dist.all_reduce(sc, op=dist.ReduceOp.SUM)
                loss_acc = float(sc[0])
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step(); sched.step()
            step += 1
            if rank == 0 and (step % 10 == 0 or step == 1):
                el = time.time() - t0
                print(f"  step {step:>5}/{total_steps}  loss {loss_acc:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                      f"{el / step:.1f}s/step  eta {(total_steps - step) * el / step / 60:.0f}min")
                log.append({"step": step, "loss": loss_acc, "lr": sched.get_last_lr()[0]})
            if rank == 0 and a.eval_every and step % a.eval_every == 0 and dev_ex:
                dl, dt = dev_loss()
                print(f"  [dev] step {step}: loss {dl:.4f} (ppl {math.exp(min(dl, 20)):.1f}) | "
                      f"child-turn-only {dt:.4f}")
                log.append({"step": step, "dev_loss": dl, "dev_loss_turn": dt})
            if rank == 0 and a.save_every and step % a.save_every == 0:
                pol.save(str(out_dir / f"adapter_step{step}"))
            if step >= total_steps:
                done = True
                break
    if world > 1:
        dist.barrier()
        if rank != 0:
            dist.barrier()                    # wait for rank 0 to save, then leave together (a rank that tears down
            dist.destroy_process_group(); return   # NCCL first can leave rank 0 hanging in destroy_process_group)
    final, final_turn = dev_loss() if dev_ex else (None, None)
    if final is not None:
        print(f"[sft] dev loss after: {final:.4f} (ppl {math.exp(min(final, 20)):.1f}) | "
              f"child-turn-only {final_turn:.4f}")
        log.append({"step": step, "dev_loss": final, "dev_loss_turn": final_turn})
    adapter = pol.save(str(out_dir / "adapter"))
    summary = {"model": model_name, "preset": a.preset, "qlora": qlora, "gradient_checkpointing": gckpt,
               "by_activity": dict(by_act),
               "lora": {"r": a.lora_r, "alpha": a.lora_alpha, "dropout": a.lora_dropout,
                        "target_modules": a.lora_target_modules or "all-linear",
                        "exclude_modules": a.lora_exclude_modules},
               "train_examples": len(train_ex), "by_bin": by_bin, "dev_examples": len(dev_ex),
               "steps": step, "tokens": n_tok, "target_tokens": n_tgt, "dev_loss_final": final, "dev_loss_turn_final": final_turn,
               "adapter": adapter, "wall_s": round(time.time() - t0), "args": vars(a), "log": log}
    (out_dir / "sft_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print(f"[sft] saved adapter -> {adapter}\n[sft] summary -> {out_dir / 'sft_summary.json'}")
    if world > 1:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
