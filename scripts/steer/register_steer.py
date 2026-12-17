#!/usr/bin/env python3
"""Experiment 5: put the child REGISTER in a vector or a low-rank representation intervention and keep the base weights.

  bipo   Bi-directional Preference Optimisation of a steering vector (Cao et al. 2024): one vector v at layer L,
         trained so that +v raises log p(real child turn) relative to log p(base turn) and -v does the reverse, on
         TRAIN slots only (data/steer/form_base_turns.json). Saved in form_steer's vector format so form_steer's
         calibrate / pick / replay run on it unchanged (--vectors bipo_vectors.pt --tag bipo_).
  loreft LoReFT (Wu et al., NeurIPS 2024): h <- h + R^T (W h + b - R h) at layers 8/16/24, rank 4, every position,
         base frozen; CE on real child turns from the TRAIN SFT corpus. attach_loreft() hooks a saved intervention
         into a Steered model, and `replay` writes TEST replay rows for the ladder.

The question for both: how much of SFT's form gain do they buy, and do they leave belief tracking intact
(stories + Saxe), which child-talk SFT did not.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("scripts", "scripts/train", "scripts/steer"):
    sys.path.insert(0, str(ROOT / p))
from belief_steer import OUT, Steered  # noqa: E402

MODEL = "Qwen/Qwen3.5-9B"
BINS5 = ["2-3", "4", "5-6", "7-8", "9-10"]
LOREFT = ROOT / "data/train_runs/loreft"


def _answer_logp(m, tok, prompts, answers):
    """Sum of log p(answer tokens). Only the answer positions are sliced out BEFORE the float cast and the
    log-softmax: the full (batch x length x 248k vocab) float tensor was 22 GB and OOM'd."""
    import torch
    full = [p + a + "<|im_end|>" for p, a in zip(prompts, answers)]
    n_ans = [len(tok(f)["input_ids"]) - len(tok(p)["input_ids"]) for p, f in zip(prompts, full)]
    enc = tok(full, return_tensors="pt", padding=True).to(m.device)
    k = max(n_ans)
    logits = m(**enc).logits[:, -k - 1:-1]                  # positions that predict the last k tokens
    tgt = enc["input_ids"][:, -k:]
    lp = torch.log_softmax(logits.float(), -1).gather(-1, tgt[..., None])[..., 0]
    mask = torch.zeros_like(lp)
    for i, n in enumerate(n_ans):
        mask[i, k - n:] = 1
    return (lp * mask).sum(1)


def cmd_bipo(a):
    import torch
    import torch.nn.functional as F
    from form_steer import slot_prompts, gold_text
    data = json.loads((OUT / "form_base_turns.json").read_text())
    S = Steered(MODEL); S.m.requires_grad_(False)
    pairs = []
    for b, items in data.items():
        items = [x for x in items if x["base"]]
        pr, _ = slot_prompts(S, [x["slot"] for x in items], b)
        pairs += [(p, gold_text(x["slot"]), x["base"]) for p, x in zip(pr, items)]
    tok, m = S.tok, S.m
    tok.padding_side = "left"
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.train()
    ref = []
    with torch.no_grad():
        for i in range(0, len(pairs), 4):
            ch = pairs[i:i + 4]
            ref += list(zip(_answer_logp(m, tok, [p for p, _, _ in ch], [w for _, w, _ in ch]).tolist(),
                            _answer_logp(m, tok, [p for p, _, _ in ch], [l for _, _, l in ch]).tolist()))
    d = S.m.config.get_text_config().hidden_size if hasattr(S.m.config, "get_text_config") else S.m.config.hidden_size
    v = torch.zeros(d, device=m.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.AdamW([v], lr=a.lr, weight_decay=0.0)
    sign = {"s": 1.0}

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h + (sign["s"] * v).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    hd = S.layers[a.layer].register_forward_hook(hook)
    idx = list(range(len(pairs))); step = 0
    for ep in range(a.epochs):
        random.Random(ep).shuffle(idx)
        for i in range(0, len(idx), a.bs):
            bi = idx[i:i + a.bs]
            s = random.choice([1.0, -1.0]); sign["s"] = s
            pw = _answer_logp(m, tok, [pairs[j][0] for j in bi], [pairs[j][1] for j in bi])
            pl = _answer_logp(m, tok, [pairs[j][0] for j in bi], [pairs[j][2] for j in bi])
            rw = torch.tensor([ref[j][0] for j in bi], device=m.device); rl = torch.tensor([ref[j][1] for j in bi], device=m.device)
            loss = -F.logsigmoid(s * a.beta * ((pw - rw) - (pl - rl))).mean()
            loss.backward(); opt.step(); opt.zero_grad(); step += 1
            if step % 25 == 0:
                print(f"[bipo] ep {ep} step {step} loss {loss.item():.4f} |v| {v.norm().item():.2f}", flush=True)
    hd.remove()
    L = len(S.layers)
    V = torch.zeros(L, d); V[a.layer] = v.detach().cpu()
    torch.save({"v": V, "info": {"layer": a.layer, "norm": float(v.norm()), "method": "BiPO"}}, OUT / "bipo_vectors.pt")
    print(f"[bipo] saved layer {a.layer} |v| {v.norm().item():.2f}")


class LoReFT:
    """h <- h + R^T (W h + b - R h), R with orthonormal rows (torch orthogonal parametrisation)."""
    def __init__(self, d, r, device):
        import torch
        from torch.nn.utils.parametrizations import orthogonal
        self.R = orthogonal(torch.nn.Linear(d, r, bias=False)).to(device)
        self.W = torch.nn.Linear(d, r).to(device)

    def params(self):
        return list(self.R.parameters()) + list(self.W.parameters())

    def __call__(self, h):
        hf = h.float()
        Rm = self.R.weight                            # (r, d), orthonormal rows
        delta = (self.W(hf) - hf @ Rm.T) @ Rm
        return (hf + delta).to(h.dtype)


def attach_loreft(S, path=LOREFT / "loreft.pt"):
    import torch
    ck = torch.load(path)
    for l in ck["layers"]:
        it = LoReFT(ck["d"], ck["r"], S.m.device)
        it.R.load_state_dict(ck["R"][str(l)]); it.W.load_state_dict(ck["W"][str(l)])

        def hook(_m, _i, out, it=it):
            h = out[0] if isinstance(out, tuple) else out
            with torch.no_grad():
                h = it(h)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        S.layers[l].register_forward_hook(hook)
    return S


def cmd_loreft(a):
    import torch
    from form_steer import slot_prompts, gold_text
    S = Steered(MODEL); S.m.requires_grad_(False); tok, m = S.tok, S.m
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.train()
    d = m.config.get_text_config().hidden_size if hasattr(m.config, "get_text_config") else m.config.hidden_size
    layers = [int(x) for x in a.layers.split(",")]
    its = {l: LoReFT(d, a.rank, m.device) for l in layers}
    for l, it in its.items():
        S.layers[l].register_forward_hook(lambda _m, _i, out, it=it: ((it(out[0]),) + tuple(out[1:])) if isinstance(out, tuple) else it(out))
    rng = random.Random(0); ex = []
    for b in BINS5:
        rows = [json.loads(x) for x in (ROOT / f"data/train_sft/sft/eng/{b}.jsonl").open(encoding="utf-8")]
        rows = [r for r in rows if not str(r.get("slot_id", "")).startswith("tom:")]
        pick = rng.sample(rows, min(a.per_bin, len(rows)))
        pr, _ = slot_prompts(S, pick, b)
        ex += [(p, gold_text(r)) for p, r in zip(pr, pick)]
    rng.shuffle(ex)
    opt = torch.optim.AdamW([q for it in its.values() for q in it.params()], lr=a.lr)
    tok.padding_side = "left"; step = 0
    for i in range(0, len(ex), a.bs):
        ch = ex[i:i + a.bs]
        lp = _answer_logp(m, tok, [p for p, _ in ch], [t for _, t in ch])
        n = sum(len(tok(t + "<|im_end|>", add_special_tokens=False)["input_ids"]) for _, t in ch)
        loss = -lp.sum() / n
        loss.backward(); opt.step(); opt.zero_grad(); step += 1
        if step % 50 == 0:
            print(f"[loreft] step {step}/{len(ex) // a.bs} ce {loss.item():.3f}", flush=True)
    LOREFT.mkdir(parents=True, exist_ok=True)
    torch.save({"layers": layers, "d": d, "r": a.rank, "R": {str(l): it.R.state_dict() for l, it in its.items()},
                "W": {str(l): it.W.state_dict() for l, it in its.items()}}, LOREFT / "loreft.pt")
    print("[loreft] saved")


def cmd_replay(a):
    from generate_vllm import rows_from_output
    from form_steer import slot_prompts
    seeds = json.loads((ROOT / "data/seeds/replay_contexts_v2test.json").read_text())["eng"]
    S = attach_loreft(Steered(MODEL))
    od = ROOT / "data/generated/eng/steer" / a.label; od.mkdir(parents=True, exist_ok=True)
    for b in BINS5:
        prompts, used = slot_prompts(S, seeds[b], b)
        gens = S.generate(prompts, max_new_tokens=256, temperature=1.0, bs=8)
        with (od / f"replay_{b}.jsonl").open("w", encoding="utf-8") as f:
            for g, (slot, act) in zip(gens, used):
                for r in rows_from_output(g, slot, act, b, "eng", a.label, "baseline"):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[loreft-replay] {b}: {len(seeds[b])}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["bipo", "loreft", "replay"])
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--layers", default="8,16,24")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--per-bin", type=int, default=4000)
    ap.add_argument("--label", default="base_loreft")
    a = ap.parse_args()
    {"bipo": cmd_bipo, "loreft": cmd_loreft, "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    main()
