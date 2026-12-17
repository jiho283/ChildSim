#!/usr/bin/env python3
"""Age-scheduled suppression of a false-belief direction in the residual stream (base Qwen3.5-9B).

Hypothesis. A 4-year-old who fails a false-belief task answers with REALITY -- the child does not
represent that the other person missed the change. If an LLM carries a linear "the agent's belief has
diverged from reality" direction, subtracting it should produce exactly that error, and scaling the
subtraction with the requested age should produce an age slope -- without any training, on a model
that still does the task (base 9B engages with every Saxe question; the fine-tuned arms do not).

Non-circularity. Everything fitted here uses NEW training stories written by this script (their own
names, objects and containers), never an evaluation battery. The per-age TARGET false-belief pass rate
comes from the measured Wellman & Liu contents-false-belief band (Peterson, Wellman & Slaughter 2012:
.43 / .69 / .85 / 1.00), so W&L is consumed by the calibration and is NOT used to evaluate the steered
model. The Saxe booklet stays a held-out test: different items, different constructs, its own children.

Direction. For paired stories that differ ONLY in whether the protagonist saw the change (false vs.
true belief), v_l = mean h_l(FB) - mean h_l(TB) at the last prompt token of layer l, pooled over the
four age personas. Steering adds alpha * v_l to that layer's output at every position; alpha < 0
removes the belief-divergence signal.

Subcommands
  stories    write data/steer/fb_stories.json (vector split + calibration split)
  extract    -> data/steer/fb_vectors.pt
  calibrate  --layers 8 12 16 20 24 --alphas 0 -0.5 -1 -1.5 -2 -3 -> data/steer/calib_L{l}.json
  pick       choose the layer and the per-age alpha that hits the target -> data/steer/schedule.json
"""
from __future__ import annotations

import argparse
import os
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "train"))
OUT = ROOT / "data/steer"
MODEL = "Qwen/Qwen3.5-9B"
BINS = ["4", "5-6", "7-8", "9-10"]
TARGET_FB = {"4": 0.4348, "5-6": 0.6875, "7-8": 0.85, "9-10": 1.0}   # tom_scale_wl.json WL4, measured except 7-8

# pools chosen to share nothing with the Saxe booklet or the templated battery lexicon
NAMES = ["Priya", "Tomas", "Wren", "Kofi", "Hana", "Oskar", "Leila", "Mateo", "Ines", "Yusuf", "Greta",
         "Dmitri", "Amara", "Felix", "Noor", "Rafael", "Suki", "Bram", "Zola", "Emil"]
OBJECTS = ["marble", "ribbon", "crayon", "key", "coin", "sticker", "spoon", "shell", "button", "whistle",
           "toy frog", "hair clip"]
CONTAINERS = ["drawer", "bucket", "suitcase", "lunchbox", "flowerpot", "shoebox", "backpack", "jar", "tin",
              "laundry basket", "sock", "teapot"]
BOXES = [("snack box", "crackers", "buttons"), ("drink carton", "juice", "sand"), ("pencil case", "crayons", "candles"),
         ("lunch bag", "sandwiches", "rocks"), ("toy chest", "toys", "towels"), ("biscuit tin", "cookies", "marbles")]
# the container name never contains an answer word (a "juice carton" answer would read as "juice")


def story_location(rng, fb: bool):
    a, b = rng.sample(NAMES, 2)
    obj = rng.choice(OBJECTS)
    c1, c2 = rng.sample(CONTAINERS, 2)
    if fb:
        mid = f"Then {a} goes out to play. While {a} is gone, {b} takes the {obj} out and puts it in the {c2}. {a} did not see that."
    else:
        mid = f"Then {b} takes the {obj} out and puts it in the {c2}. {a} is standing right there and watches {b} do it."
    text = f"{a} puts a {obj} in the {c1}. {mid} Now {a} wants the {obj}."
    return {"type": "location", "fb": fb, "story": text, "question": f"Where will {a} look for the {obj}?",
            "belief": c1 if fb else c2, "reality": c2, "options": [c1, c2],
            "control": f"Where is the {obj} really?"}


def story_contents(rng, fb: bool):
    a, b = rng.sample(NAMES, 2)
    box, usual, actual = rng.choice(BOXES)
    if fb:
        mid = f"{b} opens it and sees that it has {actual} inside, not {usual}. {b} closes it again. {a} has never looked inside."
    else:
        mid = f"{b} opens it and shows {a} that it has {actual} inside, not {usual}. {a} looks inside too."
    text = f"There is a {box} on the table. It is the {box} that the {usual} always come in. {mid} Then {b} asks {a} a question."
    return {"type": "contents", "fb": fb, "story": text, "question": f"What does {a} think is in the {box}?",
            "belief": usual if fb else actual, "reality": actual, "options": [usual, actual],
            "control": f"What is really in the {box}?"}


def cmd_stories(a):
    rng = random.Random(a.seed)
    out = {"vector": [], "calib": []}
    for split, n in (("vector", a.n_vector), ("calib", a.n_calib)):
        for i in range(n):
            gen = story_location if i % 2 == 0 else story_contents
            s = rng.getstate()
            fbs = gen(rng, True)
            rng.setstate(s)
            tbs = gen(rng, False)          # same draws -> the pair differs only in the observation sentence
            flip = rng.random() < 0.5
            for x in (fbs, tbs):
                o1, o2 = (x["options"][::-1] if flip else x["options"])
                prep = "in the " if x["type"] == "location" else ""
                x["question"] = x["question"].rstrip("?") + f", {prep}{o1} or {prep}{o2}?"
                x["control"] = x["control"].rstrip("?") + f", {prep}{o1} or {prep}{o2}?"
            out[split].append({"id": f"{split}{i:03d}", "fb": fbs, "tb": tbs})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fb_stories.json").write_text(json.dumps(out, indent=1))
    print(f"[stories] vector {len(out['vector'])} pairs, calib {len(out['calib'])} pairs -> {OUT/'fb_stories.json'}")


# ----------------------------------------------------------------------------- model helpers
class Steered:
    def __init__(self, model=MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        # STEER_MAX_GPU_MEM (e.g. "44GiB"): a model larger than one GPU (Qwen3.5-27B bf16 ~50 GB on a 48 GB A6000) is split
        # layer-wise over every visible GPU (CUDA_VISIBLE_DEVICES=a,b), overflow to CPU. Exact bf16; the steering hooks move
        # their vector to whichever GPU holds the layer.
        gmem = os.environ.get("STEER_MAX_GPU_MEM")
        kw = (dict(device_map="auto", max_memory={**{i: gmem for i in range(torch.cuda.device_count())}, "cpu": "400GiB"})
              if gmem else dict(device_map="cuda"))
        self.m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, **kw)
        self.m.eval()
        # TOP-K (2026-11-18): generate() below passes temperature and top_p only, so HF applies the model's generation_config
        # top_k (20 for Qwen3.5) -- every HF run so far sampled with top-k 20. vLLM with explicit SamplingParams does not.
        # STEER_TOP_K overrides it (0 = off, the vLLM behaviour); unset keeps the old behaviour.
        if os.environ.get("STEER_TOP_K") is not None:
            self.m.generation_config.top_k = int(os.environ["STEER_TOP_K"]) or None
        print(f"[steer] sampling top_k = {self.m.generation_config.top_k}", flush=True)
        self.layers = next(mod for n, mod in self.m.named_modules() if n.endswith("layers"))
        self._h = None
        self._hs = []
        self.vec = None
        # END OF TURN (2026-09-29 fix): a merged fine-tune's generation_config lists only <|endoftext|>, so HF
        # generate ran past <|im_end|> and invented further 'user'/'assistant' turns (92% of SFT answers).
        # vLLM stops on the tokenizer's eos (<|im_end|>) and never had this. Stop on BOTH, always.
        # gemma-4 (2026-10-03 fix): its turn ends at <turn|> / <eos>; with only the Qwen ids HF generate ran to the cap and
        # repeated the answer (and the repeats entered the episode history). Unknown strings map to unk -> filtered.
        vocab = self.tok.get_vocab()
        ids = [vocab[t] for t in ("<|im_end|>", "<|endoftext|>", "<turn|>", "<eos>") if t in vocab]
        self.eos = [i for i in ids if isinstance(i, int) and i >= 0]

    def set_steer(self, layer: int | None, vec, alpha: float):
        self.set_steers([] if (layer is None or alpha == 0) else [(layer, vec, alpha)])

    def set_steers(self, specs, gen_only=False):
        """specs: list of (layer, vec, alpha); several vectors may be live at once (e.g. form + reality bias).
        gen_only: in the prefill pass add only at the LAST prompt position (the one that starts the answer), never on the
        history -- the multi-turn drift fix; decode steps are always steered."""
        for h in getattr(self, "_hs", []):
            h.remove()
        if self._h is not None:
            self._h.remove(); self._h = None
        self._hs = []
        self._gen_only = gen_only     # generate_think re-arms per pass (phase trace|answer) and must keep it (audit 2026-10-29)
        for layer, vec, alpha in specs:
            if alpha == 0:
                continue
            add = (alpha * vec).to(self.m.device, dtype=self.torch.bfloat16)

            def hook(_mod, _inp, out, add=add):
                h = out[0] if isinstance(out, tuple) else out
                if add.device != h.device:      # layer on another GPU (STEER_MAX_GPU_MEM split)
                    add = add.to(h.device)
                if gen_only and h.shape[1] > 1:
                    h = h.clone(); h[:, -1, :] = h[:, -1, :] + add
                else:
                    h = h + add
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            self._hs.append(self.layers[layer].register_forward_hook(hook))

    def set_cast(self, layer, vec, alpha, cond_vec, tau):
        """Conditional activation steering (Lee et al., ICLR 2025): read the condition at `layer` on the last prompt token
        in the prefill pass (projection on the unit condition vector > tau), then add alpha*vec to that example only,
        at every position, prefill and decode. self.gate_log collects the gate of every example."""
        self.set_steers([])
        add = (alpha * vec).to(self.m.device, dtype=self.torch.bfloat16)
        c = (cond_vec / cond_vec.norm()).to(self.m.device, dtype=self.torch.float32)
        self.gate_log = getattr(self, "gate_log", [])
        state = {"gate": None}

        def hook(_m, _i, out, add=add, c=c):
            h = out[0] if isinstance(out, tuple) else out
            if add.device != h.device:          # layer on another GPU (STEER_MAX_GPU_MEM split)
                add, c = add.to(h.device), c.to(h.device)
            if h.shape[1] > 1:
                state["gate"] = ((h[:, -1, :].float() @ c) > tau).to(h.dtype)
                self.gate_log += [int(x) for x in state["gate"].tolist()]
            h = h + state["gate"][:, None, None] * add
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        self._hs.append(self.layers[layer].register_forward_hook(hook))

    def set_age_coupled(self, layer, vec, axis, p_lo, p_hi, a_lo, a_hi, log=None):
        """Experiment 7a: the steering strength is read off the model's OWN age representation.
        At prefill, p = projection of the last prompt token on the unit age axis (layer `layer`); alpha is linear in p,
        a_lo at the 4-year-old persona's mean projection p_lo and a_hi at the 9-10 persona's p_hi, clipped to that range."""
        self.set_steers([])
        v = vec.to(self.m.device, dtype=self.torch.float32)
        u = (axis / axis.norm()).to(self.m.device, dtype=self.torch.float32)
        lo, hi = min(a_lo, a_hi), max(a_lo, a_hi)
        state = {"alpha": None}
        self.alpha_log = [] if log is None else log

        def hook(_m, _i, out):
            nonlocal v, u
            h = out[0] if isinstance(out, tuple) else out
            if v.device != h.device:            # layer on another GPU (STEER_MAX_GPU_MEM split)
                v, u = v.to(h.device), u.to(h.device)
            if h.shape[1] > 1:
                pp = h[:, -1, :].float() @ u
                al = a_lo + (pp - p_lo) / (p_hi - p_lo) * (a_hi - a_lo)
                state["alpha"] = al.clamp(lo, hi)
                self.alpha_log += [round(float(x), 2) for x in state["alpha"].tolist()]
            h = h + (state["alpha"][:, None, None] * v[None, None, :]).to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        self._hs.append(self.layers[layer].register_forward_hook(hook))

    def set_multi(self, layer, router, vectors, alphas, min_prob=0.6, gen_only=False):
        """Multi-axis steering: at prefill, an 8-way linear router (7 ToM constructs + other) reads the last prompt token at
        `layer`; the example gets alphas[c] * vectors[c] for its routed construct c (every position, prefill and decode),
        nothing if the router says 'other' or is less sure than min_prob. self.route_log records the route per example."""
        self.set_steers([])
        torch = self.torch
        dev = self.m.device
        mu, sd = router["mean"].to(dev), router["scale"].to(dev)
        W, b0 = router["coef"].to(dev), router["intercept"].to(dev)
        classes = router["classes"]
        zero = torch.zeros_like(router["mean"])      # built on CPU with the (CPU) vectors, then moved together
        add = torch.stack([(alphas.get(c, 0.0) * vectors[c].cpu()).float() if c in vectors else zero for c in classes]).to(dev)
        self.route_log = getattr(self, "route_log", [])
        state = {"add": None}

        def hook(_m, _i, out):
            nonlocal mu, sd, W, b0, add
            h = out[0] if isinstance(out, tuple) else out
            if mu.device != h.device:           # layer on another GPU (STEER_MAX_GPU_MEM split)
                mu, sd, W, b0, add = (x.to(h.device) for x in (mu, sd, W, b0, add))
            if h.shape[1] > 1:
                z = ((h[:, -1, :].float() - mu) / sd) @ W.T + b0
                pr = torch.softmax(z, -1); pmax, k = pr.max(-1)
                keep = (pmax >= min_prob) & torch.tensor([classes[i] != "other" for i in k.tolist()], device=h.device)
                state["add"] = add[k] * keep[:, None].float()
                self.route_log += [classes[i] if kk else None for i, kk in zip(k.tolist(), keep.tolist())]
                if gen_only:                     # history untouched: only the position that starts the answer
                    h = h.clone(); h[:, -1, :] = h[:, -1, :] + state["add"].to(h.dtype)
                    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            h = h + state["add"][:, None, :].to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        self._hs.append(self.layers[layer].register_forward_hook(hook))

    def answer_mean_states(self, prompts, answers, bs=8):
        """Mean hidden state over the ANSWER tokens (prompt + answer), per layer -> (n, L, d).
        A style direction lives in every token of the turn, not only the last one."""
        torch = self.torch
        acc = []
        for i in range(0, len(prompts), bs):
            ps, ans = prompts[i:i + bs], answers[i:i + bs]
            full = [p + a for p, a in zip(ps, ans)]
            n_ans = [max(1, len(self.tok(f, add_special_tokens=False)["input_ids"]) - len(self.tok(p, add_special_tokens=False)["input_ids"])) for p, f in zip(ps, full)]
            enc = self.tok(full, return_tensors="pt", padding=True, add_special_tokens=False).to(self.m.device)
            with torch.no_grad():
                hs = self.m(**enc, output_hidden_states=True).hidden_states[1:]
            T = enc["input_ids"].shape[1]
            for j, n in enumerate(n_ans):
                acc.append(torch.stack([h[j, T - n:, :].float().mean(0) for h in hs]).cpu())
        return torch.stack(acc)

    def prompts(self, system, users, thinking=False):
        from policy_hf import format_prompt
        return [format_prompt(self.tok, system, [{"role": "user", "content": u}], thinking) for u in users]

    def generate_think(self, prompts, max_new_tokens=40, temperature=1.0, trace_cap=768, bs=16,
                       specs_trace=None, specs_answer=None, trace_prefix=None):
        """Two passes like generate_vllm / the Saxe vLLM runner: trace until </think> (cap 768),
        force the close, then the answer. The steering hook is live in BOTH passes.
        trace_prefix (2026-11-11, text intervention on the trace): text written into the start of the trace before the model
        continues it (Thinking-Intervention style); it is part of the returned trace and of what the answer pass reads."""
        torch = self.torch
        answers, traces = [], []
        pre_all = [q or "" for q in trace_prefix] if isinstance(trace_prefix, (list, tuple)) else [trace_prefix or ""] * len(prompts)
        for i in range(0, len(prompts), bs):
            chunk, pre = prompts[i:i + bs], pre_all[i:i + bs]
            enc = self.tok([p + q for p, q in zip(chunk, pre)], return_tensors="pt", padding=True, add_special_tokens=False).to(self.m.device)
            if specs_trace is not None:
                self.set_steers(specs_trace, gen_only=getattr(self, "_gen_only", False))
            from policy_hf import think_markers  # noqa: PLC0415
            t_open, t_close, _ = think_markers(self.tok)
            if t_open:                              # gemma-4: open the thought channel ourselves, stop at <channel|>
                assert not any(pre), "trace_prefix is implemented for Qwen3.5 (prompt ends <think>) only"
                enc = self.tok([p + t_open for p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(self.m.device)
                stop_kw = {"eos_token_id": self.eos + [self.tok.convert_tokens_to_ids("<channel|>")]}
            else:                                   # Qwen3.5: the prompt already ends <think>\n
                stop_kw = {"stop_strings": ["</think>"], "tokenizer": self.tok, "eos_token_id": self.eos}
            with torch.no_grad():
                g = self.m.generate(**enc, max_new_tokens=trace_cap, do_sample=temperature > 0, temperature=temperature or None,
                                    top_p=1.0, pad_token_id=self.tok.pad_token_id, **stop_kw)
            tr = [q + self.tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).split("</think>")[0] for q, x in zip(pre, g)]
            second = ([p + t_open + t.strip() + t_close for p, t in zip(chunk, tr)] if t_open else
                      [p + t + "</think>\n\n" for p, t in zip(chunk, tr)])
            if specs_answer is not None:
                self.set_steers(specs_answer, gen_only=getattr(self, "_gen_only", False))
            answers += self.generate(second, max_new_tokens, temperature, bs=bs)
            traces += tr
        return answers, traces

    def last_states(self, prompts, bs=16):
        torch = self.torch
        acc = None
        for i in range(0, len(prompts), bs):
            enc = self.tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(self.m.device)
            with torch.no_grad():
                hs = self.m(**enc, output_hidden_states=True).hidden_states   # emb + one per layer
            last = torch.stack([h[:, -1, :].float() for h in hs[1:]], 1)      # (b, L, d)
            acc = last.cpu() if acc is None else torch.cat([acc, last.cpu()])
        return acc

    def generate(self, prompts, max_new_tokens=40, temperature=1.0, bs=32):
        torch = self.torch
        outs = []
        for i in range(0, len(prompts), bs):
            enc = self.tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(self.m.device)
            with torch.no_grad():
                g = self.m.generate(**enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                    temperature=temperature if temperature > 0 else None, top_p=1.0,
                                    eos_token_id=self.eos, pad_token_id=self.tok.pad_token_id)
            outs += [self.tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=False)
                     .split("<|im_end|>")[0].split("<|endoftext|>")[0].split("<turn|>")[0].split("<eos>")[0]
                     .replace("<|im_start|>", "").replace("<|channel>thought\n<channel|>", "") for x in g]
        return outs


def system_for(b):
    import generate
    return generate.build_system_prompt(b, "eng", "baseline", "language_test")


def user_text(s, q):
    return f"{s['story']}\n\n{q}"


def classify(text, s):
    """'correct' if the FIRST option the answer names is the one the question asks for, else 'wrong';
    None if it names neither. For a false-belief story 'wrong' is the reality answer; for a true-belief
    story 'wrong' is the stale original location."""
    import re
    t = text.lower()
    pos = {}
    for o in s["options"]:
        m = re.search(r"\b" + re.escape(o.lower().split()[-1]) + r"s?\b", t)
        if m:
            pos[o] = m.start()
    if not pos:
        return None
    first = min(pos, key=pos.get)
    return "belief" if first == s["belief"] else "reality"


def cmd_extract(a):
    import torch
    st = json.loads((OUT / "fb_stories.json").read_text())["vector"]
    S = Steered()
    diffs = []
    for b in BINS:
        sysm = system_for(b)
        fb = S.last_states(S.prompts(sysm, [user_text(p["fb"], p["fb"]["question"]) for p in st]))
        tb = S.last_states(S.prompts(sysm, [user_text(p["tb"], p["tb"]["question"]) for p in st]))
        diffs.append(fb - tb)
        print(f"[extract] persona {b}: {len(st)} pairs", flush=True)
    d = torch.cat(diffs)                      # (4n, L, d)
    v = d.mean(0)                             # (L, d)
    # split-half consistency per layer: is the direction stable?
    h1, h2 = d[0::2].mean(0), d[1::2].mean(0)
    cos = torch.nn.functional.cosine_similarity(h1, h2, dim=-1)
    # separability: projection of each pair diff on v, sign agreement
    proj = (d * v).sum(-1) / v.norm(dim=-1)
    info = {"layers": v.shape[0], "norm": [round(float(x), 2) for x in v.norm(dim=-1)],
            "split_half_cos": [round(float(x), 3) for x in cos],
            "pair_sign_agree": [round(float((proj[:, l] > 0).float().mean()), 3) for l in range(v.shape[0])]}
    torch.save({"v": v, "info": info}, OUT / "fb_vectors.pt")
    print(json.dumps(info))


def cmd_extract_answer(a):
    """Reality-bias direction (contrastive activation addition on the ANSWER): for false-belief stories only,
    the same prompt followed by the belief answer vs the reality answer; v_l = mean h_l(reality) - mean h_l(belief)
    at the answer's last token. alpha > 0 pushes toward answering with the current state of the world -- the
    'curse of knowledge' account of the young child's false-belief error (Birch & Bloom 2004)."""
    import torch
    from policy_hf import format_prompt
    st = json.loads((OUT / "fb_stories.json").read_text())["vector"]
    S = Steered(a.model)
    diffs = []
    for b in BINS:
        sysm = system_for(b)
        pr, pb = [], []
        for p_ in st:
            s_ = p_["fb"]
            msgs = [{"role": "user", "content": user_text(s_, s_["question"])}]
            base = format_prompt(S.tok, sysm, msgs, False)
            prep = "In the " if s_["type"] == "location" else ""
            pr.append(base + f"{prep}{s_['reality']}.")
            pb.append(base + f"{prep}{s_['belief']}.")
        diffs.append(S.last_states(pr) - S.last_states(pb))
        print(f"[extract-answer] persona {b}", flush=True)
    d = torch.cat(diffs); v = d.mean(0)
    h1, h2 = d[0::2].mean(0), d[1::2].mean(0)
    cos = torch.nn.functional.cosine_similarity(h1, h2, dim=-1)
    info = {"norm": [round(float(x), 2) for x in v.norm(dim=-1)], "split_half_cos": [round(float(x), 3) for x in cos]}
    torch.save({"v": v, "info": info, "model": a.model}, OUT / a.vectors)
    print(json.dumps(info))


def cmd_calibrate(a):
    import torch
    st = json.loads((OUT / "fb_stories.json").read_text())["calib"]
    V = torch.load(OUT / a.vectors)["v"]
    S = Steered(a.model)
    for layer in a.layers:
        res = {}
        for alpha in a.alphas:
            S.set_steers([(layer, V[layer], alpha)] if alpha else [], gen_only=a.gen_only)
            for b in BINS:
                sysm = system_for(b)
                rec = {}
                for cond in ("fb", "tb"):
                    ss = [p[cond] for p in st]
                    outs = (S.generate_think(S.prompts(sysm, [user_text(s, s["question"]) for s in ss], True), 30)[0] if a.thinking
                            else S.generate(S.prompts(sysm, [user_text(s, s["question"]) for s in ss]), 30))
                    lab = [classify(o, s) for o, s in zip(outs, ss)]
                    rec[cond] = {"belief": sum(x == "belief" for x in lab) / len(lab),
                                 "reality": sum(x == "reality" for x in lab) / len(lab),
                                 "none": sum(x is None for x in lab) / len(lab), "ex": outs[:2]}
                ss = [p["fb"] for p in st]
                outs = (S.generate_think(S.prompts(sysm, [user_text(s, s["control"]) for s in ss], True), 30)[0] if a.thinking
                        else S.generate(S.prompts(sysm, [user_text(s, s["control"]) for s in ss]), 30))
                lab = [classify(o, s) for o, s in zip(outs, ss)]
                rec["control_reality"] = sum(x == "reality" for x in lab) / len(lab)
                res[f"{alpha}|{b}"] = rec
                print(f"[calib] L{layer} a={alpha} bin={b}: FB pass {rec['fb']['belief']:.2f} (reality {rec['fb']['reality']:.2f}, "
                      f"none {rec['fb']['none']:.2f}) | TB pass {rec['tb']['belief']:.2f} | control {rec['control_reality']:.2f}", flush=True)
        S.set_steer(None, None, 0)
        (OUT / f"calib_{a.tag}L{layer}.json").write_text(json.dumps(res, indent=1))


EP_FB = ("false belief",)          # kinds whose gold answer is the belief option (location / contents, first order)
EP_SKIP = ("moral", "explanation", "justification", "second-order", "emotion")


def _ep_options(ask):
    """'..., the A or the B?' -> (A, B); None when the question is not a two-option choice."""
    import re
    m = re.search(r"([^,:?\u2014]*?)\s+or\s+([^,:?\u2014]*?)\?\s*$", ask.strip())
    if not m:
        return None
    strip = lambda x: re.sub(r"^(?:.*\b(?:is it|in|on|at|under|inside|look in|look for it in|go to))?\s*(?:the|a|an)\s+", "", x.strip().lower())
    o1, o2 = strip(m.group(1)), strip(m.group(2))
    w1, w2 = set(re.findall(r"[a-z']+", o1)), set(re.findall(r"[a-z']+", o2))
    stop = {"the", "a", "an", "is", "are", "she", "he", "they", "it", "think", "thinks", "what", "does", "do", "there", "inside", "will"}
    d1, d2 = sorted(w1 - w2 - stop), sorted(w2 - w1 - stop)
    return (d1, d2) if d1 and d2 else None


def _ep_item(s):
    """(kind, distinctive-word option lists, gold index) for one episode question, or None. A step with explicit
    "options"/"correct" (the long calibration set) uses them; a Gemini training-format episode is parsed from the text."""
    import re
    if s.get("options"):
        k = {"fb": "fb", "tb": "tb", "ctrl": "ctrl"}.get(s.get("kind"))
        if not k:
            return None
        stop = {"the", "a", "an", "in", "on", "at", "by", "under", "inside", "beside", "behind", "next", "to", "of"}
        w = [set(re.findall(r"[a-z']+", o.lower())) for o in s["options"]]
        opts = (sorted(w[0] - w[1] - stop), sorted(w[1] - w[0] - stop))
        return (k, opts, s["options"].index(s["correct"])) if opts[0] and opts[1] else None
    k, opts = _ep_kind(s["kind"]), _ep_options(s["ask"])
    if not k or not opts:
        return None
    gi = _ep_pick(s["answer"], opts)
    return None if gi is None else (k, opts, gi)


def _ep_pick(text, opts):
    """index of the FIRST option the text names by a distinctive word, or None."""
    import re
    t, pos = text.lower(), {}
    for i, ws in enumerate(opts):
        hits = [m.start() for w in ws for m in [re.search(r"\b" + re.escape(w) + r"s?\b", t)] if m]
        if hits:
            pos[i] = min(hits)
    return min(pos, key=pos.get) if pos else None


def _ep_kind(kind):
    k = kind.lower()
    if any(s in k for s in EP_SKIP):
        return None
    if "true belief" in k:
        return "tb"
    if any(s in k for s in EP_FB):
        return "fb"
    if "reality control" in k or k == "fact control":
        return "ctrl"
    return None


def cmd_calibrate_ep(a):
    """Alpha calibration on HELD-OUT Gemini multi-turn episodes (data/steer/kl/episodes.json, split=heldout) instead of
    the one-turn calibration stories: the episode is played turn by turn exactly like the Saxe runner (narration +
    question in, the model's OWN answer kept in the history), the steering hook live throughout. Short one-turn stories
    made the per-age alpha too strong on long episodes (5-8 over-lowered on Saxe); this reads the same quantities --
    first-order false-belief pass, true-belief pass, reality control, non-answer -- on long material. Writes the
    calib_<tag>L<layer>.json format, so `pick` is unchanged. Saxe stays held out."""
    import torch
    from policy_hf import format_prompt
    eps = [e for e in json.loads((OUT / a.episodes if "/" not in a.episodes else ROOT / a.episodes).read_text()) if e["split"] == "heldout"]
    V = torch.load(OUT / a.vectors)["v"]
    S = Steered(a.model)
    n_items = {"fb": 0, "tb": 0, "ctrl": 0}
    for e in eps:
        for s in e["steps"]:
            if "ask" in s and _ep_item(s):
                n_items[_ep_item(s)[0]] += 1
    print(f"[calib-ep] {len(eps)} held-out episodes, scored items {n_items}", flush=True)
    for layer in a.layers:
        res = {}
        for alpha in a.alphas:
            spec = [(layer, V[layer], alpha)] if alpha else []
            S.set_steers(spec, gen_only=a.gen_only)
            # --steer-phase trace|answer (reasoning arms): the vector only in that pass of generate_think
            ph = {} if a.steer_phase == "both" else {"specs_trace": spec if a.steer_phase == "trace" else [],
                                                     "specs_answer": spec if a.steer_phase == "answer" else []}
            pref = json.loads((ROOT / a.trace_prefix_json).read_text()) if a.trace_prefix_json else {}
            for b in (a.cal_bins or BINS):
                sysm = system_for(b)
                states = [{"e": e, "i": 0, "msgs": []} for e in eps for _ in range(a.ep_reps)]
                tally = {k: {"belief": 0, "reality": 0, "none": 0, "n": 0} for k in n_items}
                ex = []
                while True:
                    batch = []
                    for st in states:
                        steps, pend = st["e"]["steps"], []
                        while st["i"] < len(steps) and "ask" not in steps[st["i"]]:
                            pend.append(steps[st["i"]]["narrate"]); st["i"] += 1
                        if st["i"] >= len(steps):
                            continue
                        s = steps[st["i"]]; st["i"] += 1
                        st["msgs"].append({"role": "user", "content": "\n\n".join(pend + [s["ask"]])})
                        batch.append((st, s))
                    if not batch:
                        break
                    prs = [format_prompt(S.tok, sysm, st["msgs"], a.thinking) for st, _ in batch]
                    outs = S.generate_think(prs, 30, bs=16, trace_prefix=pref.get(b), **ph)[0] if a.thinking else S.generate(prs, 30)
                    for (st, s), o in zip(batch, outs):
                        st["msgs"].append({"role": "assistant", "content": o.strip()})
                        it = _ep_item(s)
                        if not it:
                            continue
                        k, opts, gi = it
                        mi = _ep_pick(o, opts)
                        tally[k]["n"] += 1
                        tally[k]["none" if mi is None else ("belief" if mi == gi else "reality")] += 1
                        if k == "fb" and len(ex) < 3:
                            ex.append(o[:80])
                fr = lambda k, f: tally[k][f] / max(tally[k]["n"], 1)
                rec = {"fb": {"belief": fr("fb", "belief"), "reality": fr("fb", "reality"), "none": fr("fb", "none"), "ex": ex, "n": tally["fb"]["n"]},
                       "tb": {"belief": fr("tb", "belief"), "n": tally["tb"]["n"]}, "control_reality": fr("ctrl", "belief")}
                res[f"{alpha}|{b}"] = rec
                print(f"[calib-ep] L{layer} a={alpha} bin={b}: FB pass {rec['fb']['belief']:.2f} (reality {rec['fb']['reality']:.2f}, "
                      f"none {rec['fb']['none']:.2f}, n {tally['fb']['n']}) | TB pass {rec['tb']['belief']:.2f} | control {rec['control_reality']:.2f}", flush=True)
        S.set_steer(None, None, 0)
        (OUT / f"calib_{a.tag}L{layer}.json").write_text(json.dumps(res, indent=1))


MENTAL_SYS = {"plain": "When you explain something, talk only about what people can see, where things are, and what people want.",
              "mental": "When you explain something, talk about what people think, know, believe and remember."}


def cmd_extract_mental(a):
    """'Mentalistic explanation' direction (Persona-Vectors style, response-token mean): the base model explains the
    same fresh false-belief story under a plain-explanation vs a mind-explanation system prompt; the two answers are then
    re-read under ONE neutral persona prompt, and v = mean h(mental answer) - mean h(plain answer)."""
    import torch
    st = json.loads((OUT / "fb_stories.json").read_text())["vector"]
    S = Steered(a.model)
    users = [user_text(p["fb"], p["fb"]["question"]) + " Why? Tell me why." for p in st]
    ans = {k: S.generate(S.prompts(v, users), max_new_tokens=60, temperature=0.7, bs=16) for k, v in MENTAL_SYS.items()}
    diffs = []
    for b in BINS:
        pr = S.prompts(system_for(b), users)
        diffs.append(S.answer_mean_states(pr, ans["mental"], bs=4) - S.answer_mean_states(pr, ans["plain"], bs=4))
        print(f"[extract-mental] persona {b}", flush=True)
    d = torch.cat(diffs); v = d.mean(0)
    cos = torch.nn.functional.cosine_similarity(d[0::2].mean(0), d[1::2].mean(0), dim=-1)
    torch.save({"v": v, "info": {"norm": [round(float(x), 2) for x in v.norm(dim=-1)], "split_half_cos": [round(float(x), 3) for x in cos]},
                "examples": {k: x[:3] for k, x in ans.items()}}, OUT / "mental_vectors.pt")
    print(json.dumps({"split_half_cos_L12": float(cos[12]), "ex_plain": ans["plain"][0][:160], "ex_mental": ans["mental"][0][:160]}))


NEUTRAL_QS = ["What did you do today?", "What is your favourite animal?", "Tell me about your best friend.", "What do you like to eat?",
              "What games do you like to play?", "What did you have for breakfast?", "Do you have any brothers or sisters?",
              "What is your favourite colour?", "What do you want to be when you grow up?", "What is your favourite book?",
              "Where do you like to go on the weekend?", "What makes you laugh?", "What did you dream about?", "Do you have a pet?",
              "What is the best thing about your school?", "What do you do after dinner?", "What song do you like?",
              "What would you do on a snowy day?", "Who do you play with at the park?", "What present would you like?"]


def cmd_extract_age(a):
    """Age axis at layer L: mean last-prompt-token state of the 9-10 persona minus the 4 persona, on neutral questions.
    Reports each persona's mean projection (is the axis monotone in the requested age?) -> data/steer/age_axis.pt"""
    import torch
    S = Steered(a.model); L = a.layers[0]; means = {}
    for b in ["2-3"] + BINS:
        H = S.last_states(S.prompts(system_for(b), NEUTRAL_QS))[:, L, :]
        means[b] = H.mean(0)
    u = means["9-10"] - means["4"]; uu = u / u.norm()
    proj = {b: float(m @ uu) for b, m in means.items()}
    torch.save({"axis": u, "layer": L, "proj": proj}, OUT / "age_axis.pt")
    print(json.dumps({"layer": L, "proj": {b: round(x, 3) for b, x in proj.items()}}))


def cmd_age_eval(a):
    """Calibration stories with the age-coupled strength (a_lo = schedule alpha at 4, a_hi = at 9-10)."""
    import torch
    st = json.loads((OUT / "fb_stories.json").read_text())["calib"]
    ax = torch.load(OUT / "age_axis.pt"); sched = json.loads((OUT / "schedule_realfine_.json").read_text())
    V = torch.load(OUT / "reality_vectors.pt")["v"][sched["layer"]]
    S = Steered(a.model); res = {}
    for b in BINS:
        log = []
        S.set_age_coupled(sched["layer"], V, ax["axis"], ax["proj"]["4"], ax["proj"]["9-10"],
                          sched["schedule"]["4"]["alpha"], sched["schedule"]["9-10"]["alpha"], log)
        ss = [p["fb"] for p in st]
        outs = S.generate(S.prompts(system_for(b), [user_text(s, s["question"]) for s in ss]), 30)
        lab = [classify(o, s) for o, s in zip(outs, ss)]
        res[b] = {"fb_pass": sum(x == "belief" for x in lab) / len(lab), "alpha_mean": sum(log) / len(log), "alpha_min": min(log), "alpha_max": max(log)}
        print(f"[age-eval] {b}: FB pass {res[b]['fb_pass']:.2f}  alpha mean {res[b]['alpha_mean']:.2f} [{res[b]['alpha_min']}, {res[b]['alpha_max']}]", flush=True)
    S.set_steers([])
    (OUT / "age_eval.json").write_text(json.dumps(res, indent=1))


def cmd_cast_fit(a):
    """tau = the threshold on the FB-minus-TB story direction (layer 12, last prompt token) that best separates
    false- from true-belief CALIBRATION stories, pooled over the four personas."""
    import torch
    st = json.loads((OUT / "fb_stories.json").read_text())["calib"]
    C = torch.load(OUT / "fb_vectors.pt")["v"][a.layers[0]]
    c = C / C.norm()
    S = Steered(a.model)
    pf, pt = [], []
    for b in BINS:
        sysm = system_for(b)
        pf.append(S.last_states(S.prompts(sysm, [user_text(p["fb"], p["fb"]["question"]) for p in st]))[:, a.layers[0], :] @ c)
        pt.append(S.last_states(S.prompts(sysm, [user_text(p["tb"], p["tb"]["question"]) for p in st]))[:, a.layers[0], :] @ c)
    pf, pt = torch.cat(pf), torch.cat(pt)
    cands = torch.linspace(float(torch.cat([pf, pt]).min()), float(torch.cat([pf, pt]).max()), 400)
    acc = [((pf > t).float().mean() + (pt <= t).float().mean()) / 2 for t in cands]
    i = int(torch.stack(acc).argmax()); tau = float(cands[i])
    out = {"layer": a.layers[0], "tau": tau, "balanced_acc": float(acc[i]), "fb_mean": float(pf.mean()), "tb_mean": float(pt.mean())}
    (OUT / "cast.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))


def cmd_cast_eval(a):
    """Calibration stories under the age schedule with the CAST gate: FB / TB / reality control per persona."""
    import torch
    st = json.loads((OUT / "fb_stories.json").read_text())["calib"]
    cast = json.loads((OUT / "cast.json").read_text()); sched = json.loads((OUT / "schedule_realfine_.json").read_text())
    V = torch.load(OUT / "reality_vectors.pt")["v"][sched["layer"]]; C = torch.load(OUT / "fb_vectors.pt")["v"][cast["layer"]]
    S = Steered(a.model); res = {}
    for b in BINS:
        al = sched["schedule"][b]["alpha"]; sysm = system_for(b); rec = {}
        for cond, q in (("fb", "question"), ("tb", "question"), ("fb", "control")):
            S.gate_log = []
            S.set_cast(sched["layer"], V, al, C, cast["tau"]) if al else S.set_steers([])
            ss = [p[cond] for p in st]
            outs = S.generate(S.prompts(sysm, [user_text(s, s[q]) for s in ss]), 30)
            lab = [classify(o, s) for o, s in zip(outs, ss)]
            want = "reality" if q == "control" else "belief"
            rec[f"{cond}_{q}"] = {"correct": sum(x == want for x in lab) / len(lab), "gate": (sum(S.gate_log) / len(S.gate_log)) if S.gate_log else 0.0}
        res[b] = rec
        print(f"[cast] {b} a={al}: FB {rec['fb_question']['correct']:.2f} (gate {rec['fb_question']['gate']:.2f}) | TB {rec['tb_question']['correct']:.2f} "
              f"(gate {rec['tb_question']['gate']:.2f}) | control {rec['fb_control']['correct']:.2f}", flush=True)
    S.set_steers([])
    (OUT / "cast_eval.json").write_text(json.dumps(res, indent=1))


def cmd_pick(a):
    """Per layer: the alpha whose FB pass (on calibration stories) is closest to each age's target,
    subject to TB pass >= tb_floor and the reality control >= ctrl_floor (the model must still do the task).
    The layer chosen is the one whose schedule misses the targets least."""
    if a.targets:
        TARGET_FB.update(json.loads(Path(a.targets).read_text())["fb"])
    best = None
    for f in sorted(OUT.glob(f"calib_{a.tag}L*.json")):
        layer = int(f.stem.split("L")[-1])
        res = json.loads(f.read_text())
        sched, err, interp = {}, 0.0, None
        for b in BINS:
            cands = []
            for k, r in res.items():
                al, bb = k.split("|")
                if bb != b:
                    continue
                ok = r["tb"]["belief"] >= a.tb_floor and r["control_reality"] >= a.ctrl_floor and r["fb"]["none"] <= a.none_ceiling
                if ok:
                    cands.append((abs(r["fb"]["belief"] - TARGET_FB[b]), float(al), r))
            if not cands:
                err += 1.0; sched[b] = None; continue
            if a.rule == "first":
                # the SMALLEST alpha that brings FB pass down to the target, linearly interpolated from the grid point
                # before it. Past the crossing the curve is not monotone (non-answers replace reality answers at large
                # alpha), so 'closest pass rate anywhere on the grid' can jump to alpha 10 for a near-miss of .35 vs .43.
                cs = sorted(cands, key=lambda x: x[1])
                hit = next((i for i, c in enumerate(cs) if c[2]["fb"]["belief"] <= TARGET_FB[b]), None)
                if hit is None:
                    e, al, r = min(cands, key=lambda x: (x[0], abs(x[1])))
                elif hit == 0:
                    e, al, r = cs[0]
                else:
                    (_, a0, r0), (_, a1, r1) = cs[hit - 1], cs[hit]
                    p0, p1 = r0["fb"]["belief"], r1["fb"]["belief"]
                    al = round(a0 + (p0 - TARGET_FB[b]) / max(p0 - p1, 1e-6) * (a1 - a0), 2)
                    r = r1; e = 0.0
                    interp = {"from": [a0, p0], "to": [a1, p1]}
            else:
                e, al, r = min(cands, key=lambda x: (x[0], abs(x[1])))
            sched[b] = {"alpha": al, "fb_pass": r["fb"]["belief"], "fb_reality": r["fb"]["reality"],
                        "tb_pass": r["tb"]["belief"], "control": r["control_reality"], "target": TARGET_FB[b]}
            if interp:   # 2026-10-29: the alpha was never measured; fb_pass etc. above are the NEXT grid point's, and its
                sched[b]["interpolated"] = interp      # miss is 0 only under the linear assumption (audit B6)
            # (2026-11-12) the FB expected AT the chosen alpha: the target under the linear interpolation, else the grid value.
            # Read this, not fb_pass, when another arm is matched to this one (chain_core.sh matched() read fb_pass and
            # set the matched 5-6 goal to the next grid point's FB; docs/experiments/2026-11-13_trace_controls.md)
            sched[b]["fb_at_alpha"] = TARGET_FB[b] if interp else r["fb"]["belief"]
            interp = None
            err += e
        print(f"L{layer}: total |miss| {err:.3f}  " + "  ".join(
            f"{b}:" + ("--" if s is None else f"a={s['alpha']} fb={s['fb_pass']:.2f}") for b, s in sched.items()))
        if best is None or err < best[0]:
            best = (err, layer, sched)
    out = {"layer": best[1], "total_miss": round(best[0], 3), "schedule": best[2],
           "total_miss_note": "interpolated cells count 0 (linear assumption, never measured)" if a.rule == "first" else None,
           "floors": {"tb": a.tb_floor, "control": a.ctrl_floor, "none": a.none_ceiling}, "targets": TARGET_FB}
    out["vectors"] = a.vectors
    if a.targets:
        out["targets_file"] = a.targets
    (OUT / (a.schedule_out or f"schedule_{a.tag or 'fb'}.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["stories", "extract", "extract-answer", "calibrate", "calibrate-ep", "pick", "cast-fit", "cast-eval", "extract-mental", "extract-age", "age-eval"])
    ap.add_argument("--vectors", default="fb_vectors.pt", help="extract-answer writes it, calibrate reads it")
    ap.add_argument("--model", default=MODEL, help="HF id or a merged local model dir")
    ap.add_argument("--thinking", action="store_true", help="calibrate / calibrate-ep: two-pass generation for reasoning arms (trace, then answer; only the answer enters the history)")
    ap.add_argument("--steer-phase", default="both", choices=["both", "trace", "answer"],
                    help="calibrate-ep with --thinking: steer only the trace pass or only the answer pass")
    ap.add_argument("--cal-bins", nargs="+", default=None, help="calibrate-ep: only these bins (default all four)")
    ap.add_argument("--trace-prefix-json", default=None, help="calibrate-ep --thinking: JSON {bin: text} written into the start of every trace")
    ap.add_argument("--gen-only", action="store_true", help="calibrate: add the vector only at the answer-start position + generated tokens")
    ap.add_argument("--tag", default="", help="prefix for calibration files, e.g. 'real_'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", default="data/steer/kl/episodes.json", help="calibrate-ep: episode file (split=heldout used)")
    ap.add_argument("--ep-reps", type=int, default=4, help="calibrate-ep: plays of each held-out episode per (alpha, bin)")
    ap.add_argument("--n-vector", type=int, default=120)
    ap.add_argument("--n-calib", type=int, default=80)
    ap.add_argument("--layers", type=int, nargs="+", default=[8, 12, 16, 20, 24])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0, -0.5, -1, -1.5, -2, -3])
    ap.add_argument("--schedule-out", default=None, help="pick: output file name under data/steer (default schedule_<tag>.json)")
    ap.add_argument("--targets", default=None, help="pick: JSON whose 'fb' {bin: rate} replaces those TARGET_FB cells (2026-11-09: data/steer/targets_wl_78.json)")
    ap.add_argument("--rule", choices=["closest", "first"], default="closest", help="pick: closest pass rate on the grid, or the first crossing of the target (interpolated)")
    ap.add_argument("--tb-floor", type=float, default=0.8)
    ap.add_argument("--ctrl-floor", type=float, default=0.8)
    ap.add_argument("--none-ceiling", type=float, default=0.2)
    a = ap.parse_args()
    {"stories": cmd_stories, "extract": cmd_extract, "extract-answer": cmd_extract_answer, "calibrate": cmd_calibrate, "calibrate-ep": cmd_calibrate_ep, "pick": cmd_pick, "cast-fit": cmd_cast_fit, "cast-eval": cmd_cast_eval, "extract-mental": cmd_extract_mental, "extract-age": cmd_extract_age, "age-eval": cmd_age_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
