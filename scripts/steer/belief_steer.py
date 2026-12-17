#!/usr/bin/env python3
"""The reality direction of a child-style model and its per-age steering strength.

Direction (extract-answer). On the 120 false-belief vector stories (data/steer/fb_stories.json, split "vector"), the
same prompt followed by the belief answer vs the reality answer; v_l = mean h_l(reality) - mean h_l(belief) at the
answer's last token, pooled over the four age prompts, reasoning off. alpha > 0 pushes toward answering with the
current state of the world (the young child's reality bias).

Calibration (calibrate-ep). The calibration stories (data/steer/long_calib.json) are played turn by turn like the ToM
test: narration + question in, the model's own answer kept in the history, reasoning trace then answer, with alpha * v
added at one layer in the trace pass, the answer pass or both. Each (alpha, age) cell records the false-belief pass
rate, the true-belief pass rate, the reality control and non-answers.

Strength (pick). Per age, the smallest alpha whose false-belief pass rate reaches the age's target (linear between the
two grid points around the crossing), among cells that keep the true-belief / control / non-answer floors.

Subcommands
  stories         write data/steer/fb_stories.json
  extract-answer  --model M --vectors F            -> data/steer/F
  calibrate-ep    --model M --vectors F --alphas ... --tag T   -> data/steer/calib_<T>L<layer>.json
  pick            --vectors F --tag T --schedule-out S         -> data/steer/S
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
BINS = ["4", "5-6", "7-8", "9-10"]
TARGET_FB = {"4": 0.4348, "5-6": 0.6875, "7-8": 0.85, "9-10": 1.0}   # W&L contents false belief; --targets replaces cells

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
    """A causal LM in transformers with residual-stream steering hooks."""

    def __init__(self, model):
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
        # generate() passes temperature and top_p only, so HF applies the model's generation_config top_k (20 for Qwen3.5)
        print(f"[steer] sampling top_k = {self.m.generation_config.top_k}", flush=True)
        self.layers = next(mod for n, mod in self.m.named_modules() if n.endswith("layers"))
        self._hs = []
        # a merged fine-tune's generation_config lists only <|endoftext|>; stop on <|im_end|> too, or HF generate runs past
        # the end of the turn and invents further turns
        vocab = self.tok.get_vocab()
        self.eos = [vocab[t] for t in ("<|im_end|>", "<|endoftext|>") if t in vocab]

    def set_steers(self, specs):
        """specs: list of (layer, vec, alpha); alpha * vec is added to that layer's output at every position."""
        for h in self._hs:
            h.remove()
        self._hs = []
        for layer, vec, alpha in specs:
            if alpha == 0:
                continue
            add = (alpha * vec).to(self.m.device, dtype=self.torch.bfloat16)

            def hook(_mod, _inp, out, add=add):
                h = out[0] if isinstance(out, tuple) else out
                if add.device != h.device:      # layer on another GPU (STEER_MAX_GPU_MEM split)
                    add = add.to(h.device)
                h = h + add
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            self._hs.append(self.layers[layer].register_forward_hook(hook))

    def generate_think(self, prompts, max_new_tokens=40, temperature=1.0, trace_cap=768, bs=16,
                       specs_trace=None, specs_answer=None, trace_prefix=None):
        """Two passes like the ToM-test runner: the trace until </think> (cap trace_cap), the close forced, then the
        answer. specs_trace / specs_answer re-arm the hooks (set_steers) for that pass; None keeps the vectors already set
        (steering in both passes). trace_prefix: text written at the start of the trace (one string, or one per prompt)
        before the model continues it; it is part of the returned trace and of what the answer pass reads."""
        torch = self.torch
        answers, traces = [], []
        pre_all = [q or "" for q in trace_prefix] if isinstance(trace_prefix, (list, tuple)) else [trace_prefix or ""] * len(prompts)
        for i in range(0, len(prompts), bs):
            chunk, pre = prompts[i:i + bs], pre_all[i:i + bs]
            enc = self.tok([p + q for p, q in zip(chunk, pre)], return_tensors="pt", padding=True, add_special_tokens=False).to(self.m.device)
            if specs_trace is not None:
                self.set_steers(specs_trace)
            with torch.no_grad():                   # the Qwen3.5 prompt already ends <think>\n
                g = self.m.generate(**enc, max_new_tokens=trace_cap, do_sample=temperature > 0, temperature=temperature or None,
                                    top_p=1.0, pad_token_id=self.tok.pad_token_id, stop_strings=["</think>"], tokenizer=self.tok,
                                    eos_token_id=self.eos)
            tr = [q + self.tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).split("</think>")[0] for q, x in zip(pre, g)]
            if specs_answer is not None:
                self.set_steers(specs_answer)
            answers += self.generate([p + t + "</think>\n\n" for p, t in zip(chunk, tr)], max_new_tokens, temperature, bs=bs)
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
                     .split("<|im_end|>")[0].split("<|endoftext|>")[0].replace("<|im_start|>", "") for x in g]
        return outs


def system_for(b):
    import generate
    return generate.build_system_prompt(b, "eng", "baseline", "language_test")


def user_text(s, q):
    return f"{s['story']}\n\n{q}"


def cmd_extract_answer(a):
    """Reality direction: false-belief vector stories, the same prompt followed by the reality answer vs the belief
    answer; v_l = mean h_l(reality) - mean h_l(belief) at the answer's last token, four age prompts, reasoning off."""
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


def _ep_item(s):
    """(kind, distinctive-word option lists, gold index) for one calibration question, or None (fact questions, and
    options whose words do not differ)."""
    import re
    k = {"fb": "fb", "tb": "tb", "ctrl": "ctrl"}.get(s.get("kind")) if s.get("options") else None
    if not k:
        return None
    stop = {"the", "a", "an", "in", "on", "at", "by", "under", "inside", "beside", "behind", "next", "to", "of"}
    w = [set(re.findall(r"[a-z']+", o.lower())) for o in s["options"]]
    opts = (sorted(w[0] - w[1] - stop), sorted(w[1] - w[0] - stop))
    return (k, opts, s["options"].index(s["correct"])) if opts[0] and opts[1] else None


def _ep_pick(text, opts):
    """index of the FIRST option the text names by a distinctive word, or None."""
    import re
    t, pos = text.lower(), {}
    for i, ws in enumerate(opts):
        hits = [m.start() for w in ws for m in [re.search(r"\b" + re.escape(w) + r"s?\b", t)] if m]
        if hits:
            pos[i] = min(hits)
    return min(pos, key=pos.get) if pos else None


def cmd_calibrate_ep(a):
    """Calibration on the long stories (--episodes, split=heldout): each story is played turn by turn like the ToM
    test (narration + question in, the model's own answer kept in the history), trace pass then answer pass, the
    vector live in the passes --steer-phase names. Reads the first-order false-belief pass, true-belief pass, reality
    control and non-answers per (alpha, age) -> data/steer/calib_<tag>L<layer>.json, the file `pick` reads."""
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
            S.set_steers(spec)
            # --steer-phase trace|answer: the vector only in that pass of generate_think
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
                    prs = [format_prompt(S.tok, sysm, st["msgs"], True) for st, _ in batch]
                    outs = S.generate_think(prs, 30, bs=16, trace_prefix=pref.get(b), **ph)[0]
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
        S.set_steers([])
        (OUT / f"calib_{a.tag}L{layer}.json").write_text(json.dumps(res, indent=1))


def cmd_pick(a):
    """Per layer and age: the smallest alpha that brings the false-belief pass down to the age's target, linearly
    interpolated from the grid point before the crossing, among cells with true-belief pass >= tb_floor, reality control
    >= ctrl_floor and non-answers <= none_ceiling. Past the crossing the curve is not monotone (non-answers replace
    reality answers at large alpha), so the first crossing is used, not the closest rate on the whole grid; if the
    target is never reached, the closest rate. The layer chosen is the one whose schedule misses the targets least."""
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
            sched[b] = {"alpha": al, "fb_pass": r["fb"]["belief"], "fb_reality": r["fb"]["reality"],
                        "tb_pass": r["tb"]["belief"], "control": r["control_reality"], "target": TARGET_FB[b]}
            if interp:   # the alpha was never measured: fb_pass etc. above are the NEXT grid point's, and its miss is 0
                sched[b]["interpolated"] = interp      # only under the linear assumption
            interp = None
            err += e
        print(f"L{layer}: total |miss| {err:.3f}  " + "  ".join(
            f"{b}:" + ("--" if s is None else f"a={s['alpha']} fb={s['fb_pass']:.2f}") for b, s in sched.items()))
        if best is None or err < best[0]:
            best = (err, layer, sched)
    out = {"layer": best[1], "total_miss": round(best[0], 3), "schedule": best[2],
           "total_miss_note": "interpolated cells count 0 (linear assumption, never measured)",
           "floors": {"tb": a.tb_floor, "control": a.ctrl_floor, "none": a.none_ceiling}, "targets": TARGET_FB}
    out["vectors"] = a.vectors
    if a.targets:
        out["targets_file"] = a.targets
    (OUT / (a.schedule_out or f"schedule_{a.tag or 'fb'}.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["stories", "extract-answer", "calibrate-ep", "pick"])
    ap.add_argument("--model", default=None, help="extract-answer, calibrate-ep: merged child-style model dir")
    ap.add_argument("--vectors", default=None, help="direction file under data/steer (extract-answer writes it; calibrate-ep "
                                                    "reads it; pick records it)")
    ap.add_argument("--steer-phase", default="both", choices=["both", "trace", "answer"],
                    help="calibrate-ep: steer the trace pass, the answer pass or both")
    ap.add_argument("--cal-bins", nargs="+", default=None, help="calibrate-ep: only these ages (default all four)")
    ap.add_argument("--trace-prefix-json", default=None, help="calibrate-ep: JSON {age: text} written into the start of every trace")
    ap.add_argument("--tag", default="", help="calibrate-ep / pick: prefix of the calibration files")
    ap.add_argument("--seed", type=int, default=0, help="stories")
    ap.add_argument("--episodes", default="data/steer/long_calib.json", help="calibrate-ep: calibration stories (split=heldout used)")
    ap.add_argument("--ep-reps", type=int, default=2, help="calibrate-ep: plays of each story per (alpha, age)")
    ap.add_argument("--n-vector", type=int, default=120, help="stories")
    ap.add_argument("--n-calib", type=int, default=80, help="stories")
    ap.add_argument("--layers", type=int, nargs="+", default=[24], help="calibrate-ep: steered layer(s)")
    ap.add_argument("--alphas", type=float, nargs="+", default=None, help="calibrate-ep: strengths")
    ap.add_argument("--schedule-out", default=None, help="pick: output file name under data/steer (default schedule_<tag>.json)")
    ap.add_argument("--targets", default=None, help="pick: JSON whose 'fb' {age: rate} replaces those TARGET_FB cells "
                                                    "(data/steer/targets_wl_78.json)")
    ap.add_argument("--tb-floor", type=float, default=0.0)
    ap.add_argument("--ctrl-floor", type=float, default=0.45)
    ap.add_argument("--none-ceiling", type=float, default=0.35)
    a = ap.parse_args()
    need = {"extract-answer": ("model", "vectors"), "calibrate-ep": ("model", "vectors", "alphas"), "pick": ("vectors",)}
    missing = [n for n in need.get(a.cmd, ()) if getattr(a, n) is None]
    if missing:
        ap.error(f"{a.cmd} needs " + " ".join("--" + n for n in missing))
    {"stories": cmd_stories, "extract-answer": cmd_extract_answer, "calibrate-ep": cmd_calibrate_ep, "pick": cmd_pick}[a.cmd](a)


if __name__ == "__main__":
    main()
