"""(2026-11-17, review round: layer sweep) Mean residual norm per layer of a child-style model on the calibration stories.

The reality direction is an unnormalized mean difference, so the same alpha means a different relative push at each layer.
To compare placements across layers at a matched size, the sweep scales alpha by
    c_l = (||h_l|| / ||v_l||) / (||h_ref|| / ||v_ref||)
so that alpha_l * ||v_l|| / ||h_l|| equals alpha * ||v_ref|| / ||h_ref|| at the reference layer (24, the paper's layer).
||h_l|| is averaged over every token position of the first two story paragraphs of each calibration episode, under the age-4
system prompt with thinking on (the positions the trace pass steers include the prompt).
Writes data/steer/layer_norms_<tag>.json: {layer: {"h": mean ||h_l||, "v": ||v_l||, "c": c_l}}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "steer"))
sys.path.insert(0, str(ROOT / "scripts" / "train"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vectors", required=True, help="file under data/steer with v (L, d)")
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--ref-layer", type=int, default=24)
    ap.add_argument("--n-episodes", type=int, default=40)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    import torch
    from belief_steer import Steered, system_for
    from policy_hf import format_prompt
    v = torch.load(ROOT / "data/steer" / a.vectors, map_location="cpu")["v"].float()
    eps = json.loads((ROOT / "data/steer/long_calib.json").read_text())[: a.n_episodes]
    S = Steered(a.model)
    sysm = system_for("4")
    prompts = []
    for e in eps:
        text = "\n\n".join([s["narrate"] for s in e["steps"] if "narrate" in s][:2])
        prompts.append(format_prompt(S.tok, sysm, [{"role": "user", "content": text}], True))
    layers = sorted(set(a.layers) | {a.ref_layer})
    sums = {l: 0.0 for l in layers}
    n = 0
    for p in prompts:
        enc = S.tok([p], return_tensors="pt", add_special_tokens=False).to(S.m.device)
        with torch.no_grad():
            hs = S.m(**enc, output_hidden_states=True).hidden_states      # emb + one per layer; hs[l+1] = output of layer l
        for l in layers:
            sums[l] += hs[l + 1][0].float().norm(dim=-1).sum().item()
        n += enc["input_ids"].shape[1]
    h = {l: sums[l] / n for l in layers}
    vn = {l: v[l].norm().item() for l in layers}
    ref = h[a.ref_layer] / vn[a.ref_layer]
    out = {str(l): {"h": round(h[l], 2), "v": round(vn[l], 3), "c": round((h[l] / vn[l]) / ref, 3)} for l in layers}
    (ROOT / f"data/steer/layer_norms_{a.tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
