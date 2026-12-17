#!/usr/bin/env python3
"""Random control direction: a Gaussian draw per layer, scaled to the per-layer norm of a reality direction.

  python scripts/steer/random_direction.py --like reality_vectors_27b_at4own.pt --seed 3000 \
      --out random_vectors_27b_at4own.pt          # files live in data/steer/
Seeds used in the paper: 3000 / 3020 / 3030 for runs 1 / 2 / 3; further draws on run 1: 3010-3013.
"""
import argparse

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--like", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
v = torch.load(f"data/steer/{a.like}")["v"]
g = torch.Generator().manual_seed(a.seed)
r = torch.randn(v.shape, generator=g, dtype=v.dtype)
r = r / r.norm(dim=-1, keepdim=True) * v.norm(dim=-1, keepdim=True)
torch.save({"v": r, "info": {"kind": f"random gaussian, per-layer norm matched to {a.like}", "seed": a.seed}}, f"data/steer/{a.out}")
print(a.out, "cos with", a.like, "at layer 24:", round(float(torch.nn.functional.cosine_similarity(r[24], v[24], dim=0)), 4))
