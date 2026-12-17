#!/usr/bin/env python3
"""The table scripts read the ToM-test arms from data/generated/eng/saxe/_frozen_1113/ (the snapshot the paper's
numbers were computed from, with a MANIFEST of sha256 sums). This rebuilds that folder as links to the arm folders
and writes a fresh MANIFEST.tsv. Run it once all ToM-test arms are scored.

  python scripts/paper/freeze_snapshot.py
"""
import hashlib
import os
from pathlib import Path

S = Path("data/generated/eng/saxe")
F = S / "_frozen_1113"
F.mkdir(exist_ok=True)
(F / "pre1110").mkdir(exist_ok=True)
(F / "early1110").mkdir(exist_ok=True)
ALIASES = {"pre1110/HF0_s0": "HF_27b_at4nokl_s0", "pre1110/BALT_s0": "BALT_27b_at4own", "pre1110/BALT_s2": "BALT_27b_at4nokl_s2own",
           "early1110/HF_27b_base_age": "HF_27b_base_age", "early1110/HF_27b_base_ability": "HF_27b_base_ability",
           "early1110/HF_27b_at4nokl_s0_ability": "HF_27b_at4nokl_s0_ability"}
links = {d.name: d.name for d in S.iterdir() if d.is_dir() and not d.name.startswith(("_", "steer_parts"))}
links.update(ALIASES)
rows = ["sha256\tlink\ttarget"]
for name, target in sorted(links.items()):
    src = S / target
    if not src.exists():
        continue
    dst = F / name
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(os.path.relpath(src, dst.parent), dst)
    for f in sorted(src.glob("*.jsonl")) + sorted(src.glob("*.json")):
        rows.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}\t{name}/{f.name}\t{target}")
(F / "MANIFEST.tsv").write_text("\n".join(rows) + "\n")
print(len(links), "arms linked under", F)
