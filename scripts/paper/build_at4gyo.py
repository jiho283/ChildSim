#!/usr/bin/env python3
"""(2026-11-18, third reviewer round, added AFTER the results) Training to fail by age, YOUNG AGES ONLY ("at4gyo").
Reviewers asked whether training to fail by age pulls the older ages down only because the older ages were also trained to
fail (at literature construct rates below the booklet children). This variant keeps the AT4g78 episode answers at 4 and 5-6
(age-graded, literature rates) and answers every 7-8 and 9-10 episode question correctly, taken from AT4c (the all-correct
assembly of the SAME 900 episodes, same order). Everything else is byte-identical to AT4g78:
  sft/eng/{2-3,4,5-6}.jsonl  <- data/train_sft_at4g78     sft/eng/{7-8,9-10}.jsonl <- data/train_sft_at4c
  (their CHILDES rows are identical; checked: same base rows, same 4,721 episode slot ids per bin in the same order)
  slot list                  <- data/steer/kl/subset_at4g78.json (equal to subset_at4c.json)
  episode traces             <- gold_at4g78 rows for bins 4 / 5-6, gold_at4c rows for 7-8 / 9-10 (same slot ids)
Writes data/train_sft_at4gyo, data/steer/kl/subset_at4gyo.json, data/train_sft/rationale/gold_at4gyo{,_27b}/eng."""
import json, os, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data"; G, C, Y = D / "train_sft_at4g78", D / "train_sft_at4c", D / "train_sft_at4gyo"
RAT = D / "train_sft/rationale"
OLD = {"4", "5-6"}
for p in (Y, RAT / "gold_at4gyo", RAT / "gold_at4gyo_27b"):
    if p.exists():          # derived outputs: rebuilt from scratch, as the other corpus builders do
        shutil.rmtree(p)
(Y / "sft/eng").mkdir(parents=True)
for f in G.iterdir():
    if f.is_symlink():
        os.symlink(os.readlink(f), Y / f.name)
for b in ["2-3", "4", "5-6", "7-8", "9-10"]:
    src = (G if b in OLD or b == "2-3" else C) / "sft/eng" / f"{b}.jsonl"
    shutil.copyfile(src, Y / "sft/eng" / f"{b}.jsonl")
shutil.copyfile(D / "steer/kl/subset_at4g78.json", D / "steer/kl/subset_at4gyo.json")
ge = [json.loads(l) for l in open(RAT / "gold_at4g78/eng/episodes.jsonl")]
ce = {r["slot_id"]: r for r in map(json.loads, open(RAT / "gold_at4c/eng/episodes.jsonl"))}
out, n = [], {"g": 0, "c": 0}
for r in ge:
    b = r["slot_id"].split(":")[2]
    if b in OLD:
        out.append(r); n["g"] += 1
    else:
        out.append(ce[r["slot_id"]]); n["c"] += 1
assert len(ce) == len(ge)
(RAT / "gold_at4gyo/eng").mkdir(parents=True)
for f in (RAT / "gold_at4g78/eng").iterdir():
    if f.is_symlink():
        os.symlink(os.readlink(f), RAT / "gold_at4gyo/eng" / f.name)
(RAT / "gold_at4gyo/eng/episodes.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n")
(RAT / "gold_at4gyo_27b/eng").mkdir(parents=True)
for f in (RAT / "gold_at4g78_27b/eng").iterdir():
    t = os.readlink(f)
    os.symlink("../../gold_at4gyo/eng/episodes.jsonl" if f.name == "episodes.jsonl" else t, RAT / "gold_at4gyo_27b/eng" / f.name)
# check
for b in ["4", "5-6", "7-8", "9-10"]:
    rows = [json.loads(l) for l in open(Y / "sft/eng" / f"{b}.jsonl")]
    ep = [r for r in rows if r.get("slot_id", "").startswith("ag:")]
    print(b, "rows", len(rows), "episode rows", len(ep), "pass rate", round(sum(r["tom_pass"] in (1, True) for r in ep) / len(ep), 3))
print("traces from at4g78", n["g"], "from at4c", n["c"])
