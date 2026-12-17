#!/usr/bin/env python3
"""Part-3 pairs answered by the unsteered model: the same story units, repetition and A/B positions as
the human-evaluation items, with each side's answers replaced by the unsteered (alpha 0) run of the
same child-style model. The 9-10 side is the same run in both, so only the younger side changes.

Usage
  python scripts/human_eval/build_unsteered_items.py \
      --steered data/generated/eng/saxe/HE_BALT_27b_at4own --unsteered data/generated/eng/saxe/HF_27b_at4nokl_s0 \
      --out data/human_eval/items_unsteered.json
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import build_items as BI  # noqa: E402


def load(run: str) -> dict:
    d = {}
    for line in (Path(run) / "scored_llm-gemini.jsonl").read_text().splitlines():
        r = json.loads(line); d[(r["story"], r["target_bin"], r["rep"], r["qid"])] = r
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", default="data/human_eval/items.json")
    ap.add_argument("--key", default="data/human_eval/key.json")
    ap.add_argument("--booklet", default="data/probes/saxe_booklet.json")
    ap.add_argument("--steered", required=True)
    ap.add_argument("--unsteered", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = json.loads(Path(a.items).read_text())["task5"]
    key = json.loads(Path(a.key).read_text())
    book = json.loads(Path(a.booklet).read_text())
    steps = {s["id"]: s["steps"] for b in book["booklets"] for s in b["stories"]}
    ST, UN = load(a.steered), load(a.unsteered)
    calm = lambda x: re.sub(r"\.?\s*!+", ".", re.sub(r"\?!+", "?", x.strip()))
    units = {}
    for story, grp, pre, q1, mid, q2 in BI.SAXE_UNITS:
        units[(story, steps[story][q2]["qid"])] = (q1, q2)
    out, meta, miss = [], {}, 0
    for it in items:
        k = key[it["id"]]; story, q2id = k["unit"].split(":"); q1, q2 = units[(story, q2id)]
        S = steps[story]; y, o = k["pair"].split("|"); rep = k["rep"]
        older_side = k["older"]; young_side = "B" if older_side == "A" else "A"
        side_bin = {older_side: o, young_side: y}
        for s in "AB":   # the steered answers reproduce the item text
            st = [calm(ST[(story, side_bin[s], rep, S[q]["qid"])]["response"]) for q in (q1, q2)]
            assert st == it[s], (it["id"], s)
        new, got = dict(it), {}
        for s in "AB":
            rs = [UN.get((story, side_bin[s], rep, S[q]["qid"])) for q in (q1, q2)]
            if not all(r and r["response"].strip() for r in rs):
                got = None; break
            new[s] = [calm(r["response"]) for r in rs]; got[s] = [r["score"] for r in rs]
        if got is None:
            miss += 1; continue
        out.append(new)
        meta[it["id"]] = {"pair": k["pair"], "older": older_side, "concept": k["concept"], "tom_un": got, "tom_st": k["tom"]}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False))
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print("items", len(out), "missing", miss, collections.Counter(m["pair"] for m in meta.values()))


if __name__ == "__main__":
    main()
