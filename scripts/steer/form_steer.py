#!/usr/bin/env python3
"""Talk on the replay openings: the model continues each real conversation (test corpora) at the child's turn,
unsteered, with the reality direction at the per-age strength of a schedule (--reality), or with text written into the
start of its reasoning trace (--trace-prefix-json).

  python scripts/steer/form_steer.py replay --model M --thinking --bins 4 5-6 7-8 9-10 --label L --reality \
      --real-vectors reality_vectors_27b_at4own.pt --real-schedule schedule_lc27b_at4ownTP_wl78.json --steer-phase trace
  -> data/generated/eng/steer/<L>/replay_<age>.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("scripts", "scripts/train", "scripts/steer"):
    sys.path.insert(0, str(ROOT / p))
from belief_steer import Steered, OUT  # noqa: E402

BINS = ["4", "5-6", "7-8", "9-10"]
TEST = ROOT / "data/seeds/replay_contexts_v2test.json"


def slot_prompts(S, slots, b, thinking=False, strategy="baseline"):
    from generate_vllm import build_prompts
    prompts, used = build_prompts(S.tok, slots, b, "eng", strategy, None, thinking)
    return prompts, used


def cmd_replay(a):
    import torch
    from generate_vllm import rows_from_output
    rs = json.loads((OUT / a.real_schedule).read_text()) if a.reality else None
    RV = torch.load(OUT / a.real_vectors)["v"] if a.reality else None
    seeds = json.loads((ROOT / a.seeds if a.seeds else TEST).read_text())["eng"]
    S = Steered(a.model)
    od = ROOT / "data/generated/eng/steer" / a.label
    od.mkdir(parents=True, exist_ok=True)
    pref = json.loads((ROOT / a.trace_prefix_json).read_text()) if a.trace_prefix_json else {}
    for b in a.bins:
        specs = []
        if rs and b in rs["schedule"] and rs["schedule"][b]:
            specs.append((rs["layer"], RV[rs["layer"]], rs["schedule"][b]["alpha"]))
        S.set_steers(specs)
        # age sweep: hold the CONTEXT fixed (slots of --context-bin), vary only the requested age b (and its alpha)
        slots = seeds[a.context_bin][:a.n_slots] if a.context_bin else seeds[b]
        prompts, used = slot_prompts(S, slots, b, a.thinking, a.strategy)
        if a.thinking:                     # trace pass then answer pass; --steer-phase picks the steered pass(es)
            ph = {} if a.steer_phase == "both" else {"specs_trace": specs if a.steer_phase == "trace" else [],
                                                     "specs_answer": specs if a.steer_phase == "answer" else []}
            gens, traces = S.generate_think(prompts, max_new_tokens=256, temperature=1.0, bs=8,
                                            trace_cap=256, trace_prefix=pref.get(b), **ph)
        else:
            gens, traces = S.generate(prompts, max_new_tokens=256, temperature=1.0, bs=8), [None] * len(prompts)
        with (od / f"replay_{b}.jsonl").open("w", encoding="utf-8") as f:
            for g, tr, (slot, act) in zip(gens, traces, used):
                for r in rows_from_output(g, slot, act, b, "eng", a.label, a.strategy):
                    if tr is not None:
                        r["think_trace"] = tr
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[form-replay] {a.label} {b}: {len(slots)} slots, specs {[(l, al) for l, _, al in specs]}", flush=True)
    (od / "steer_manifest.json").write_text(json.dumps({"model": a.model, "strategy": a.strategy, "reality": rs,
                                                         "trace_prefix": pref or None}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["replay"])
    ap.add_argument("--model", required=True, help="merged model dir (or HF id)")
    ap.add_argument("--label", required=True, help="output folder under data/generated/eng/steer/")
    ap.add_argument("--strategy", default="baseline", help="system-prompt strategy (generate.build_system_prompt), e.g. teacher")
    ap.add_argument("--bins", nargs="+", default=BINS, help="requested ages")
    ap.add_argument("--reality", action="store_true", help="steer with --real-vectors at the strengths of --real-schedule")
    ap.add_argument("--real-vectors", default=None, help="--reality: direction file in data/steer/")
    ap.add_argument("--real-schedule", default=None, help="--reality: schedule file in data/steer/")
    ap.add_argument("--thinking", action="store_true", help="two-pass generation: reasoning trace, then the turn")
    ap.add_argument("--steer-phase", default="both", choices=["both", "trace", "answer"], help="--thinking: steer only that pass")
    ap.add_argument("--trace-prefix-json", default=None, help="--thinking: JSON {age: text} written into the start of every trace")
    ap.add_argument("--context-bin", default=None, help="age sweep: take every slot from this age; --bins are then REQUESTED ages")
    ap.add_argument("--n-slots", type=int, default=10000, help="age sweep: first N slots of --context-bin")
    ap.add_argument("--seeds", default=None, help="slot file instead of the replay openings (e.g. data/human_eval/slots.json)")
    a = ap.parse_args()
    if a.reality and not (a.real_vectors and a.real_schedule):
        ap.error("--reality needs --real-vectors and --real-schedule")
    cmd_replay(a)


if __name__ == "__main__":
    main()
