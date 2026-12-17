#!/usr/bin/env python3
"""A child-REGISTER direction for base Qwen3.5-9B -- can form be steered the way the reality bias was?

Direction. On TRAIN slots only (data/train_sft/sft, the SFT corpus -- never the TEST replay seeds):
the same replay prompt followed by (a) the real child's turn, (b) base 9B's own turn for that slot.
v_l = mean over answer tokens of h_l(child) - h_l(base), pooled over bins. Adding alpha * v_l pushes
the model's turn toward how the child answered that kind of context.

Calibration. alpha is chosen PER REQUESTED BIN on the child-disjoint TRAIN dev slots
(data/train_sft/dev_replay_contexts.json) so that the mean turn-length gap to the real child is ~0.
TEST slots are only used by `replay`, once, with the schedule fixed.

Subcommands
  base-turns  base 9B answers N TRAIN slots per bin            -> data/steer/form_base_turns.json
  extract     child-minus-base direction per layer              -> data/steer/form_vectors.pt
  calibrate   --layer L --alphas ... on dev slots               -> data/steer/form_calib_L{L}.json
  pick        per-bin alpha with |dlen| minimal                 -> data/steer/form_schedule.json
  replay      TEST replay (v2test seeds) with the form schedule, optionally + the reality-bias schedule
              -> data/generated/eng/steer/<label>/replay_{bin}.jsonl  (ladder / ladder_ci / pairwise read it)
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("scripts", "scripts/train", "scripts/steer"):
    sys.path.insert(0, str(ROOT / p))
from belief_steer import Steered, OUT, MODEL  # noqa: E402

BINS = ["2-3", "4", "5-6", "7-8", "9-10"]
SFT_DIR = ROOT / "data/train_sft/sft/eng"
DEV = ROOT / "data/train_sft/dev_replay_contexts.json"
TEST = ROOT / "data/seeds/replay_contexts_v2test.json"


def slot_prompts(S, slots, b, thinking=False, strategy="baseline"):
    from generate_vllm import build_prompts
    prompts, used = build_prompts(S.tok, slots, b, "eng", strategy, None, thinking)
    return prompts, used


def gold_text(slot):
    return "\n".join(slot.get("gold_utts") or [slot["gold"]])


def ntok(t):
    return len(t.split())


def cmd_base_turns(a):
    rng = random.Random(a.seed)
    S = Steered(a.model)
    out = {}
    for b in BINS:
        rows = [json.loads(l) for l in (SFT_DIR / f"{b}.jsonl").open(encoding="utf-8")]
        pick = rng.sample(rows, min(a.n, len(rows)))
        prompts, _ = slot_prompts(S, pick, b)
        gens = S.generate(prompts, max_new_tokens=160, temperature=1.0, bs=8)
        out[b] = [{"slot": s, "base": g.strip()} for s, g in zip(pick, gens)]
        print(f"[base-turns] {b}: {len(pick)}  base mean tok {statistics.mean(ntok(g) for g in gens):.1f} "
              f"vs child {statistics.mean(ntok(gold_text(s)) for s in pick):.1f}", flush=True)
    (OUT / "form_base_turns.json").write_text(json.dumps(out, ensure_ascii=False))


def cmd_extract(a):
    import torch
    data = json.loads((OUT / "form_base_turns.json").read_text())
    S = Steered(a.model)
    diffs = []
    for b in BINS:
        items = [x for x in data[b] if x["base"]]
        prompts, _ = slot_prompts(S, [x["slot"] for x in items], b)
        hc = S.answer_mean_states(prompts, [gold_text(x["slot"]) for x in items], bs=4)
        hb = S.answer_mean_states(prompts, [x["base"] for x in items], bs=4)
        diffs.append(hc - hb)
        print(f"[form-extract] {b}: {len(items)} pairs", flush=True)
    d = torch.cat(diffs); v = d.mean(0)
    cos = torch.nn.functional.cosine_similarity(d[0::2].mean(0), d[1::2].mean(0), dim=-1)
    info = {"norm": [round(float(x), 2) for x in v.norm(dim=-1)], "split_half_cos": [round(float(x), 3) for x in cos]}
    torch.save({"v": v, "info": info}, OUT / "form_vectors.pt")
    print(json.dumps(info))


def form_stats(gens, slots):
    dl = [ntok(g) - ntok(gold_text(s)) for g, s in zip(gens, slots)]
    return {"dlen": statistics.mean(dl), "absd": statistics.mean(abs(x) for x in dl),
            "le2": sum(ntok(g) <= 2 for g in gens) / len(gens), "gold_le2": sum(ntok(gold_text(s)) <= 2 for s in slots) / len(slots),
            "empty": sum(not g.strip() for g in gens) / len(gens), "ex": gens[:3]}


def cmd_calibrate(a):
    import torch
    V = torch.load(OUT / a.vectors)["v"]
    dev = json.loads(DEV.read_text())["eng"]
    rng = random.Random(a.seed)
    S = Steered(a.model)
    res = {}
    for b in BINS:
        slots = rng.sample(dev[b], min(a.n, len(dev[b])))
        prompts, _ = slot_prompts(S, slots, b)
        for al in a.alphas:
            S.set_steers([(a.layer, V[a.layer], al)])
            gens = [g.strip() for g in S.generate(prompts, max_new_tokens=160, temperature=1.0, bs=8)]
            r = form_stats(gens, slots)
            res[f"{al}|{b}"] = r
            print(f"[form-calib] L{a.layer} a={al} {b}: dlen {r['dlen']:+.2f} |d| {r['absd']:.2f} le2 {r['le2']:.2f} "
                  f"(gold {r['gold_le2']:.2f}) empty {r['empty']:.2f} | {r['ex'][0][:60]!r}", flush=True)
    S.set_steers([])
    (OUT / f"form_calib_{a.tag}L{a.layer}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def cmd_pick(a):
    best = None
    for f in sorted(OUT.glob(f"form_calib_{a.tag}L*.json")):
        L = int(f.stem.split("L")[-1]); res = json.loads(f.read_text())
        sched, err = {}, 0.0
        for b in BINS:
            c = [(abs(r["dlen"]) + abs(r["le2"] - r["gold_le2"]) * 10, float(k.split("|")[0]), r)
                 for k, r in res.items() if k.split("|")[1] == b and r["empty"] <= 0.1]
            e, al, r = min(c, key=lambda x: (x[0], abs(x[1])))
            sched[b] = {"alpha": al, "dlen": round(r["dlen"], 2), "le2": round(r["le2"], 3), "gold_le2": round(r["gold_le2"], 3)}
            err += e
        print(f"L{L}: err {err:.2f} " + " ".join(f"{b}:a={s['alpha']} dlen={s['dlen']:+.2f} le2={s['le2']:.2f}" for b, s in sched.items()))
        if best is None or err < best[0]:
            best = (err, L, sched)
    out = {"layer": best[1], "schedule": best[2], "criterion": "|dlen| + 10*|le2 - gold_le2| on TRAIN dev slots, empty <= .1"}
    out["vectors"] = a.vectors
    (OUT / f"form_schedule{a.tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_replay(a):
    import torch
    from generate_vllm import rows_from_output
    fs = json.loads((OUT / f"form_schedule{a.tag}.json").read_text()) if a.form else None
    FV = torch.load(OUT / a.vectors)["v"] if a.form else None
    rs = json.loads((OUT / a.real_schedule).read_text()) if a.reality else None
    RV = torch.load(OUT / a.real_vectors)["v"] if a.reality else None
    seeds = json.loads((ROOT / a.seeds if a.seeds else TEST).read_text())["eng"]
    S = Steered(a.model)
    od = ROOT / "data/generated/eng/steer" / a.label
    od.mkdir(parents=True, exist_ok=True)
    pref = json.loads((ROOT / a.trace_prefix_json).read_text()) if a.trace_prefix_json else {}
    for b in a.bins:
        specs = []
        if fs:
            specs.append((fs["layer"], FV[fs["layer"]], fs["schedule"][b]["alpha"]))
        if rs and b in rs["schedule"] and rs["schedule"][b]:
            specs.append((rs["layer"], RV[rs["layer"]], rs["schedule"][b]["alpha"]))
        S.set_steers(specs)
        # age sweep: hold the CONTEXT fixed (slots of --context-bin), vary only the requested age b (and its alpha)
        slots = seeds[a.context_bin][:a.n_slots] if a.context_bin else seeds[b]
        prompts, used = slot_prompts(S, slots, b, a.thinking, a.strategy)
        if a.thinking:                     # reasoning arm: trace pass then answer pass, steering live in both
            ph = {} if a.steer_phase == "both" else {"specs_trace": specs if a.steer_phase == "trace" else [],
                                                     "specs_answer": specs if a.steer_phase == "answer" else []}
            gens, traces = S.generate_think(prompts, max_new_tokens=256, temperature=1.0, bs=2 if "gemma" in a.model.lower() else 8,
                                            trace_cap=256, trace_prefix=pref.get(b), **ph)   # = the vLLM replay's --think-budget 256
        else:
            bs = 2 if "gemma" in a.model.lower() else 8      # gemma-4 under HF: OOM at 8 (see saxe_booklet_run)
            gens, traces = S.generate(prompts, max_new_tokens=256, temperature=1.0, bs=bs), [None] * len(prompts)
        with (od / f"replay_{b}.jsonl").open("w", encoding="utf-8") as f:
            for g, tr, (slot, act) in zip(gens, traces, used):
                for r in rows_from_output(g, slot, act, b, "eng", a.label, a.strategy):
                    if tr is not None:
                        r["think_trace"] = tr
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[form-replay] {a.label} {b}: {len(slots)} slots, specs {[(l, al) for l, _, al in specs]}", flush=True)
    (od / "steer_manifest.json").write_text(json.dumps({"model": a.model, "strategy": a.strategy, "form": fs, "reality": rs,
                                                         "trace_prefix": pref or None}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["base-turns", "extract", "calibrate", "pick", "replay"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0, 2, 4, 6, 8, 12])
    ap.add_argument("--label", default="base_form")
    ap.add_argument("--strategy", default="baseline", help="replay: system-prompt strategy (generate.build_system_prompt), e.g. teacher")
    ap.add_argument("--bins", nargs="+", default=BINS)
    ap.add_argument("--form", action="store_true")
    ap.add_argument("--reality", action="store_true")
    ap.add_argument("--vectors", default="form_vectors.pt", help="calibrate/replay: register vector file (e.g. bipo_vectors.pt)")
    ap.add_argument("--real-vectors", default="reality_vectors.pt", help="replay --reality: reality vector file (gemma: reality_vectors_gemma12b.pt)")
    ap.add_argument("--real-schedule", default="schedule_realfine_.json", help="replay --reality: schedule file in data/steer/")
    ap.add_argument("--thinking", action="store_true", help="replay: two-pass generation (reasoning arms)")
    ap.add_argument("--steer-phase", default="both", choices=["both", "trace", "answer"], help="replay --thinking: steer only that pass")
    ap.add_argument("--trace-prefix-json", default=None, help="replay --thinking: JSON {bin: text} written into the start of every trace")
    ap.add_argument("--context-bin", default=None, help="replay age sweep: take every slot from this bin; --bins are then REQUESTED ages")
    ap.add_argument("--n-slots", type=int, default=10000, help="replay age sweep: first N slots of --context-bin")
    ap.add_argument("--tag", default="", help="calibration/schedule file tag, e.g. bipo_")
    ap.add_argument("--seeds", default=None, help="replay: slot file instead of the v2test seeds (e.g. data/probes/age_questions.json with --context-bin Q)")
    a = ap.parse_args()
    {"base-turns": cmd_base_turns, "extract": cmd_extract, "calibrate": cmd_calibrate, "pick": cmd_pick, "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    main()
