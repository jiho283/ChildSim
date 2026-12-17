#!/usr/bin/env python3
"""(2026-11-18, review: "transplanted both-phase trace is not compared") Transplant control, added AFTER the results.

Take the traces a both-phase-steered run already wrote and give each, as text, to an UNSTEERED answer pass of the same
child-style model (same prompt, same `prompt + trace + "</think>\\n\\n"` second pass as Steered.generate_think). Nothing is
steered here. If the both-phase talk cost / ToM drop comes from the trace, the transplant keeps it; if it comes from
steering the answer pass, the transplant loses it.

  replay : source = a both-phase replay dir (data/generated/eng/steer/<src>/replay_<bin>.jsonl, rows carry think_trace);
           slots whose source run wrote no row (empty turn) have no trace and are skipped (counted).
  booklet: source = a both-phase booklet run (rows + episodes_<B>.jsonl). Teacher-forced: step k's history is the source
           episode's own history up to k (its earlier visible answers and feedback lines), so only step k's answer pass
           changes. Rows are copied with `response` replaced; scoring recomputes everything from `response`.

  python scripts/paper/transplant.py replay  --model M --src q27_27b_at4own_steered --bin 4 --label hfXP_27b_at4own
  python scripts/paper/transplant.py booklet --model M --rows saxe/BALR_27b_at4own/booklet_B2_4.jsonl \
      --episodes saxe/steer_parts/BALR_27b_at4own_4/episodes_B2.jsonl --out saxe/XPB_27b_at4own
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/steer"))
G = ROOT / "data/generated/eng"


def second_pass(S, prompts, traces, max_new, bs=8):
    return S.generate([p + t + "</think>\n\n" for p, t in zip(prompts, traces)], max_new, 1.0, bs=bs)


def cmd_replay(a):
    from belief_steer import Steered
    from form_steer import TEST, slot_prompts
    from generate_vllm import rows_from_output
    src = {}
    for line in (G / "steer" / a.src / f"replay_{a.bin}.jsonl").open():
        r = json.loads(line)
        if r.get("think_trace") is not None:
            src.setdefault(r["slot_id"], r["think_trace"])
    od = G / "steer" / a.label
    assert not (od / f"replay_{a.bin}.jsonl").exists(), f"{od} exists; write to a new label"
    od.mkdir(parents=True, exist_ok=True)
    S = Steered(a.model)
    slots = json.loads(TEST.read_text())["eng"][a.bin]
    prompts, used = slot_prompts(S, slots, a.bin, True, "baseline")
    keep = [i for i, (s, _) in enumerate(used) if s["slot_id"] in src]
    print(f"[transplant-replay] {len(keep)} / {len(used)} slots have a source trace", flush=True)
    gens = second_pass(S, [prompts[i] for i in keep], [src[used[i][0]["slot_id"]] for i in keep], 256)
    with (od / f"replay_{a.bin}.jsonl").open("w", encoding="utf-8") as f:
        for g, i in zip(gens, keep):
            slot, act = used[i]
            for r in rows_from_output(g, slot, act, a.bin, "eng", a.label, "baseline"):
                r["think_trace"] = src[slot["slot_id"]]
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (od / "steer_manifest.json").write_text(json.dumps({"model": a.model, "transplant_from": a.src, "steer": None,
                                                         "slots_with_trace": len(keep), "slots": len(used)}, indent=1))


def cmd_booklet(a):
    from belief_steer import Steered
    from policy_hf import format_prompt
    import generate
    from saxe_booklet_run import ANSWER_MAX_TOKENS, EXPLAIN_MAX_TOKENS
    rows = [json.loads(l) for l in (G / a.rows).open()]
    eps = {e["episode"]: e for e in map(json.loads, (G / a.episodes).open())}
    out = G / a.out
    assert not out.exists(), f"{out} exists; write to a new dir"
    by_ep = {}
    for r in rows:
        by_ep.setdefault(r["episode"], []).append(r)
    jobs = {"long": [], "short": []}
    for ep, rs in by_ep.items():
        msgs, system = eps[ep]["messages"], eps[ep]["system"]
        assert len(msgs) == 2 * len(rs), (ep, len(msgs), len(rs))
        for k, r in enumerate(rs):
            assert not r.get("reask"), "re-asked rows need the re-ask history; none expected"
            hist = msgs[:2 * k] + [msgs[2 * k]]
            g = "long" if r.get("qtype") in ("Explanation", "Uncoded") else "short"
            jobs[g].append((r, system, hist))
    S = Steered(a.model)
    new = {}
    for g, js in jobs.items():
        mx = EXPLAIN_MAX_TOKENS if g == "long" else ANSWER_MAX_TOKENS
        prompts = [format_prompt(S.tok, sysm, h, True) for _, sysm, h in js]
        outs = second_pass(S, prompts, [r["think_trace"] or "" for r, _, _ in js], mx)
        for (r, _, _), o in zip(js, outs):
            new[(r["episode"], r["step_index"])] = generate.strip_reasoning(o or "").strip()
        print(f"[transplant-booklet] {g}: {len(js)} answers", flush=True)
    out.mkdir(parents=True)
    changed = 0
    with (out / Path(a.rows).name).open("w", encoding="utf-8") as f:
        for r in rows:
            r2 = dict(r)
            r2["response_source"] = r["response"]
            r2["response"] = new[(r["episode"], r["step_index"])]
            changed += r2["response"] != r["response"]
            r2["model"] = out.name
            r2["steer"] = {"transplant_from": r["model"], "answer_pass": "unsteered"}
            for k in ("runtime_choice", "runtime_correct"):
                r2.pop(k, None)
            f.write(json.dumps(r2, ensure_ascii=False) + "\n")
    print(f"[transplant-booklet] {len(rows)} rows, {changed} responses differ from the source -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["replay", "booklet"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--src"); ap.add_argument("--bin", default="4"); ap.add_argument("--label")
    ap.add_argument("--rows"); ap.add_argument("--episodes"); ap.add_argument("--out")
    a = ap.parse_args()
    {"replay": cmd_replay, "booklet": cmd_booklet}[a.cmd](a)


if __name__ == "__main__":
    main()
