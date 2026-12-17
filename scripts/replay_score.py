#!/usr/bin/env python3
"""Score a REPLAY run (generate.py --task replay): PAIRED comparison of each generated
child turn against the REAL child's utterance from the same CHILDES slot, plus a
contamination check.

Why paired: the free-run pipeline compares marginal distributions (generated rates vs
CHILDES bands) and inherits the register caveats; replay compares generated-vs-real
*in the identical context*, so topic/activity/elicitation cancel out slot by slot.

Three blocks, by epistemic strength (mirrors tom_probe_eval's layering):
  [1] PAIRED surface deltas (gen − gold per slot, then mean ± sd):
        turn length (tokens)            -- how much the model says where the child spoke
        subordinators per token         -- unit-invariant FORM anchor
        function-word ratio             -- unit-invariant FORM anchor
      Positive delta = over-mature relative to the real child in the same context.
      sign: fraction of slots with gen > gold. NOT 0.5 at calibration when slots tie (two
      1-token turns with no subordinator tie): `ps_gen_gt_gold` = P(gen>gold) + 0.5*P(tie) is
      the tie-aware probability of superiority (0.5 = calibrated), with the higher / lower /
      tie shares alongside (2026-10-29).
  [2] CONTAMINATION check: CHILDES is public -- the model may recall the transcript's
      true continuation. Reports token-Jaccard(gen, gold) and the share of suspect
      slots (Jaccard >= --overlap-thresh on gold turns >= 4 tokens). High overlap means
      the paired deltas are conservative (copying gold deflates them) and the run is
      memorization-suspect, not imitation.
  [3] pointer to the band view: the same file scores through surface_score / tom_score
      unchanged (rows carry utterance/tokens) -- replay does not replace band scoring,
      it adds the paired control.

Usage:
  python scripts/replay_score.py --generated data/generated/eng/replay_5-6.jsonl
  python scripts/replay_score.py --self-test
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_norms import FUNCTION_WORDS, SUBORDINATORS  # noqa: E402


# --------------------------------------------------------------------------- #
# per-turn metrics (unit-invariant per-token rates + turn length)
# --------------------------------------------------------------------------- #
def turn_metrics(tokens: list[str]) -> dict:
    low = [t.lower() for t in tokens]
    n = len(low)
    return {
        "len": n,
        "subord_per_token": (sum(t in SUBORDINATORS for t in low) / n) if n else 0.0,
        "func_ratio": (sum(t in FUNCTION_WORDS for t in low) / n) if n else 0.0,
    }


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = {t.lower() for t in a}, {t.lower() for t in b}
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0


def slot_key(r: dict) -> str:
    """Identity of a replay slot. `slot_id` alone is NOT unique: it is `<file stem>:<speaker>:<line>`,
    and a few corpora reuse a file name in two folders (Wells Neil/020225 vs Jack/020225, Gleason
    Father/olivia vs Mother/olivia -- 3 of 500 slots at 2-3 in replay_contexts_v2test.json). Grouping
    on it merged two slots into one turn, so the gold-as-response control read dlen +0.03 instead of
    0. The gold turn disambiguates; seeds and generated rows both carry it."""
    return f"{r['slot_id']}|{r.get('gold', '')}"


def pair_slots(rows: list[dict]) -> list[dict]:
    """Group generated rows by slot_id and rebuild the full generated TURN (rows are
    sentence-split at save time), paired with that slot's gold child turn."""
    by_slot: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_slot[slot_key(r)].append(r)
    pairs = []
    for sid, rs in sorted(by_slot.items()):
        gen_tokens = [t for r in rs for t in r["tokens"]]
        gold_tokens = rs[0]["gold"].split()
        pairs.append({"slot_id": rs[0]["slot_id"], "slot_key": sid, "gen": turn_metrics(gen_tokens),
                      "gold": turn_metrics(gold_tokens),
                      "overlap": jaccard(gen_tokens, gold_tokens),
                      "gold_n_tokens": len(gold_tokens),
                      "exact": " ".join(gen_tokens).lower() == rs[0]["gold"].lower(),
                      # 3-role provenance (2026-09-03): a child answering a PEER is in a
                      # different register from the same child answering an adult, and the
                      # two were indistinguishable while every non-CHI speaker was `adult`
                      "prompt_role": rs[0].get("prompt_role", "adult"),
                      "target_speaker": rs[0].get("target_speaker", "CHI")})
    return pairs


def sign_shares(deltas: list[float]) -> dict:
    """Higher / lower / tie shares of paired deltas and the tie-aware probability of superiority.

    2026-10-29: `frac_gen_higher` (kept, the published column) counts a tie as "not higher", so
    it reads 0.5 at calibration only when no slot ties. Per-token rates tie constantly (a 2-token
    turn with no subordinator vs a 1-token gold: both 0), e.g. subordinators at age 4 read ~0.15
    while gen>gold outnumbered gen<gold 3:1. P(gen>gold) + 0.5*P(tie) restores the 0.5 anchor
    (Vargha-Delaney A / common-language effect size, paired form)."""
    n = len(deltas)
    if not n:
        return {"frac_gen_higher": None, "frac_gen_lower": None, "frac_tie": None, "ps_gen_gt_gold": None}
    hi, lo = sum(d > 0 for d in deltas) / n, sum(d < 0 for d in deltas) / n
    tie = 1.0 - hi - lo
    return {"frac_gen_higher": hi, "frac_gen_lower": lo, "frac_tie": tie, "ps_gen_gt_gold": hi + 0.5 * tie}


def paired_report(pairs: list[dict], overlap_thresh: float = 0.6) -> dict:
    out = {"n_slots": len(pairs), "metrics": {}, "contamination": {}}
    for m in ("len", "subord_per_token", "func_ratio"):
        deltas = [p["gen"][m] - p["gold"][m] for p in pairs]
        out["metrics"][m] = {
            "gen_mean": statistics.fmean(p["gen"][m] for p in pairs),
            "gold_mean": statistics.fmean(p["gold"][m] for p in pairs),
            "delta_mean": statistics.fmean(deltas),
            "delta_sd": statistics.pstdev(deltas) if len(deltas) > 1 else 0.0,
            **sign_shares(deltas),   # frac_gen_higher (legacy, ties = not higher) + lower/tie + ps_gen_gt_gold
        }
    eligible = [p for p in pairs if p["gold_n_tokens"] >= 4]
    suspects = [p for p in eligible if p["overlap"] >= overlap_thresh]
    out["contamination"] = {
        "overlap_mean": statistics.fmean(p["overlap"] for p in pairs),
        "suspect_rate": (len(suspects) / len(eligible)) if eligible else None,
        "n_eligible": len(eligible),
        "exact_matches": sum(p["exact"] for p in pairs),
        "suspect_slots": [p["slot_id"] for p in suspects][:10],
    }
    return out


def print_report(rep: dict, overlap_thresh: float) -> None:
    print(f"\n[1] PAIRED surface deltas (gen − gold, same CHILDES slot; n={rep['n_slots']} slots)")
    print(f"  {'metric':20} {'gen':>8} {'gold':>8} {'delta':>9} {'(sd)':>8}  gen>gold  <gold   tie  PS(tie-aware)")
    for m, v in rep["metrics"].items():
        print(f"  {m:20} {v['gen_mean']:8.3f} {v['gold_mean']:8.3f} {v['delta_mean']:+9.3f} "
              f"({v['delta_sd']:5.3f})  {v['frac_gen_higher']:8.2f} {v['frac_gen_lower']:5.2f} {v['frac_tie']:5.2f}  "
              f"{v['ps_gen_gt_gold']:.2f}")
    print("  -> positive delta = over-mature vs the real child in the SAME context; "
          "PS = P(gen>gold) + 0.5*P(tie), 0.5 ~= calibrated (gen>gold alone is not, when slots tie)")

    c = rep["contamination"]
    print(f"\n[2] CONTAMINATION check (CHILDES is public -- recall of the true continuation?)")
    print(f"  mean token-Jaccard(gen, gold): {c['overlap_mean']:.3f}   exact matches: {c['exact_matches']}")
    if c["suspect_rate"] is not None:
        print(f"  suspect slots (Jaccard>={overlap_thresh}, gold>=4 tok): "
              f"{c['suspect_rate']:.1%} of {c['n_eligible']}"
              + (f"   e.g. {', '.join(c['suspect_slots'][:5])}" if c["suspect_slots"] else ""))
    print("  -> high overlap = memorization-suspect; paired deltas then read conservative")

    print("\n[3] band view: the same file scores through the band pipeline unchanged --")
    print("    surface_score.py --transcript <file> --c-unit-split / tom_score.py --transcript <file>")


# --------------------------------------------------------------------------- #
def _self_test() -> None:
    """Over-mature generation vs short gold -> positive deltas; one copied slot -> flagged."""
    def rows_for(sid, gen_utts, gold):
        return [{"slot_id": sid, "tokens": u.split(), "gold": gold} for u in gen_utts]
    rows = (rows_for("a:1", ["I went to the park because it was sunny",
                             "and we played until mom said to stop"], "me park") +
            rows_for("a:2", ["yes I think the dog wanted food"], "doggy want food") +
            rows_for("a:3", ["the cat sat on the warm mat"], "the cat sat on the warm mat"))
    rep = paired_report(pair_slots(rows))
    assert rep["n_slots"] == 3
    assert rep["metrics"]["len"]["delta_mean"] > 0, "over-mature gen must read positive"
    assert rep["metrics"]["subord_per_token"]["gen_mean"] > 0
    assert rep["contamination"]["exact_matches"] == 1, "copied slot must be flagged"
    assert rep["contamination"]["suspect_rate"] and rep["contamination"]["suspect_rate"] > 0
    # tie-aware sign (2026-10-29): 6 ties, 3 higher, 1 lower -> legacy 0.30, PS 0.30 + 0.5*0.60 = 0.60
    ss = sign_shares([0, 0, 0, 0, 0, 0, .1, .2, .3, -.1])
    assert abs(ss["frac_gen_higher"] - .3) < 1e-9 and abs(ss["frac_tie"] - .6) < 1e-9
    assert abs(ss["ps_gen_gt_gold"] - .6) < 1e-9
    print_report(rep, 0.6)
    print("\nself-test OK (positive deltas on over-mature gen; copied slot flagged)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--generated", help="replay JSONL from generate.py --task replay")
    ap.add_argument("--overlap-thresh", type=float, default=0.6)
    ap.add_argument("--json", action="store_true", help="emit the report as JSON")
    ap.add_argument("--by-prompt-role", action="store_true",
                    help="split the paired deltas by who prompted the turn (adult vs peer). "
                         "Peer register is measurably more verbose in the gold, so a single "
                         "pooled delta mixes two targets")
    ap.add_argument("--keep-task-slots", action="store_true",
                    help="also score slots from task sessions (picture task, language test, "
                         "explain task, read-aloud, interview). Default drops them")
    ap.add_argument("--seeds", default="data/seeds/replay_contexts_v2test.json",
                    help="where to read a slot's activity when the transcript itself carries no tag "
                         "(anything generated before activity tagging)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return
    if not args.generated:
        ap.error("--generated required (or --self-test)")
    rows = [json.loads(l) for l in Path(args.generated).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("slot_id")]
    if not args.keep_task_slots:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import activity_tag  # noqa: PLC0415
        before = len(rows)
        if any(r.get("activity") for r in rows):
            rows = [r for r in rows if activity_tag.is_conversational_activity(r.get("activity"))]
        else:
            # written before activity tagging (positive control, Exp 7 arms): the tag is not in the
            # transcript, so read it from the seed file -- otherwise those arms silently keep every
            # slot while the tagged arms lose a fifth, and the arms stop being comparable.
            seeds = json.loads(Path(args.seeds).read_text(encoding="utf-8"))
            keep = {sl["slot_id"] for lang, bins in seeds.items() if not lang.startswith("_")
                    for arr in bins.values() for sl in arr
                    if activity_tag.is_conversational_activity(sl.get("activity"))}
            rows = [r for r in rows if r.get("slot_id") in keep]
        if before != len(rows):
            print(f"[slots] dropped {before - len(rows)} of {before} rows from task sessions "
                  f"(picture/language-test/explain/read-aloud/interview); --keep-task-slots keeps them")
    if not rows:
        sys.exit("no replay rows (need generate.py --task replay output)")
    pairs = pair_slots(rows)
    rep = paired_report(pairs, args.overlap_thresh)
    if args.by_prompt_role:
        rep["by_prompt_role"] = {
            role: paired_report(sub, args.overlap_thresh)
            for role in ("adult", "peer")
            if (sub := [p for p in pairs if p["prompt_role"] == role])
        }
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"replay file: {args.generated}   ({len(rows)} generated utts)")
        print_report(rep, args.overlap_thresh)
        for role, sub in rep.get("by_prompt_role", {}).items():
            print(f"\n[4] prompted by {role.upper()}  (n={sub['n_slots']} slots)")
            print(f"  {'metric':20} {'gen':>8} {'gold':>8} {'delta':>9}  gen>gold   tie  PS(tie-aware)")
            for m, v in sub["metrics"].items():
                print(f"  {m:20} {v['gen_mean']:8.3f} {v['gold_mean']:8.3f} "
                      f"{v['delta_mean']:+9.3f}  {v['frac_gen_higher']:8.2f} {v['frac_tie']:5.2f}  {v['ps_gen_gt_gold']:.2f}")


if __name__ == "__main__":
    main()
