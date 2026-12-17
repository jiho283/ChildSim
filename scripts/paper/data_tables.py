#!/usr/bin/env python3
"""Data tables of Appendix A, from the files run/01_data.sh and run/02_train.sh build.

  Table 2  test corpora: children and ages in the whole test split (data/processed_v3/test/eng, ages 2-3 included),
           talk-test openings per age (data/seeds/replay_contexts_v2test.json) and the activity tags of each corpus's
           openings; the training corpora
  Table 3  per age: corpora and activities of the test openings, and of the child-style model's CHILDES training rows
           (data/train_sft_ep3 rows in data/steer/kl/subset_ep3.json; ToM episodes not counted)
  Table 4  sizes by age: utterances, children and corpora of the test and training splits (data/processed_v3, after
           the per-child caps), training pairs of the CHILDES SFT corpus (data/train_sft/manifest.json, before the
           rationale filter) and talk-test openings (those prompted by another child in parentheses)
  Table 5  turns removed as task or monologue, per rule (data/train_sft/manifest.json, key task_filter)
  Table 7  the rationale filter: pairs dropped (the 9B trace rejects the child's turn) and kept, on the full CHILDES SFT
           corpus (data/train_sft/rationale/gold_neutral, training shards), with the children's turn lengths

  python scripts/paper/data_tables.py
  -> data/generated/eng/paper/review_cpu/data_tables.{json,md}
"""
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/generated/eng/paper/review_cpu"
BINS = ["4", "5-6", "7-8", "9-10"]
ACT = {"mealtime": "meals", "play": "play", "explain_task": "explaining", "picture_task": "picture tasks",
       "language_test": "language tasks", "family_talk": "family talk", "book": "book reading", "read_aloud": "read-aloud",
       "classroom": "classroom", "media": "media", "interview": "interview", "solo": "solo", "unknown": "untagged"}


def ym(m):
    return f"{m // 12};{m % 12}"


def pct(c, n, k=None, digits=0):
    return ", ".join(f"{ACT.get(a, a)} {100 * v / n:.{digits}f}%" for a, v in c.most_common(k))


def corpora_tables(J, L):
    kids, ages, utts = defaultdict(set), defaultdict(list), 0
    for f in sorted((ROOT / "data/processed_v3/test/eng").glob("*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            kids[r["corpus"]].add(r["child_uid"]); ages[r["corpus"]].append(r["age_months"]); utts += 1
    S = json.loads((ROOT / "data/seeds/replay_contexts_v2test.json").read_text())["eng"]
    op, act = defaultdict(Counter), defaultdict(Counter)
    for b in BINS:
        for s in S[b]:
            op[s["corpus"]][b] += 1
            act[s["corpus"]][s.get("activity") or "unknown"] += 1
    train = sorted({json.loads(line)["corpus"] for f in (ROOT / "data/processed_v3/train/eng").glob("*.jsonl") for line in f.open()})
    J["table2"] = {"test_utterances": utts, "training_corpora": train, "corpora": {}}
    L += ["## Table 2. Test corpora", "", f"Test split: {utts:,} utterances (ages 2–3 included).", "",
          "| corpus | children | ages | openings, " + " / ".join(BINS) + " | activities in the openings |", "|---|---|---|---|---|"]
    for c in sorted(op, key=lambda c: -sum(op[c].values())):
        n = sum(act[c].values())
        J["table2"]["corpora"][c] = {"children": len(kids[c]), "ages": [min(ages[c]), max(ages[c])], "openings": dict(op[c]),
                                     "activities": {a: v / n for a, v in act[c].items()}, "n_openings": n}
        L.append(f"| {c} | {len(kids[c])} | {ym(min(ages[c]))}–{ym(max(ages[c]))} | "
                 + " / ".join(str(op[c][b]) if op[c][b] else "--" for b in BINS) + f" | {pct(act[c], n)} ({n} openings) |")
    L += ["", f"Training corpora ({len(train)}): " + ", ".join(train) + "; plus TalkMoves (9–10, added by build_sft_corpus.py).", ""]

    sub = set(json.loads((ROOT / "data/steer/kl/subset_ep3.json").read_text()))
    J["table3"] = {}
    L += ["## Table 3. Test openings and training turns by age", "",
          "| age | test: corpora | test: activities | training: corpora | training: activities | training rows |", "|---|---|---|---|---|---|"]
    for b in BINS:
        tc, ta = Counter(s["corpus"] for s in S[b]), Counter(s.get("activity") or "unknown" for s in S[b])
        rc, ra = Counter(), Counter()
        for line in (ROOT / f"data/train_sft_ep3/sft/eng/{b}.jsonl").open():
            r = json.loads(line)
            if r["slot_id"] in sub and r.get("age_source") != "synthetic":
                rc[r["corpus"]] += 1; ra[r.get("activity") or "unknown"] += 1
        n, m = len(S[b]), sum(rc.values())
        J["table3"][b] = {"test_corpora": {k: v / n for k, v in tc.items()}, "test_activities": {k: v / n for k, v in ta.items()},
                          "train_corpora": {k: v / m for k, v in rc.items()}, "train_activities": {k: v / m for k, v in ra.items()},
                          "train_rows": m}
        L.append(f"| {b} | " + ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in tc.most_common(4)) + f" | {pct(ta, n)} | "
                 + ", ".join(f"{k} {100 * v / m:.0f}%" for k, v in rc.most_common(4)) + f" | {pct(ra, m, digits=1)} | {m:,} |")
    L.append("")


def sizes(J, L):
    S = json.loads((ROOT / "data/seeds/replay_contexts_v2test.json").read_text())["eng"]
    man = json.loads((ROOT / "data/train_sft/manifest.json").read_text())
    rows, tot = {}, Counter()
    for b in ["2-3"] + BINS:
        r = {}
        for side in ("test", "train"):
            n, kids, corp = 0, set(), set()
            for line in (ROOT / f"data/processed_v3/{side}/eng/{b}.jsonl").open():
                x = json.loads(line); n += 1; kids.add(x["child_uid"]); corp.add(x["corpus"])
            r[side] = {"utterances": n, "children": len(kids), "corpora": len(corp)}
            tot[side] += n
        r["pairs"] = man["bins"][b]["sft"]["slots"]; tot["pairs"] += r["pairs"]
        if b in BINS:                                   # the talk test covers ages 4 to 10
            r["openings"] = len(S[b]); r["peer"] = sum(x.get("prompt_role") == "peer" for x in S[b])
            tot["openings"] += r["openings"]; tot["peer"] += r["peer"]
        rows[b] = r
    J["table4"] = {"bins": rows, "totals": dict(tot)}
    L += ["## Table 4. Sizes by age", "",
          "| age | test utt. | children | corpora | training utt. | children | corpora | training pairs | openings |",
          "|---|---|---|---|---|---|---|---|---|"]
    for b, r in rows.items():
        op = f"{r['openings']} ({r['peer']})" if "openings" in r else "--"
        L.append(f"| {b} | {r['test']['utterances']:,} | {r['test']['children']} | {r['test']['corpora']} | {r['train']['utterances']:,} | "
                 f"{r['train']['children']} | {r['train']['corpora']} | {r['pairs']:,} | {op} |")
    L += [f"| all | {tot['test']:,} | | | {tot['train']:,} | | | {tot['pairs']:,} | {tot['openings']:,} ({tot['peer']}) |", ""]

    tf = man["task_filter"]
    J["table5"] = tf
    rem = tf["removed"]
    L += ["## Table 5. Turns removed as task or monologue", "", f"Child turns in the training corpora: {tf['before']:,}; "
          f"removed {sum(rem.values()):,} ({100 * sum(rem.values()) / tf['before']:.1f}%).", "", "| rule | removed |", "|---|---|"]
    L += [f"| {k.replace('_', ' ')} | {v:,} |" for k, v in rem.items()] + [""]


def rationale_filter(J, L):
    d = ROOT / "data/train_sft/rationale/gold_neutral/eng"
    tok = {True: [], False: []}
    for f in sorted(d.glob("shard*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            tok[bool(r.get("trace_rejected"))].append(r["gold_n_tokens"])
    n = len(tok[True]) + len(tok[False])
    J["table7"] = {k: {"pairs": len(v), "share": len(v) / n, "median_tokens": statistics.median(v),
                       "le2": sum(x <= 2 for x in v) / len(v), "one": sum(x == 1 for x in v) / len(v)}
                   for k, v in (("dropped", tok[True]), ("kept", tok[False]))}
    D, K = J["table7"]["dropped"], J["table7"]["kept"]
    L += ["## Table 7. Pairs dropped and kept by the rationale filter", "", f"All pairs: {n:,}.", "",
          "| | dropped | kept |", "|---|---|---|",
          f"| pairs | {D['pairs']:,} ({100 * D['share']:.1f}%) | {K['pairs']:,} |",
          f"| median turn length (tokens) | {D['median_tokens']:g} | {K['median_tokens']:g} |",
          f"| turns of two tokens or fewer | {100 * D['le2']:.1f}% | {100 * K['le2']:.1f}% |",
          f"| turns of one token | {100 * D['one']:.1f}% | {100 * K['one']:.1f}% |", ""]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    J, L = {}, ["# Data tables (Appendix A)", ""]
    corpora_tables(J, L); sizes(J, L); rationale_filter(J, L)
    (OUT / "data_tables.json").write_text(json.dumps(J, indent=1))
    (OUT / "data_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
