#!/usr/bin/env python3
"""Human evaluation, step 4: score the rating page's answers against the private key.

Input: a JSON export of the page's database, {"profiles": {rater: {...}}, "answers": [{"rater", "item", "choice"}, ...]}
(written from the artifact's `responses/<rater>` and `responses/<rater>/answers/*` documents).
  task 1  per (simulator, age): share of pairs in which raters picked the REAL child (95% Wilson CI). .50 = the simulator is
          indistinguishable from a real child of that age; the prompted-LLM positive control should sit well above .50.
  task 2  per (source, age): share of excerpts rated 7-10. A simulator is age-plausible when it matches the real children's
          share at the same age (difference with a two-proportion CI); real 4 vs real 9-10 is the rater ceiling.
  tasks 4-5  per (simulator, bin pair): share of pairs where raters picked the requested-older child, next to the LLM judge's
          share on the SAME items; plus item-level agreement (rater majority vs the LLM's answer) and the correlation of the
          cell accuracies (human vs LLM). Task 5 (Saxe stories) is also split by whether the requested-younger child's answers
          scored lower than, the same as, or higher than the older one's: the ToM answer as the cue vs the way the child talks.
  Printed labels are the PART numbers of the paper and the page (user 2026-11-23): key.json task 1, 2, 4, 5 = T1, T2, T3, T4.
  key.json keeps its task numbers (the deployed study's data); task 3 was dropped before any human answer (build_items.py).
Raters who fail the attention checks (fewer than 75% correct) are reported and dropped.
Rater groups for the secondary analysis (set 2026-11-23, after the first 9 raters' parent / non-parent split had been seen):
  expert = a Master's or doctorate in developmental, educational or cognitive psychology or in linguistics / speech-language
           science (page questions `degree` + `field`, from 2026-11-23), or `role` includes speech-language therapist. Raters of
           the 2026-11-21 batch who did not tick "Parent" are experts too: Prolific recruited them through the Degree
           Specialization (Masters/PhD) screener (Educational / Developmental / Cognitive Psychology); that batch had no degree question.
  parent = `role` includes "Parent of a child aged 3-10" and not expert. Everyone else is reported as other.
  The main analysis pools all raters; this split is secondary and disclosed as set after 9 raters.

  python scripts/human_eval/score.py data/human_eval/export.json [--keep-all]          claude.ai build (database export)
  python scripts/human_eval/score.py --sheets answers.csv profiles.csv               web build (the two Google Sheet tabs as CSV)
  python scripts/human_eval/score.py export.json --sheets answers.csv profiles.csv   both pooled (rater ids never collide:
                                                                                       web ids are "w-..." or Prolific ids)
  python scripts/human_eval/score.py --sheets answers.csv profiles.csv --completion   who finished? (for approving Prolific
          submissions: answers vs the number the page planned for that rater, attention checks, minutes spent)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BINS = ["4", "5-6", "7-8", "9-10"]


def wilson(k, n, z=1.96):
    if not n:
        return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** .5
    return p, (c - h) / d, (c + h) / d


def planned() -> int:
    """How many items the page plans per rater: every attention check + min(PER[task], cell size) per cell (page_template.html)."""
    import re
    per = {int(k): int(v) for k, v in re.findall(r"(\d): (\d+)", re.search(r"const PER = \{([^}]*)\}", (ROOT / "scripts/human_eval/page_template.html").read_text()).group(1))}
    items = json.loads((ROOT / "data/human_eval/items.json").read_text())
    n = 0
    for t, p in per.items():
        cells = defaultdict(int)
        for it in items.get(f"task{t}", []):
            cells[it["cell"]] += 1
        per_item = {it["cell"]: it.get("per", p) for it in items.get(f"task{t}", [])}
        n += sum(c if k == "check" else min(c, per_item[k]) for k, c in cells.items())
    return n


def completion(ans, ex, key, min_minutes, fin, dbl=None):
    """One row per rater: APPROVE (reached the end screen with every planned item answered, attention >= 75%, not implausibly
    fast) / CHECK / INCOMPLETE. The plan size differs slightly between raters (content is never repeated to one rater, and
    scarce windows are shared out), so it comes from the marker the page writes on the end screen.
    Page bug (deployed build up to 2026-11-21): a second click while an answer was still saving recorded the same answer twice
    and skipped the next item (a different button pressed during the save did the same). A rater who reached the end screen and is short only by as many items as they have such double
    sends is not at fault, so they count as complete (status gets "+dbl N"); any other shortfall stays INCOMPLETE."""
    cap = planned()
    by = defaultdict(list)
    for r in ans:
        by[r["rater"]].append(r)
    print(f"planned items per rater: at most {cap} (exact count from each rater's end-screen marker)\n{'rater':26s} {'source':9s} answers  attention  minutes  status")
    for x, rs in sorted(by.items()):
        att = [r["choice"] == {1: key[r["item"]].get("real"), 2: key[r["item"]].get("block")}.get(key[r["item"]]["task"], key[r["item"]].get("older"))
               for r in rs if key[r["item"]]["source"] == "attention"]
        ts = sorted(float(r["at"]) for r in rs if r.get("at"))
        mins = (ts[-1] - ts[0]) / 60000 if len(ts) > 1 else 0
        ok_att = bool(att) and sum(att) / len(att) >= .75
        need = fin.get(x)
        short = (need - len(rs)) if need is not None else None
        nd = (dbl or {}).get(x, 0)
        bug = short is not None and 0 < short <= nd                 # skipped only by the double-click bug
        st = "INCOMPLETE" if need is None or (short > 0 and not bug) else ("APPROVE" if ok_att and mins >= min_minutes else "CHECK")
        if bug:
            st += f" (+dbl {short})"
        src = ex.get("profiles", {}).get(x, {}).get("source", "")
        print(f"{x[:26]:26s} {src:9s} {len(rs):4d}/{need if need else '?':<3}  {sum(att)}/{len(att)}      {mins:5.1f}   {st}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", nargs="?", default=None)
    ap.add_argument("--completion", action="store_true", help="per-rater completion report only (approve / check / incomplete)")
    ap.add_argument("--min-minutes", type=float, default=12, help="--completion: flag raters faster than this")
    ap.add_argument("--sheets", nargs=2, metavar=("ANSWERS_CSV", "PROFILES_CSV"), default=None)
    ap.add_argument("--keep-all", action="store_true", help="do not drop raters who fail the attention checks")
    a = ap.parse_args()
    key = json.loads((ROOT / "data/human_eval/key.json").read_text())
    ex = json.loads(Path(a.export).read_text()) if a.export else {"profiles": {}, "answers": []}
    dbl = defaultdict(int)                               # (rater) -> items sent twice within 5 s, same or other button (page bug)
    if a.sheets:                                         # web build: a revised answer is a new row -> keep the latest per (rater, item)
        latest, rows_by = {}, defaultdict(list)
        for r in csv.DictReader(open(a.sheets[0], newline="")):
            rows_by[(r["rater"], r["item"])].append(r)
            k = (r["rater"], r["item"])
            if k not in latest or float(r.get("at") or 0) >= float(latest[k].get("at") or 0):
                latest[k] = r
        ex["answers"] += [{"rater": r["rater"], "item": r["item"], "choice": r["choice"], "ui": r.get("ui"), "at": r.get("at")} for r in latest.values()]
        for (x, it), rs in rows_by.items():
            rs = sorted(rs, key=lambda r: float(r.get("at") or 0))
            if it != "__finish__" and any(0 <= float(c.get("at") or 0) - float(b.get("at") or 0) < 5000      # same or other button
                                          for b, c in zip(rs, rs[1:])):
                dbl[x] += 1
        for r in csv.DictReader(open(a.sheets[1], newline="")):
            ex["profiles"][r["rater"]] = r
    fin = {r["rater"]: int(r["choice"]) for r in ex["answers"] if r["item"] == "__finish__"}   # the page's own plan size, sent at the end
    ans = [r for r in ex["answers"] if r["item"] in key]
    if a.completion:
        return completion(ans, ex, key, a.min_minutes, fin, dbl)
    att = defaultdict(list)
    for r in ans:
        k = key[r["item"]]
        if k["source"] == "attention":
            att[r["rater"]].append(r["choice"] == {1: k.get("real"), 2: k.get("block")}.get(k["task"], k.get("older")))
    raters = sorted({r["rater"] for r in ans})
    bad = {x for x in raters if att[x] and sum(att[x]) / len(att[x]) < .75}
    print(f"raters {len(raters)} | failed attention checks: {len(bad)}" + ("" if a.keep_all else " (dropped)"))
    for x in raters:
        print(f"  {x[:10]}  role: {ex.get('profiles', {}).get(x, {}).get('role', '?'):45s} answers {sum(r['rater'] == x for r in ans):4d} "
              f"attention {sum(att[x])}/{len(att[x])}")
    keep = [r for r in ans if a.keep_all or r["rater"] not in bad]
    t1, t2, t34 = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in keep:
        k = key[r["item"]]
        if k["source"] == "attention":
            continue
        if k["task"] == 1:
            t1[(k["source"], k["bin"])].append(r["choice"] == k["real"])
        elif k["task"] in (3, 4, 5):
            t34[r["item"]].append(r["choice"])
        else:
            t2[(k["source"], k["bin"])].append(r["choice"] == "7-10")
    print("\nT1  share of pairs where raters picked the real child (.50 = indistinguishable)")
    for s in sorted({s for s, _ in t1}):
        print(f"  {s:16s}", "  ".join(f"{b}: {wilson(sum(v), len(v))[0]:.2f} [{wilson(sum(v), len(v))[1]:.2f}, {wilson(sum(v), len(v))[2]:.2f}] n={len(v)}"
                                       for b in BINS for v in [t1.get((s, b), [])] if v))
    print("\nT2  share of excerpts rated 7-10 (compare each simulator with real children of the same age)")
    for s in ["real"] + sorted({s for s, _ in t2} - {"real"}):
        row = []
        for b in BINS:
            v = t2.get((s, b), [])
            if not v:
                continue
            p, lo, hi = wilson(sum(v), len(v))
            cell = f"{b}: {p:.2f} [{lo:.2f}, {hi:.2f}] n={len(v)}"
            rv = t2.get(("real", b), [])
            if s != "real" and rv:
                pr = sum(rv) / len(rv); se = (p * (1 - p) / len(v) + pr * (1 - pr) / len(rv)) ** .5
                cell += f" (vs real {p - pr:+.2f} +- {1.96 * se:.2f})"
            row.append(cell)
        print(f"  {s:16s}", "  ".join(row))

    PART = {4: "T3", 5: "T4"}                           # paper/page part numbers; key.json task 3 is not in the study
    for task, name in ((3, "questions (LLM test 1)"), (4, "free conversations (LLM test 2)"), (5, "ToM stories (Saxe booklet)")):
        cells, agree, hs, ls = defaultdict(lambda: [[], []]), [], [], []
        for it, ch in t34.items():
            k = key[it]
            if k["task"] != task:
                continue
            c = cells[(k["source"], k["pair"])]
            c[0] += [x == k["older"] for x in ch]; c[1].append(k["llm"] == k["older"])
            maj = max(set(ch), key=ch.count) if ch.count("A") != ch.count("B") else None
            if maj and k["llm"]:
                agree.append(maj == k["llm"])
        if not cells:
            continue
        print(f"\n{PART.get(task, f'task {task}')}  {name}: share picking the requested-older child  (human, with the LLM on the same items)")
        for (src, pair), (h, l) in sorted(cells.items()):
            p, lo, hi = wilson(sum(h), len(h))
            print(f"  {src:10s} {pair:9s} human {p:.2f} [{lo:.2f}, {hi:.2f}] n={len(h):3d}   LLM {sum(l) / len(l):.2f} (items {len(l)})")
            hs.append(p); ls.append(sum(l) / len(l))
        if len(hs) > 2:
            mh, ml = sum(hs) / len(hs), sum(ls) / len(ls)
            cov = sum((a - mh) * (b - ml) for a, b in zip(hs, ls)); sd = (sum((a - mh) ** 2 for a in hs) * sum((b - ml) ** 2 for b in ls)) ** .5
            print(f"  cell accuracies human vs LLM: r = {cov / sd if sd else float('nan'):+.2f} over {len(hs)} cells")
        if agree:
            print(f"  item level: rater majority agrees with the LLM on {sum(agree) / len(agree):.2f} of {len(agree)} items (ties dropped)")
        if task == 5:                                    # is the cue the ToM answer itself, or how the child talks?
            split = defaultdict(lambda: [[], []])
            for it, ch in t34.items():
                k = key[it]
                if k["task"] != 5:
                    continue
                sy = sum(k["tom"]["A" if k["older"] == "B" else "B"]); so = sum(k["tom"][k["older"]])
                kind = "younger scored lower" if sy < so else "younger scored higher" if sy > so else "same Saxe score"
                c = split[(k["pair"], kind)]; c[0] += [x == k["older"] for x in ch]; c[1].append(k["llm"] == k["older"])
            print("  by the two answers' Saxe scores (younger child vs older child, both questions):")
            for (pair, kind), (h, l) in sorted(split.items()):
                print(f"    {pair:9s} {kind:22s} human {sum(h) / len(h):.2f} n={len(h):3d}   LLM {sum(l) / len(l):.2f} (items {len(l)})")


if __name__ == "__main__":
    main()
