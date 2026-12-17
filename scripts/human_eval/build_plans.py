#!/usr/bin/env python3
"""Human evaluation, step 2b: fixed per-rater item lists ("slots") so N raters cover the items evenly.

The page used to draw each rater's sample at random (seeded by the rater id); with a few dozen raters that leaves some
items rated 0 times and others 4+. Here slot s = 0..N-1 is built greedily in order: the same rules as the page's own
draw (every attention check; PER items per cell; each content tag g at most once per rater across all parts; cells filled
one item at a time in turn, scarcest cell first), but within a cell the least-covered item so far is taken. Built in order, any prefix of the
slots (the first 30 of 40) is balanced too, so the rater count can be cut or extended later (slots wrap around).
The server (apps_script.gs, kind "slot") hands each new rater the slot with the fewest finished raters, then the fewest
claims, so abandoned sessions get their slot re-issued. Item order inside a part is still shuffled per rater on the page.

  python scripts/human_eval/build_plans.py [--raters 40] [--seed 0]   -> data/human_eval/plans.json (inlined by build_page.py)
"""
import argparse
import collections
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PER = {1: 3, 2: 2, 3: 2, 4: 1, 5: 4}          # must match PER in page_template.html
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--raters", type=int, default=40)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=str(ROOT / "data/human_eval/plans.json"))
a = ap.parse_args()

items = json.loads((ROOT / "data/human_eval/items.json").read_text())
pools = collections.defaultdict(list)          # "task|cell" -> items
for n in PER:
    for it in items.get(f"task{n}", []):
        pools[f"{n}|{it['cell']}"].append(it)
checks = [it for k in sorted(pools) if k.endswith("|check") for it in pools[k]]
cells = sorted(k for k in pools if not k.endswith("|check"))
want = lambda k: pools[k][0].get("per") or PER[int(k.split("|")[0])]
cov = collections.Counter()
rng = random.Random(a.seed)
plans = []
for s in range(a.raters):
    used, take = {it["g"] for it in checks}, [it["id"] for it in checks]
    got = collections.Counter()
    # scarcest cells first (ties at random): 9-10 has 5-6 windows shared by parts 1 and 2, and a random order can let
    # part 2 use up the windows part 1 still needs
    order = sorted(cells, key=lambda k: (len(pools[k]), rng.random()))
    tie = {it["id"]: rng.random() for k in cells for it in pools[k]}
    more = True
    while more:
        more = False
        for k in order:
            if got[k] >= want(k):
                continue
            free = [it for it in pools[k] if it["g"] not in used and not used & set(it.get("u", ()))]   # u: one generated answer at most once per rater (task 5, 4 vs 5-6)
            if not free:
                continue
            it = min(free, key=lambda x: (cov[x["id"]], tie[x["id"]]))
            used.add(it["g"]); used.update(it.get("u", ())); take.append(it["id"]); got[k] += 1; cov[it["id"]] += 1; more = True
    plans.append(take)

Path(a.out).write_text(json.dumps({"raters": a.raters, "seed": a.seed, "per": PER, "plans": plans}))
print(f"{a.out}: {a.raters} slots, {min(map(len, plans))}-{max(map(len, plans))} items each (incl. {len(checks)} checks)")
task_of = {it["id"]: n for n in PER for it in items.get(f"task{n}", [])}
for cut in sorted({a.raters, round(a.raters * 3 / 4)}):
    c = collections.Counter(i for p in plans[:cut] for i in p)
    print(f"first {cut} raters -- ratings per item (min / median / max) by cell:")
    for k in cells:
        v = [c[it["id"]] for it in pools[k]]
        print(f"  task {k.split('|')[0]} cell {k.split('|')[1]}  n={len(v):3d}  {min(v)} / {statistics.median(v):g} / {max(v)}")
