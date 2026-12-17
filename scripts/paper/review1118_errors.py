#!/usr/bin/env python3
"""Error types of failed explanations (Table 20). Same labels, judge cache and snapshot arms as
review_error_types_1115.py, which must run first (it fills the cache; this script makes no judge calls).
  1. label composition of the failed explanations per arm and age, next to the children's;
  2. item-matched comparison: each model failure on item q is compared with the children's failed explanations on q
     (items without child failures are dropped): the reality share expected if the model failed those items the way
     children do, and the TVD to the item-weighted children's composition with its null (TVD of an item-matched sample
     of the children's own labels of the same size, 2,000 draws, 95th percentile);
  3. trace-only minus random (three runs + four further draws pooled) in reality share, item-clustered bootstrap (5,000).
Each null and bootstrap has its own random stream.
  python scripts/paper/review1118_errors.py      -> data/train_runs/review_cpu/review1118_errors.{md,json}"""
import json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import saxe_error_types as E  # noqa: E402

F = "_frozen_1113/"
ARMS = [
    ("unsteered", [F + "pre1110/HF0_s0", F + "HF_27b_at4nokl_s2", F + "HF_27b_at4nokl_s3"]),
    ("trace only", [F + "pre1110/BALT_s0", F + "pre1110/BALT_s2", F + "BALT_27b_at4nokl_s3own"]),
    ("both phases", [F + "BALR_27b_at4own", F + "BALR_27b_at4nokl_s2own", F + "BALR_27b_at4nokl_s3own"]),
    ("answer only", [F + "BALA_27b_at4own"]),
    ("random (all seven)", [F + "BALT_27b_at4ownR", F + "BALT_27b_at4nokl_s2ownR", F + "BALT_27b_at4nokl_s3ownR"]
     + [F + f"BALT_27b_at4ownR{d}" for d in (3010, 3011, 3012, 3013)]),
]
E.BINS = ["4", "5-6"]
B = 5000
NULL = 2000
LAB = ["REALITY", "DESIRE", "WRONG_MIND", "RULE_VALUE", "SELF", "STORY_FACT", "NO_ANSWER", "OFF_TOPIC"]


def tvd(a, b):
    na, nb = sum(a.values()), sum(b.values())
    return .5 * sum(abs(a[k] / na - b[k] / nb) for k in set(a) | set(b))


def main():
    _, steps, _, _ = E.load_battery(ROOT / "data/probes/saxe_booklet.json")
    ex = {q for q, s in steps.items() if s.get("coded") and s["qtype"] == "Explanation" and s.get("visual_tier", "T0") == "T0"}
    items = E.collect(steps, ex, ARMS)
    cache = E.Cache(E.OUT / "error_type_cache_gemini.jsonl")
    for it in items:
        it["label"] = cache.d.get(E.key(it["qid"], it["text"]))
    items = [it for it in items if it["label"] in E.ERROR_TYPES]
    C = ["## Label composition (Table 20)", "", "| arm | age | n | " + " | ".join(LAB) + " | expected reality | TVD [null p95] |",
         "|---|---|---|" + "---|" * (len(LAB) + 2)]
    J, L = {}, ["# Error types of failed explanations: statistics", "",
                "| arm | age | n | reality share | children | expected if failing those items like children | TVD to item-matched null [null p95] |",
                "|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for it in items:
        by[(it["group"], it["bin"])].append(it)
    for b in E.BINS:
        kids = by[("Children", b)]
        kq = defaultdict(list)
        for it in kids:
            kq[it["qid"]].append(it["label"])
        kr = sum(it["label"] == "REALITY" for it in kids) / len(kids)
        kc = Counter(it["label"] for it in kids)
        J[f"Children|{b}"] = {"n": len(kids), "comp": {l: kc[l] / len(kids) for l in LAB}}
        C.append(f"| Children | {b} | {len(kids)} | " + " | ".join(f"{kc[l] / len(kids):.2f}" for l in LAB) + " | | |")
        for arm, _ in ARMS:
            xs = [it for it in by[(arm, b)] if it["qid"] in kq]
            if not xs:
                continue
            rng = random.Random(f"null|{arm}|{b}")
            obs = Counter(it["label"] for it in xs)
            share = obs["REALITY"] / len(xs)
            exp = sum(sum(l == "REALITY" for l in kq[it["qid"]]) / len(kq[it["qid"]]) for it in xs) / len(xs)
            ref = Counter()                      # item-weighted children's composition
            for it in xs:
                for l in kq[it["qid"]]:
                    ref[l] += 1 / len(kq[it["qid"]])
            t = tvd(obs, ref)
            nn = sorted(tvd(Counter(rng.choice(kq[it["qid"]]) for it in xs), ref) for _ in range(NULL))
            p95 = nn[int(.95 * len(nn))]
            J[f"{arm}|{b}"] = {"n": len(xs), "reality": share, "children": kr, "expected_item_matched": exp,
                               "tvd_item_matched": t, "null_p95": p95, "comp": dict(obs), "shares": {l: obs[l] / len(xs) for l in LAB}}
            L.append(f"| {arm} | {b} | {len(xs)} | {share:.2f} | {kr:.2f} | {exp:.2f} | {t:.2f} [{p95:.2f}]{' ns' if t <= p95 else ''} |")
            C.append(f"| {arm} | {b} | {len(xs)} | " + " | ".join(f"{obs[l] / len(xs):.2f}" for l in LAB) + f" | {exp:.2f} | {t:.2f} [{p95:.2f}] |")
        # trace-only minus random, reality share, item-clustered bootstrap over the union of items
        rng = random.Random(f"trace-random|{b}")
        A = [it for it in by[("trace only", b)] if it["qid"] in kq]
        R = [it for it in by[("random (all seven)", b)] if it["qid"] in kq]
        qa, qr = defaultdict(list), defaultdict(list)
        for it in A:
            qa[it["qid"]].append(it)
        for it in R:
            qr[it["qid"]].append(it)
        U = sorted(set(qa) | set(qr))
        pt = sum(i["label"] == "REALITY" for i in A) / len(A) - sum(i["label"] == "REALITY" for i in R) / len(R)
        ds = []
        for _ in range(B):
            pick = [rng.choice(U) for _ in U]
            a = [i for p in pick for i in qa.get(p, [])]; r = [i for p in pick for i in qr.get(p, [])]
            if a and r:
                ds.append(sum(i["label"] == "REALITY" for i in a) / len(a) - sum(i["label"] == "REALITY" for i in r) / len(r))
        ds.sort()
        J[f"trace-random|{b}"] = {"diff": pt, "ci": [ds[int(.025 * len(ds))], ds[int(.975 * len(ds))]]}
        L.append(f"| trace only − random | {b} | | {pt:+.2f} [{ds[int(.025*len(ds))]:+.2f}, {ds[int(.975*len(ds))]:+.2f}] | | | |")
    L += ["", f"Item-matched null: each failed model explanation on item q is relabelled by a draw from the children's failed "
          f"explanations on q ({NULL} draws); the TVD is to the item-weighted children's composition; ns = not above the null's 95th "
          "percentile. trace only − random: reality share difference [95% CI], item-clustered bootstrap.", ""] + C
    out = ROOT / "data/train_runs/review_cpu"
    out.mkdir(parents=True, exist_ok=True)
    (out / "review1118_errors.md").write_text("\n".join(L) + "\n")
    (out / "review1118_errors.json").write_text(json.dumps(J, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
