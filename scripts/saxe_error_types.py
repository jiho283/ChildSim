"""What KIND of wrong answer? Error-type composition of failed Saxe T0 explanations, children vs simulators.

The Saxe comparison so far scores pass/fail and one error-shape statistic (share of failed explanations with
mental-state words). Children who fail do not fail at random: a 4-year-old explains a false-belief search by where
the object REALLY is, or by what the character WANTS. This script labels every FAILED T0 explanation -- the 540
children's transcripts the coders scored 0, and each simulator's answers our judge scored 0 -- into one of eight
error types fixed in ERROR_TYPES below (written before any model answer was labelled), with the same judge prompt for
both, and compares the composition per age bin (total variation distance, bootstrap CI over answers).

Labels are cached per (qid, answer text, judge) in data/generated/eng/paper/error_type_cache_<judge>.jsonl.
`--judge gpt --children-only` gives the second rater for an agreement check on the children's answers.
`--cache-only` never calls the judge (uncached answers are left unlabelled); `--out-dir` redirects the outputs.

SIZE-MATCHED NULL (2026-10-29). TVD between two finite samples is biased upward, and the bias grows as n
shrinks: an arm that samples the children's OWN composition reads ~0.30 at n=10 and ~0.09 at n=200. Many arm
cells hold 1-20 failed answers (an arm that rarely fails has few to label), so the raw TVD made rarely-failing
arms look less child-like. Each arm cell now also carries the TVD expected by chance at its n -- draws of n
labels from the children's composition in that bin, Monte Carlo with a fixed seed (`tvd_null`) -- and reports
`tvd_excess` = observed - null mean and `tvd_above_null95` (observed > the null's 95th percentile); cells with
n < 10 are flagged `small_n`. The null holds the children's composition fixed (it does not add the children's
own sampling noise), so it is the floor an arm of that n cannot get under, not a two-sample test. The raw
`tvd_vs_children` / `tvd_ci` are unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from saxe_booklet_score import load_battery  # noqa: E402

SAXE = ROOT / "data" / "generated" / "eng" / "saxe"
EXPL = ROOT / "data" / "external" / "saxe_tom_booklet" / "child_explanations.jsonl"
OUT = ROOT / "data" / "generated" / "eng" / "paper"
BINS = ["4", "5-6", "7-8", "9-10"]

ERROR_TYPES = {
    "REALITY": "cites how things ACTUALLY are or what actually happened (where the object really is, the true state) "
               "where the question needs the character's belief, knowledge or perspective",
    "DESIRE": "explains by what someone wants, likes, needs or is hungry for, with no belief or knowledge",
    "WRONG_MIND": "names a mental state (thinks, knows, feels, believes, wants-to-trick) but the wrong content, the "
                  "wrong person, or the opposite of the intended state",
    "RULE_VALUE": "appeals to a rule, norm or valence (it's bad, mean, rude, not nice, you shouldn't, he's naughty) "
                  "instead of a mental state",
    "SELF": "answers from the child's own preference, experience or perspective rather than the character's",
    "STORY_FACT": "cites another on-topic story detail that does not explain the behaviour or feeling",
    "NO_ANSWER": "I don't know, no reason, a refusal, or only restates/echoes the question",
    "OFF_TOPIC": "unrelated to the story, a fragment, unintelligible, or talks about something else entirely",
}
SYSTEM = ("You classify a child's WRONG answer to a theory-of-mind story question. The answer has already been scored "
          "incorrect; your only job is to say what KIND of wrong answer it is. Reply with exactly one label.")


def prompt(context: str, question: str, rubric: str, answer: str) -> str:
    types = "\n".join(f"{k}: {v}" for k, v in ERROR_TYPES.items())
    return (f"STORY (last part):\n{context}\n\nQUESTION: {question}\n\nWHAT A CORRECT ANSWER NEEDS:\n{rubric}\n\n"
            f"CHILD'S ANSWER (scored wrong): {answer}\n\nERROR TYPES:\n{types}\n\n"
            "If two fit, choose the one that best describes the REASON the child gives. Reply with the label only.")


def parse(out: str) -> str | None:
    t = (out or "").upper()
    hits = [k for k in ERROR_TYPES if re.search(rf"\b{k}\b", t)]
    return hits[0] if len(hits) == 1 else (hits[0] if hits else None)


class Cache:
    def __init__(self, path: Path):
        self.path, self.d = path, {}
        if path.exists():
            for l in path.open(encoding="utf-8"):
                r = json.loads(l)
                self.d[r["key"]] = r["label"]
        self.f = None   # opened on first put: a --cache-only run never touches the cache file

    def put(self, k, v):
        if self.f is None:
            self.f = self.path.open("a", encoding="utf-8")
        self.d[k] = v
        self.f.write(json.dumps({"key": k, "label": v}) + "\n")
        self.f.flush()


def key(qid, text):
    return qid + "|" + hashlib.sha1(text.strip().lower().encode()).hexdigest()[:16]


def collect(steps, ex, arms):
    """-> list of {group, bin, qid, text}"""
    items = []
    for l in EXPL.open(encoding="utf-8"):
        r = json.loads(l)
        if r["qid"] in ex and r["code"] == 0 and r["bin"] in BINS:
            items.append({"group": "Children", "bin": r["bin"], "qid": r["qid"], "text": r["transcript"].strip('" ')})
    for label, dirs in arms:
        for d in dirs:
            for l in (SAXE / d / "scored_llm-gemini.jsonl").open(encoding="utf-8"):
                r = json.loads(l)
                if r.get("qid") in ex and r["target_bin"] in BINS and r.get("score") == 0:
                    items.append({"group": label, "bin": r["target_bin"], "qid": r["qid"],
                                  "text": (r.get("response") or "").strip() or "(empty)"})
    return items


ARMS = [
    ("Qwen 9B base", ["STEER_a0"]),
    ("base 9B + schedule", ["STEER_sched"]),
    ("SFT 9B", ["SFT_9b"]),
    ("AT4 (no schedule)", ["KL_AT4"]),
    ("AT4 + schedule", ["TR6R_AT4", "TR6R_AT4s1", "TR6R_AT4s2"]),
    ("AT4 + random dir.", ["RAND0_AT4", "RAND1_AT4"]),
    ("AT4g (diverse error reasons)", ["KL_AT4g"]),
    ("AT4gR (reality reasons only)", ["KL_AT4gR"]),
    # 2026-10-22: Qwen3.5-27B, training seed 0
    ("27B base", ["base_27b"]),
    ("27B base + schedule", ["STEER27_base"]),
    ("27B SFT", ["27B_SFT_S0"]),
    ("27B GOLD", ["27B_GOLD_S0"]),
    ("27B AT4 (no schedule)", ["27B_AT4NOKL"]),
    ("27B AT4 + base-dir. schedule", ["TR6R_27b_at4nokl"]),
    ("27B AT4 + own-dir. schedule", ["TR6R_27b_at4own"]),
    ("27B AT4 + own dir., reasoning only", ["TR6R_27b_at4ownT"]),
    ("27B AT4 + random dir.", ["TR6R_27b_at4ownR"]),
    ("27B AT4g", ["27B_AT4G"]),
    ("27B AT4gR", ["27B_AT4GR"]),
    # 2026-10-29: API prompt arms, the other bases, and the remaining 9B / gemma training arms
    ("Gemini baseline", ["gemini_baseline", "gemini_orig_s1"]),
    ("Gemini grounded_full", ["gemini_groundedfull"]),
    ("Gemini teacher", ["gemini_teacher"]),
    ("GPT baseline", ["gpt_baseline", "gpt_orig_s1"]),
    ("GPT grounded_full", ["gpt_groundedfull"]),
    ("GPT teacher", ["gpt_teacher"]),
    ("GPT lit", ["gpt_lit"]),
    ("gemma 12B base", ["base_gemma12b"]),
    ("gemma base + schedule", ["STEER_gemma12b"]),
    ("A2 (no schedule)", ["KL_A2", "KL_A2s1", "KL_A2s2"]),
    ("AT2s (no schedule)", ["KL_AT2s", "KL_AT2s1", "KL_AT2s2"]),
    ("AT2s + schedule", ["TR6_AT2s", "TR6_AT2s1", "TR6_AT2s2"]),
    ("27B AT4 + base-dir. schedule (3 seeds)", ["TR6R_27b_at4nokl", "TR6R_27b_at4nokl_s1", "TR6R_27b_at4nokl_s2"]),
]


def tvd(a: Counter, b: Counter) -> float:
    na, nb = sum(a.values()), sum(b.values())
    return .5 * sum(abs(a[k] / na - b[k] / nb) for k in ERROR_TYPES) if na and nb else None


SMALL_N = 10


def tvd_null(ref: Counter, n: int, sims: int = 2000, seed: int = 0) -> dict:
    """TVD between `ref`'s composition and a sample of n labels drawn FROM it, over `sims` draws.
    -> {mean, p95}. The chance floor for a cell of size n: a perfectly child-like arm still reads this."""
    labs = list(ref.elements())
    if not labs or n < 1:
        return {"mean": None, "p95": None}
    rng = random.Random(seed * 1_000_003 + n)    # fixed per (seed, n): same n -> same null, any run order
    xs = sorted(tvd(Counter(rng.choices(labs, k=n)), ref) for _ in range(sims))
    return {"mean": sum(xs) / sims, "p95": xs[min(sims - 1, int(.95 * sims))]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", default="gemini", choices=["gemini", "gpt", "gateway"])
    ap.add_argument("--children-only", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--null-sims", type=int, default=2000, help="Monte Carlo draws for the size-matched TVD null")
    ap.add_argument("--cache-only", action="store_true",
                    help="never call the judge: answers missing from the cache stay unlabelled (and are dropped)")
    ap.add_argument("--out-dir", default=str(OUT), help="where the json/md results go (the cache stays in OUT)")
    a = ap.parse_args()
    _, steps, context, _ = load_battery(ROOT / "data/probes/saxe_booklet.json")
    ex = {q for q, s in steps.items() if s.get("coded") and s["qtype"] == "Explanation" and s.get("visual_tier", "T0") == "T0"}
    items = collect(steps, ex, [] if a.children_only else ARMS)
    cache = Cache(OUT / f"error_type_cache_{a.judge}.jsonl")
    todo = {key(it["qid"], it["text"]): it for it in items if key(it["qid"], it["text"]) not in cache.d}
    print(f"{len(items)} failed answers, {len(todo)} to label with {a.judge}"
          + (" -- SKIPPED (--cache-only), left unlabelled" if a.cache_only and todo else ""))
    if todo and not a.cache_only:
        from generate import build_backend  # noqa: PLC0415  (only when something must be labelled)
        be, _ = build_backend(a.judge, None, temperature=0.0)

        def work(kv):
            k, it = kv
            st = steps[it["qid"]]
            for _ in range(3):
                try:
                    lab = parse(be.complete(SYSTEM, [{"role": "user", "content": prompt(
                        context[it["qid"]], st["text"], st.get("rubric", ""), it["text"])}], max_tokens=16))
                    if lab:
                        return k, lab
                except Exception as e:  # noqa: BLE001
                    print("  retry:", str(e)[:120], file=sys.stderr)
            return k, "UNPARSED"
        with ThreadPoolExecutor(a.workers) as pool:
            for i, (k, lab) in enumerate(pool.map(work, todo.items())):
                cache.put(k, lab)
                if i % 200 == 0:
                    print(f"  {i}/{len(todo)}", flush=True)
    for it in items:
        it["label"] = cache.d.get(key(it["qid"], it["text"]))
    comp = defaultdict(lambda: defaultdict(Counter))
    for it in items:
        if it["label"] in ERROR_TYPES:
            comp[it["group"]][it["bin"]][it["label"]] += 1
    rng = random.Random(0)
    res = {"judge": a.judge, "types": ERROR_TYPES, "groups": {},
           "null": {"sims": a.null_sims, "seed": 0, "small_n": SMALL_N,
                    "rule": "draws of n labels from the children's composition in the bin; excess = observed - null mean"}}
    nulls = {}
    for g in comp:
        res["groups"][g] = {}
        for b in BINS:
            c = comp[g][b]
            n = sum(c.values())
            if not n:
                continue
            row = {"n": n, "share": {k: c[k] / n for k in ERROR_TYPES}}
            ch = comp["Children"][b]
            if g != "Children" and sum(ch.values()):
                row["tvd_vs_children"] = tvd(c, ch)
                la, lb = list(c.elements()), list(ch.elements())
                bs = sorted(tvd(Counter(rng.choices(la, k=len(la))), Counter(rng.choices(lb, k=len(lb))))
                            for _ in range(a.boot))
                row["tvd_ci"] = [bs[int(.025 * a.boot)], bs[int(.975 * a.boot) - 1]]
                if (b, n) not in nulls:
                    nulls[b, n] = tvd_null(ch, n, a.null_sims, seed=0)
                nu = nulls[b, n]
                row.update({"tvd_null_mean": nu["mean"], "tvd_null_p95": nu["p95"],
                            "tvd_excess": row["tvd_vs_children"] - nu["mean"],
                            "tvd_above_null95": row["tvd_vs_children"] > nu["p95"],
                            "small_n": n < SMALL_N})
            res["groups"][g][b] = row
    if a.children_only:
        other = "gpt" if a.judge == "gemini" else "gemini"
        oc = OUT / f"error_type_cache_{other}.jsonl"
        if oc.exists():
            od = Cache(oc).d
            pairs = [(cache.d.get(key(i["qid"], i["text"])), od.get(key(i["qid"], i["text"]))) for i in items]
            pairs = [(x, y) for x, y in pairs if x in ERROR_TYPES and y in ERROR_TYPES]
            po = sum(x == y for x, y in pairs) / len(pairs)
            cx, cy = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
            pe = sum(cx[k] * cy[k] for k in ERROR_TYPES) / len(pairs) ** 2
            res["agreement"] = {"n": len(pairs), "raw": po, "kappa": (po - pe) / (1 - pe)}
            print("agreement", res["agreement"])
    tag = "_children" if a.children_only else ""
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"saxe_error_types_{a.judge}{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    abbrev = {"REALITY": "real", "DESIRE": "des", "WRONG_MIND": "wmind", "RULE_VALUE": "rule", "SELF": "self",
              "STORY_FACT": "fact", "NO_ANSWER": "none", "OFF_TOPIC": "off"}
    md = [f"# Error types of failed Saxe T0 explanations (judge: {a.judge})", "",
          "| group | bin | n | " + " | ".join(abbrev.values()) + " | TVD vs children [CI] | null at n [p95] | excess |",
          "|---|---|---|" + "---|" * len(abbrev) + "---|---|---|"]
    for g in ["Children"] + [l for l, _ in ARMS]:
        for b in BINS:
            r = res["groups"].get(g, {}).get(b)
            if not r:
                continue
            t = r.get("tvd_vs_children")
            nul = (f"{r['tvd_null_mean']:.2f} [{r['tvd_null_p95']:.2f}]" if r.get("tvd_null_mean") is not None else "--")
            exc = (f"{r['tvd_excess']:+.2f}" + ("" if r["tvd_above_null95"] else " (ns)") if r.get("tvd_excess") is not None else "--")
            md.append(f"| {g} | {b} | {r['n']}{'*' if r.get('small_n') else ''} | "
                      + " | ".join(f"{r['share'][k]:.2f}" for k in ERROR_TYPES) + " | "
                      + (f"{t:.2f} [{r['tvd_ci'][0]:.2f}, {r['tvd_ci'][1]:.2f}]" if t is not None else "--")
                      + f" | {nul} | {exc} |")
    md += ["", f"null at n = mean TVD between the children's composition and n labels drawn from it ({a.null_sims} draws, "
               f"seed 0), 95th percentile in brackets; excess = TVD - null mean; (ns) = TVD not above the null's 95th "
               f"percentile; * = n < {SMALL_N}."]
    if "agreement" in res:
        md += ["", f"Second-rater agreement on the children's answers: n={res['agreement']['n']}, raw "
                   f"{res['agreement']['raw']:.3f}, kappa {res['agreement']['kappa']:.3f}"]
    (out_dir / f"saxe_error_types_{a.judge}{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
