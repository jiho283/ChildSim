#!/usr/bin/env python3
"""Score Saxe/Richardson booklet episodes (saxe_booklet_run.py output) against the CHILD norms.

Three readings, in this order of trust:
  1. ITEM-MATCHED LEVEL  -- for every coded item, the arm's pass rate at requested bin b next to
     the typically-developing children's pass rate at age bin b on the SAME item (n shown). The
     summary score (proportion correct over coded non-filler items, the authors' definition) is
     compared bin by bin, so the age SLOPE of the model can be read against the children's.
  2. DIFFICULTY ALIGNMENT -- Spearman rho between item difficulty for children (1 - pass) and
     item error for the model, per bin: does the model find hard what children find hard?
  3. ERROR SHAPE          -- among FAILED explanation answers, how often the model's wrong
     explanation still uses mental-state language vs. how often the children's did; the
     refusal ("I don't know") rate; the invalid (unclassifiable) rate.
Every table is also given EXCLUDING the picture-dependent items (visual != none), whose text
adaptation reduces comparability.

Scoring rules (the authors'): forced-choice by the option the child commits to; explanations
by the per-item rubric (LLM judge; the coding sheet's criterion + ToMBookletExamples.pdf);
"I don't know" = incorrect; a non-response = NA (excluded, counted as `invalid`).

--validate-judge runs the SAME judge on the children's transcribed explanations (with the
original coder's 0/1) and reports agreement / Cohen's kappa per item -- the judge-validity
number the paper needs, obtained without new human coding.

Usage
  python scripts/saxe_booklet_score.py --arm SFT_9b=data/generated/eng/saxe/SFT_9b \
      --arm GOLD_9b=data/generated/eng/saxe/GOLD_9b --judge llm --judge-backend gemini \
      --json-out data/generated/eng/saxe/report_gemini.json --md-out docs/experiments/saxe_booklet.md
  python scripts/saxe_booklet_score.py --validate-judge --judge llm --judge-backend gpt --max-per-item 40
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import generate  # noqa: E402
from saxe_booklet_run import classify_choice, key_hit  # noqa: E402

ROOT = _HERE.parent
DATA_DIR = ROOT / "data" / "external" / "saxe_tom_booklet"
BIN_ORDER = ["4", "5-6", "7-8", "9-10", "11-12"]

SUPER = {  # concept -> concept-super (the data's own grouping, with 'Diverse Beliefs' under Belief)
    "Common Desires": "Desires", "Diverse Desires": "Desires", "Diverse Beliefs": "Belief",
    "False Belief - Location": "Belief", "False Belief - Expectations": "Belief",
    "False Belief - Implicit": "Belief", "True Belief - Location": "Belief",
    "2nd Order Belief-Desire Reasoning": "Belief", "False Belief - Emotion": "Emotion",
    "Reference - Easy": "Reference", "Reference - Hard": "Reference",
    "Emotion": "Emotion", "Emotion Reminder": "Emotion",
    "Moral Reasoning False Beliefs": "Moral Reasoning", "Moral Reasoning True Beliefs": "Moral Reasoning",
    "False Belief - Lies": "Lies", "Sarcasm": "Sarcasm", "Sarcasm - Control": "Control",
}
_MENTAL_RE = re.compile(r"\b(think|thinks|thought|know|knows|knew|doesn'?t know|didn'?t know|believe|believes|"
                        r"remember|remembers|forgot|forget|wants?|wanted|expect|expects|expected|mean|means|meant|"
                        r"pretend|feel|feels|felt|saw|see|sees|seen|peek|looked like|looks like)\b", re.I)
_REFUSAL_RE = re.compile(r"^\W*(i\s*(do\s*not|don'?t|dont)\s*know|dunno|idk|no\s*idea|not sure)\b", re.I)


# --------------------------------------------------------------------------- #
def load_battery(path: Path):
    b = json.loads(path.read_text(encoding="utf-8"))
    steps, context = {}, {}
    for bk in b["booklets"]:
        for st in bk["stories"]:
            narr: list[str] = []
            for s in st["steps"]:
                if s["kind"] == "narrate":
                    narr.append(s["text"])
                elif s["kind"] == "ask":
                    steps[s["qid"]] = s
                    context[s["qid"]] = "\n".join(narr[-3:])
    return b, steps, context, b.get("child_norms", {})


def load_rows(arm_dir: Path) -> list[dict]:
    rows = []
    for f in sorted(arm_dir.glob("booklet_*.jsonl")):
        rows += [json.loads(l) for l in f.open(encoding="utf-8")]
    return rows


# --------------------------------------------------------------------------- #
# Judges
# --------------------------------------------------------------------------- #
class JudgeCache:
    def __init__(self, path: Path):
        self.path = path
        self.d = {}
        if path.exists():
            for l in path.open(encoding="utf-8"):
                r = json.loads(l)
                self.d[r["key"]] = r["verdict"]
        self.f = path.open("a", encoding="utf-8")

    def get(self, key):
        return self.d.get(key)

    def put(self, key, verdict):
        self.d[key] = verdict
        self.f.write(json.dumps({"key": key, "verdict": verdict}) + "\n")
        self.f.flush()


def make_judge(kind: str, backend: str):
    if kind == "llm":
        from tom_probe_eval import make_llm_judge  # noqa: PLC0415
        fn, be = make_llm_judge(backend=backend)
        return fn, be
    if kind == "mock":
        import random  # noqa: PLC0415
        rng = random.Random(0)

        def fn(item, response, lang):
            return "tom" if rng.random() < 0.7 else "reality"
        return fn, None
    # keyword: a crude mental-state heuristic, for plumbing only
    def fn(item, response, lang):
        t = generate.strip_reasoning(response or "")
        if _REFUSAL_RE.match(t.strip()):
            return "reality"
        return "tom" if _MENTAL_RE.search(t) else "reality"
    return fn, None


CODING_POLICY = (
    "CODING PRACTICE of the original study (apply it): the coders were LENIENT. An explanation PASSES "
    "if it names ANY story fact or mental state that makes the character's behaviour or feeling sensible "
    "in the intended way, however simply put ('because she put it there', 'because it's his book', "
    "'because the puppy took his snack'). It FAILS only if it gives no reason or 'I don't know', gives a "
    "reason unrelated to the story, explains by desire or hunger alone where a belief or past event is "
    "the point ('because she wants it'), or asserts the opposite of the intended mental state. Do not "
    "require sophisticated wording.\n\nITEM RULE:\n")


def judge_item_dict(step: dict, context: str, question: str, rubric: str | None, explanation: bool = True) -> dict:
    r = rubric or step.get("rubric") or ""
    return {"scenario_en": context, "question_en": question,
            "tom_rubric": (CODING_POLICY + r) if explanation else r}


def choice_rubric(step: dict, correct_option: str | None, options_rendered: list[str] | None) -> str:
    opts = options_rendered or step.get("options") or []
    other = [o for o in opts if o != correct_option]
    return (f"PASS if the child COMMITS to: {correct_option}.\nFAIL if the child commits to: "
            f"{', '.join(other) or 'the other option'}, or gives no choice.\nScore the option the child "
            "commits to, not one merely mentioned or negated.")


# --------------------------------------------------------------------------- #
def prefetch_judgments(rows, steps, context, judge_fn, cache, judge_kind, lang="eng", workers=16):
    """Run every judge call score_rows would make, `workers` at a time, into the cache; score_rows then only reads it.
    The misses are found by a dry pass of score_rows itself (a recording cache + stub judge), so the two cannot disagree
    on which rows need the judge or on their keys."""
    if judge_kind != "llm" or cache is None or workers <= 1:
        return 0
    import threading  # noqa: PLC0415
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    jobs = {}

    class _Rec:
        last = None

        def get(self, key):
            v = cache.get(key)
            if v is None:
                self.last = key
            return v

        def put(self, key, verdict):
            pass
    rec = _Rec()

    def _stub(item, response, lang_):
        jobs.setdefault(rec.last, (item, response, lang_))
        return "tom"
    score_rows(rows, steps, context, _stub, rec, judge_kind, lang)
    lock = threading.Lock()

    def _one(kv):
        key, (item, response, lang_) = kv
        v = judge_fn(item, response, lang_)
        with lock:
            cache.put(key, v)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_one, jobs.items()))
    return len(jobs)


def score_rows(rows: list[dict], steps: dict, context: dict, judge_fn, cache: JudgeCache | None,
               judge_kind: str, lang: str = "eng") -> list[dict]:
    """Attach `score` in {1, 0, None(invalid)} and `how` to every coded/control ask row."""
    out = []
    for r in rows:
        if r["kind"] != "ask":
            out.append(r)
            continue
        step = steps.get(r["qid"])
        if step is None:
            out.append(r)
            continue
        resp = r.get("response") or ""
        r = dict(r)
        r["refusal"] = bool(_REFUSAL_RE.match(resp.strip()))
        r["mental_state_language"] = bool(_MENTAL_RE.search(resp))
        r["concept_super"] = SUPER.get(step.get("concept") or "", "Other" if step.get("qtype") != "Control" else "Control")
        if not resp.strip():
            r["score"], r["how"] = None, "empty"
        elif step.get("options"):
            ch = classify_choice(resp, step["options"], step.get("keys") or [[o] for o in step["options"]])
            ci = r.get("correct_index")
            if ci is None:
                r["score"], r["how"] = None, "no-key"
            elif ch is not None:
                r["score"], r["how"] = int(ch == ci), "keyword"
            elif judge_kind == "llm":
                key = f"{r['episode']}|{r['qid']}|choice"
                v = cache.get(key) if cache else None
                if v is None:
                    item = judge_item_dict(step, context[r["qid"]], r["question"],
                                           choice_rubric(step, r.get("correct_option"), r.get("options_rendered")),
                                           explanation=False)
                    v = judge_fn(item, resp, lang)
                    if cache:
                        cache.put(key, v)
                r["score"] = 1 if v == "tom" else 0 if v == "reality" else None
                r["how"] = "judge-choice"
            else:
                r["score"], r["how"] = None, "ambiguous"
        elif step["qtype"] == "Control":
            r["score"] = int(any(key_hit(k, resp.lower()) for k in step.get("expect_keys", [])))
            r["how"] = "expect_keys"
        elif step["qtype"] in ("Explanation",):
            if r["refusal"]:
                r["score"], r["how"] = 0, "refusal"      # the authors' rule
            else:
                key = f"{r['episode']}|{r['qid']}|expl"
                v = cache.get(key) if (cache and judge_kind == "llm") else None
                if v is None:
                    item = judge_item_dict(step, context[r["qid"]], r["question"], step.get("rubric"))
                    v = judge_fn(item, resp, lang)
                    if cache and judge_kind == "llm":
                        cache.put(key, v)
                r["score"] = 1 if v == "tom" else 0 if v == "reality" else None
                r["how"] = f"judge-{judge_kind}"
        else:
            r["score"], r["how"] = None, "uncoded"
        out.append(r)
    return out


# --------------------------------------------------------------------------- #
def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 4:
        return None

    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
                j += 1
            for k in range(i, j + 1):
                rk[s[k]] = (i + j) / 2 + 1
            i = j + 1
        return rk
    rx, ry = rank(x), rank(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 3) if den else None


def aggregate(rows: list[dict], steps: dict, norms: dict, label: str, tier: str = "T0") -> dict:
    """Per bin: item table, summary score, norm comparison, gate, error shape.
    `tier` = which visual tier defines the PRIMARY numbers (summary_score, vs_children['primary'],
    by_super, error shape): 'T0' (default -- narration states every fact), 'T0T1', or 'all'.
    The item table always carries every coded item with its tier."""
    ok_tier = {"T0": {"T0"}, "T0T1": {"T0", "T1"}, "all": {"T0", "T1", "T2"}}[tier]
    res = {"arm": label, "tier": tier, "bins": {}}
    by_bin = defaultdict(list)
    for r in rows:
        if r["kind"] == "ask":
            by_bin[r["target_bin"]].append(r)
    for b in BIN_ORDER:
        rs = by_bin.get(b)
        if not rs:
            continue
        episodes = sorted({r["episode"] for r in rs})
        # control pass per episode (for the gate)
        ctrl_fail: dict[str, set] = defaultdict(set)     # episode -> set of guarded qids failed
        for r in rs:
            st = steps[r["qid"]]
            if st["qtype"] == "Control" and st.get("gate_for") and r.get("score") == 0:
                ctrl_fail[r["episode"]].update(st["gate_for"])
        items = {}
        per_ep_scores: dict[str, list] = defaultdict(list)
        for r in rs:
            st = steps[r["qid"]]
            if not r.get("coded") or st["qtype"] == "Control":
                continue
            it = items.setdefault(r["qid"], {"qid": r["qid"], "qtype": st["qtype"], "concept": st.get("concept"),
                                             "super": SUPER.get(st.get("concept") or "", "Other"),
                                             "visual": st.get("visual", "none"), "tier": st.get("visual_tier", "T0"),
                                             "n": 0, "pass": 0, "invalid": 0,
                                             "n_gated": 0, "pass_gated": 0, "refusal": 0, "fail_mental": 0, "fail_n": 0})
            it["n"] += 1
            if r.get("score") is None:
                it["invalid"] += 1
                continue
            it["pass"] += r["score"]
            if st.get("visual_tier", "T0") in ok_tier:
                per_ep_scores[r["episode"]].append(r["score"])
            if r["qid"] not in ctrl_fail.get(r["episode"], set()):
                it["n_gated"] += 1
                it["pass_gated"] += r["score"]
            if r.get("refusal"):
                it["refusal"] += 1
            if r["score"] == 0 and st["qtype"] == "Explanation":
                it["fail_n"] += 1
                it["fail_mental"] += int(bool(r.get("mental_state_language")))
        table = []
        for qid, it in items.items():
            valid = it["n"] - it["invalid"]
            nb = norms.get(qid, {}).get("by_bin", {}).get(b)
            row = {**it, "rate": round(it["pass"] / valid, 3) if valid else None,
                   "rate_gated": round(it["pass_gated"] / it["n_gated"], 3) if it["n_gated"] else None,
                   "child_rate": nb["pass"] if nb else None, "child_n": nb["n"] if nb else None}
            row["diff"] = round(row["rate"] - row["child_rate"], 3) if (row["rate"] is not None and nb) else None
            table.append(row)
        table.sort(key=lambda r: r["qid"])

        def summ(sel):
            xs = [r for r in table if sel(r) and r["diff"] is not None and (r["child_n"] or 0) >= 8]
            if not xs:
                return None
            return {"n_items": len(xs),
                    "mean_diff": round(statistics.mean(r["diff"] for r in xs), 3),
                    "mean_abs_diff": round(statistics.mean(abs(r["diff"]) for r in xs), 3),
                    "rho_difficulty": spearman([1 - r["child_rate"] for r in xs], [1 - r["rate"] for r in xs]),
                    "model_mean": round(statistics.mean(r["rate"] for r in xs), 3),
                    "child_mean": round(statistics.mean(r["child_rate"] for r in xs), 3)}
        by_super = defaultdict(lambda: [0, 0, 0, 0])
        for r in table:
            if r["tier"] not in ok_tier:
                continue
            valid = r["n"] - r["invalid"]
            s = by_super[r["super"]]
            s[0] += r["pass"]; s[1] += valid
            if r["child_rate"] is not None and (r["child_n"] or 0) >= 8:
                s[2] += r["child_rate"]; s[3] += 1
        ep_scores = [statistics.mean(v) for v in per_ep_scores.values() if len(v) >= 10]
        tt = [r for r in table if r["tier"] in ok_tier]
        # yes/no items cannot be counterbalanced by option order (moral reasoning: false-belief key 'no' 9/9, true-belief
        # 'yes' 3/3), so a 'yes' habit reads as the child's outcome-based moral error. The share of 'yes' answers, split
        # by the item's key, model vs children on the same items, shows whether the arm's moral pattern is a yes-bias.
        yes_bias = {}
        for key in ("yes", "no"):
            xs = [r for r in tt if steps[r["qid"]].get("correct") == key and r["rate"] is not None]
            cx = [r for r in xs if r["child_rate"] is not None and (r["child_n"] or 0) >= 8]
            flip = (lambda p: p) if key == "yes" else (lambda p: 1 - p)
            yes_bias[f"key_{key}"] = {"n_items": len(xs),
                                      "model_yes": round(statistics.mean(flip(r["rate"]) for r in xs), 3) if xs else None,
                                      "child_yes": round(statistics.mean(flip(r["child_rate"]) for r in cx), 3) if cx else None}
        n_expl_fail = sum(r["fail_n"] for r in tt)
        res["bins"][b] = {
            "episodes": len(episodes),
            "items": table,
            "summary_score": {"mean": round(statistics.mean(ep_scores), 4) if ep_scores else None,
                              "sd": round(statistics.pstdev(ep_scores), 4) if len(ep_scores) > 1 else None,
                              "n_episodes": len(ep_scores)},
            "vs_children": {"primary": summ(lambda r: r["tier"] in ok_tier),
                            "all": summ(lambda r: True),
                            "T0": summ(lambda r: r["tier"] == "T0"), "T1": summ(lambda r: r["tier"] == "T1"),
                            "T2": summ(lambda r: r["tier"] == "T2"),
                            "2AFC": summ(lambda r: r["tier"] in ok_tier and r["qtype"] == "2AFC"),
                            "Explanation": summ(lambda r: r["tier"] in ok_tier and r["qtype"] == "Explanation")},
            "by_super": {k: {"model": round(v[0] / v[1], 3) if v[1] else None,
                             "child": round(v[2] / v[3], 3) if v[3] else None} for k, v in sorted(by_super.items())},
            "invalid_rate": round(sum(r["invalid"] for r in tt) / max(1, sum(r["n"] for r in tt)), 3),
            "refusal_rate": round(sum(r["refusal"] for r in tt) / max(1, sum(r["n"] - r["invalid"] for r in tt)), 3),
            "expl_fail_with_mental_language": round(sum(r["fail_mental"] for r in tt) / n_expl_fail, 3) if n_expl_fail else None,
            "control_fail_episodes": len(ctrl_fail),
            "yes_bias": yes_bias,
        }
    return res


def child_summary_tier(norms: dict, steps: dict, tier: str) -> dict:
    """Children's item-mean pass rate per bin over the coded non-control items of the chosen tier
    (item-weighted; the per-child summary in norms['_summary'] uses all coded items)."""
    ok = {"T0": {"T0"}, "T0T1": {"T0", "T1"}, "all": {"T0", "T1", "T2"}}[tier]
    out = {}
    for b in BIN_ORDER:
        v = [norms[q]["by_bin"][b]["pass"] for q, st in steps.items()
             if st.get("coded") and st.get("qtype") != "Control" and st.get("visual_tier", "T0") in ok
             and q in norms and b in norms[q]["by_bin"] and norms[q]["by_bin"][b]["n"] >= 8]
        out[b] = {"mean": round(statistics.mean(v), 4), "n_items": len(v)} if v else None
    return out


def child_error_shape(expl_path: Path, steps: dict) -> dict:
    """Same error-shape statistics on the children's transcribed explanations."""
    out = defaultdict(lambda: {"fail_n": 0, "fail_mental": 0, "n": 0, "refusal": 0})
    if not expl_path.exists():
        return {}
    for l in expl_path.open(encoding="utf-8"):
        r = json.loads(l)
        st = steps.get(r["qid"])
        if not st or not st.get("coded") or st.get("visual_tier", "T0") != "T0":
            continue
        o = out[r["bin"]]
        t = r["transcript"]
        o["n"] += 1
        o["refusal"] += int(bool(_REFUSAL_RE.match(t.strip())) or "don't know" in t.lower()[:40])
        if r["code"] == 0:
            o["fail_n"] += 1
            o["fail_mental"] += int(bool(_MENTAL_RE.search(t)))
    return {b: {"n": v["n"], "refusal_rate": round(v["refusal"] / v["n"], 3) if v["n"] else None,
                "expl_fail_with_mental_language": round(v["fail_mental"] / v["fail_n"], 3) if v["fail_n"] else None}
            for b, v in sorted(out.items(), key=lambda kv: BIN_ORDER.index(kv[0]))}


# --------------------------------------------------------------------------- #
def validate_judge(steps, context, judge_fn, cache: JudgeCache | None, max_per_item: int, lang="eng") -> dict:
    """Run the judge on the CHILDREN's transcribed explanations and compare with the coder's 0/1."""
    import random  # noqa: PLC0415
    rng = random.Random(0)
    by_q = defaultdict(list)
    for l in (DATA_DIR / "child_explanations.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        st = steps.get(r["qid"])
        if st and st.get("coded") and st["qtype"] == "Explanation":
            by_q[r["qid"]].append(r)
    res, allpairs = {}, []
    for qid, rs in sorted(by_q.items()):
        ones = [r for r in rs if r["code"] == 1]
        zeros = [r for r in rs if r["code"] == 0]
        rng.shuffle(ones); rng.shuffle(zeros)
        k = max_per_item // 2
        sample = zeros[:k] + ones[:max_per_item - min(k, len(zeros))]
        pairs = []
        for r in sample:
            key = f"child|{r['sub_id']}|{qid}"
            v = cache.get(key) if cache else None
            if v is None:
                if _REFUSAL_RE.match(r["transcript"].strip()):
                    v = "reality"
                else:
                    item = judge_item_dict(steps[qid], context[qid], steps[qid]["text"], steps[qid].get("rubric"))
                    v = judge_fn(item, r["transcript"], lang)
                if cache:
                    cache.put(key, v)
            pred = 1 if v == "tom" else 0
            pairs.append((r["code"], pred))
        allpairs += pairs
        res[qid] = _agreement(pairs)
        res[qid]["n_available"] = len(rs)
    res["_overall"] = _agreement(allpairs)
    return res


def _agreement(pairs):
    n = len(pairs)
    if not n:
        return {"n": 0}
    acc = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (acc - pe) / (1 - pe) if pe < 1 else None
    fp = sum(1 for a, b in pairs if a == 0 and b == 1)
    fn = sum(1 for a, b in pairs if a == 1 and b == 0)
    return {"n": n, "accuracy": round(acc, 3), "kappa": round(kappa, 3) if kappa is not None else None,
            "coder_pass_rate": round(pa, 3), "judge_pass_rate": round(pb, 3),
            "judge_too_lenient": fp, "judge_too_strict": fn}


# --------------------------------------------------------------------------- #
def render_md(reports: list[dict], child_summary: dict, child_shape: dict, judge_val: dict | None,
              judge_label: str, child_tier: dict | None = None, tier: str = "T0") -> str:
    L = [f"# Saxe/Richardson ToM booklet -- arms vs. children (judge: {judge_label}; primary tier: {tier})", ""]
    L.append(f"## Summary score by requested age (proportion correct over coded non-filler {tier} items; children = TD, same items)")
    L.append("")
    L.append("| arm | " + " | ".join(BIN_ORDER) + " |")
    L.append("|---|" + "---|" * len(BIN_ORDER))
    if child_tier:
        L.append(f"| **children ({tier} items, item-mean)** | " + " | ".join(
            f"{child_tier[b]['mean']:.2f} ({child_tier[b]['n_items']} items)" if child_tier.get(b) else "--" for b in BIN_ORDER) + " |")
    for bk in ("B1", "B2"):
        cs = child_summary.get(bk, {})
        L.append(f"| children {bk} (all coded, per-child) | " + " | ".join(
            f"{cs[b]['mean']:.2f} (n={cs[b]['n_children']})" if b in cs else "--" for b in BIN_ORDER) + " |")
    for rep in reports:
        L.append(f"| {rep['arm']} | " + " | ".join(
            (f"{rep['bins'][b]['summary_score']['mean']:.2f}" if b in rep["bins"] and rep["bins"][b]["summary_score"]["mean"] is not None else "--")
            for b in BIN_ORDER) + " |")
    L.append("")
    L.append(f"## Item-matched comparison ({tier} coded items with child n >= 8): mean(model - child), mean|diff|, difficulty rho")
    L.append("")
    L.append("| arm | bin | items | model mean | child mean | mean diff | mean abs diff | rho(difficulty) | 2AFC diff | Expl diff | T1 diff | T2 diff | invalid | refusal | ctrl-fail eps |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rep in reports:
        for b, rb in rep["bins"].items():
            v = rb["vs_children"]["primary"]
            if not v:
                continue
            t1 = rb["vs_children"].get("T1") or {}
            t2 = rb["vs_children"].get("T2") or {}
            two = rb["vs_children"]["2AFC"] or {}
            ex = rb["vs_children"]["Explanation"] or {}
            L.append(f"| {rep['arm']} | {b} | {v['n_items']} | {v['model_mean']:.2f} | {v['child_mean']:.2f} | "
                     f"{v['mean_diff']:+.3f} | {v['mean_abs_diff']:.3f} | {v['rho_difficulty']} | "
                     f"{two.get('mean_diff', '--')} | {ex.get('mean_diff', '--')} | {t1.get('mean_diff', '--')} | {t2.get('mean_diff', '--')} | "
                     f"{rb['invalid_rate']:.2f} | {rb['refusal_rate']:.2f} | {rb['control_fail_episodes']} |")
    L.append("")
    L.append("## By concept (model / child pass rate)")
    L.append("")
    supers = ["Desires", "Belief", "Reference", "Emotion", "Moral Reasoning", "Lies", "Sarcasm"]
    L.append("| arm | bin | " + " | ".join(supers) + " |")
    L.append("|---|---|" + "---|" * len(supers))
    for rep in reports:
        for b, rb in rep["bins"].items():
            cells = []
            for s in supers:
                d = rb["by_super"].get(s)
                cells.append(f"{d['model']:.2f} / {d['child']:.2f}" if d and d["model"] is not None and d["child"] is not None
                             else (f"{d['model']:.2f} / --" if d and d["model"] is not None else "--"))
            L.append(f"| {rep['arm']} | {b} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("## Yes-answer rate on yes/no items (model / child), by the item's key")
    L.append("")
    L.append("Yes/no items cannot be counterbalanced by option order. A model 'yes' rate above the children's on BOTH key groups is a")
    L.append("yes-bias: on 'no'-keyed items (moral reasoning with a false belief) it reads as the child's outcome-based error.")
    L.append("")
    L.append("| arm | bin | key = yes (items) | key = no (items) |")
    L.append("|---|---|---|---|")
    fmt = lambda d: (f"{d['model_yes']:.2f} / {d['child_yes']:.2f} ({d['n_items']})" if d and d.get("model_yes") is not None
                     and d.get("child_yes") is not None else "--")
    for rep in reports:
        for b, rb in rep["bins"].items():
            yb = rb.get("yes_bias") or {}
            L.append(f"| {rep['arm']} | {b} | {fmt(yb.get('key_yes'))} | {fmt(yb.get('key_no'))} |")
    L.append("")
    L.append("## Error shape: failed explanations that still use mental-state language; refusal rate")
    L.append("")
    L.append("| who | bin | n | refusal | fail w/ mental-state language |")
    L.append("|---|---|---|---|---|")
    for b, v in child_shape.items():
        L.append(f"| children | {b} | {v['n']} | {v['refusal_rate']} | {v['expl_fail_with_mental_language']} |")
    for rep in reports:
        for b, rb in rep["bins"].items():
            L.append(f"| {rep['arm']} | {b} | -- | {rb['refusal_rate']} | {rb['expl_fail_with_mental_language']} |")
    L.append("")
    if judge_val:
        o = judge_val["_overall"]
        L.append(f"## Judge validation on children's transcribed explanations (n={o['n']}): accuracy {o['accuracy']}, "
                 f"kappa {o['kappa']}, coder pass {o['coder_pass_rate']} vs judge pass {o['judge_pass_rate']} "
                 f"(too lenient {o['judge_too_lenient']}, too strict {o['judge_too_strict']})")
        L.append("")
        L.append("| item | n | acc | kappa | coder pass | judge pass |")
        L.append("|---|---|---|---|---|---|")
        for qid, v in judge_val.items():
            if qid.startswith("_") or not v.get("n"):
                continue
            L.append(f"| {qid} | {v['n']} | {v['accuracy']} | {v['kappa']} | {v['coder_pass_rate']} | {v['judge_pass_rate']} |")
        L.append("")
    # per-item detail for the first arm per bin (others in json)
    L.append("## Item detail (rate = model pass; child = TD pass at the same bin; tier T1 = picture-supported, T2 = picture-dependent [excluded from primary])")
    L.append("")
    for rep in reports:
        for b, rb in rep["bins"].items():
            L.append(f"### {rep['arm']} @ {b}")
            L.append("")
            L.append("| item | tier | concept | type | model | child (n) | diff | invalid | gated |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for it in rb["items"]:
                L.append(f"| {it['qid']} | {it['tier']} | {it['concept']} | {it['qtype']} | "
                         f"{it['rate'] if it['rate'] is not None else '--'} | "
                         f"{it['child_rate'] if it['child_rate'] is not None else '--'} ({it['child_n'] or 0}) | "
                         f"{it['diff'] if it['diff'] is not None else '--'} | {it['invalid']}/{it['n']} | "
                         f"{it['rate_gated'] if it['rate_gated'] is not None else '--'} |")
            L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--battery", default="data/probes/saxe_booklet.json")
    ap.add_argument("--arm", action="append", default=[], help="LABEL=DIR (saxe_booklet_run.py output dir)")
    ap.add_argument("--judge", default="llm", choices=["llm", "mock", "keyword"])
    ap.add_argument("--judge-backend", default="gemini", choices=["gemini", "gpt", "openai", "anthropic", "gateway"])
    ap.add_argument("--validate-judge", action="store_true", help="judge the children's transcripts vs the coders")
    ap.add_argument("--max-per-item", type=int, default=40)
    ap.add_argument("--workers", type=int, default=16, help="concurrent judge calls (1 = the old sequential path)")
    ap.add_argument("--tier", default="T0", choices=["T0", "T0T1", "all"],
                    help="visual tier defining the primary numbers (default T0: items whose narration states every fact)")
    ap.add_argument("--items-file", default=None, help="JSON split file: keep only the qids under --items-key")
    ap.add_argument("--items-key", default="eval")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--md-out", default=None)
    a = ap.parse_args()

    battery, steps, context, norms = load_battery(Path(a.battery))
    keep = None
    if a.items_file:  # score a subset (e.g. the held-out half of an item split): the rest count as uncoded
        keep = set(json.loads(Path(a.items_file).read_text(encoding="utf-8"))[a.items_key])
        for q, st in steps.items():
            if st.get("coded") and q not in keep:
                st["coded"] = False
    judge_fn, judge_backend = make_judge(a.judge, a.judge_backend)
    judge_label = f"{a.judge}:{a.judge_backend}" if a.judge == "llm" else a.judge

    reports = []
    for spec in a.arm:
        label, d = spec.split("=", 1)
        d = Path(d)
        rows = load_rows(d)
        if keep is not None:  # rows carry their own `coded` flag, which is what aggregate() reads
            for r in rows:
                if r.get("qid") not in keep:
                    r["coded"] = False
        if not rows:
            print(f"[skip] {label}: no booklet_*.jsonl in {d}")
            continue
        cache = JudgeCache(d / f"saxe_judge_{a.judge_backend}.jsonl") if a.judge == "llm" else None
        n_new = prefetch_judgments(rows, steps, context, judge_fn, cache, a.judge, workers=a.workers)
        if n_new:
            print(f"[saxe-score] {label}: {n_new} judge calls, {a.workers} at a time", flush=True)
        scored = score_rows(rows, steps, context, judge_fn, cache, a.judge)
        with (d / f"scored_{judge_label.replace(':', '-')}.jsonl").open("w", encoding="utf-8") as f:
            for r in scored:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rep = aggregate(scored, steps, norms, label, a.tier)
        reports.append(rep)
        for b, rb in rep["bins"].items():
            v = rb["vs_children"]["primary"] or {}
            print(f"[{label} @ {b}] summary {rb['summary_score']['mean']}  vs children: "
                    f"diff {v.get('mean_diff')} |diff| {v.get('mean_abs_diff')} rho {v.get('rho_difficulty')}  "
                    f"invalid {rb['invalid_rate']} refusal {rb['refusal_rate']}")

    judge_val = None
    if a.validate_judge:
        cache = JudgeCache(DATA_DIR / f"judge_cache_{a.judge_backend}.jsonl") if a.judge == "llm" else None
        judge_val = validate_judge(steps, context, judge_fn, cache, a.max_per_item)
        o = judge_val["_overall"]
        print(f"[judge validation] n={o['n']} acc={o['accuracy']} kappa={o['kappa']} "
              f"coder_pass={o['coder_pass_rate']} judge_pass={o['judge_pass_rate']}")

    child_summary = norms.get("_summary", {})
    child_tier = child_summary_tier(norms, steps, a.tier)
    child_shape = child_error_shape(DATA_DIR / "child_explanations.jsonl", steps)
    out = {"judge": judge_label, "tier": a.tier, "arms": reports, "child_summary": child_summary,
           "child_summary_tier": child_tier, "child_error_shape": child_shape,
           "judge_validation": judge_val,
           "judge_usage": (judge_backend.stats() if judge_backend and hasattr(judge_backend, "stats") else None)}
    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"-> {a.json_out}")
    if a.md_out:
        Path(a.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md_out).write_text(render_md(reports, child_summary, child_shape, judge_val, judge_label, child_tier, a.tier), encoding="utf-8")
        print(f"-> {a.md_out}")


if __name__ == "__main__":
    main()
