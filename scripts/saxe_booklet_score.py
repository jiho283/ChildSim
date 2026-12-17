#!/usr/bin/env python3
"""Score Saxe/Richardson booklet episodes (saxe_booklet_run.py output) against the children's norms.

Three readings:
  1. ITEM-MATCHED LEVEL  -- for every coded item, the arm's pass rate at requested bin b next to
     the typically-developing children's pass rate at age bin b on the SAME item (n shown). The
     summary score (proportion correct over coded non-filler items, the authors' definition) is
     compared bin by bin, so the age SLOPE of the model can be read against the children's.
  2. DIFFICULTY ALIGNMENT -- Spearman rho between item difficulty for children (1 - pass) and
     item error for the model, per bin: does the model find hard what children find hard?
  3. ERROR SHAPE          -- among FAILED explanation answers, how often the model's wrong
     explanation still uses mental-state language vs. how often the children's did; the
     refusal ("I don't know") rate; the invalid (unclassifiable) rate.
The primary numbers use the T0 items (the narration states every fact the question needs).

Scoring rules (the authors'): forced-choice by the option the child commits to; explanations
by the per-item rubric (LLM judge; the coding sheet's criterion + ToMBookletExamples.pdf);
"I don't know" = incorrect; a non-response = NA (excluded, counted as `invalid`). Judge verdicts
are cached per arm in <arm dir>/saxe_judge_<backend>.jsonl.

--validate-judge runs the SAME judge on the children's transcribed explanations (with the
original coder's 0/1) and reports agreement / Cohen's kappa per item.

Usage
  python scripts/saxe_booklet_score.py --arm BAL_gemini_baseline=data/generated/eng/saxe/BAL_gemini_baseline \
      --judge llm --judge-backend gemini --tier T0 --json-out data/generated/eng/saxe/BAL_gemini_baseline/report_gemini.json
  python scripts/saxe_booklet_score.py --validate-judge --judge-backend gpt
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
# Judge
# --------------------------------------------------------------------------- #
JUDGE_SYSTEM = (
    "You are a careful developmental-psychology rater scoring a child's answer to a "
    "theory-of-mind task. You are given a short story, the question, the child's free-text "
    "answer, and a RUBRIC that defines exactly what counts as a PASS. Apply the rubric "
    "literally. Do NOT reward an answer for being long or articulate -- reward it only if it "
    "meets every clause of the rubric. If the answer is empty, off-topic, or only restates "
    "the story, it FAILs. Answer with exactly one word: PASS or FAIL."
)


def _judge_prompt(item: dict, response: str) -> str:
    return (
        f"STORY:\n{item['scenario_en']}\n\nQUESTION:\n{item['question_en']}\n\n"
        f"CHILD'S ANSWER:\n{response}\n\nRUBRIC (defines PASS):\n{item['tom_rubric']}\n\n"
        "Does the child's answer meet the rubric? Reply with exactly one word: PASS or FAIL."
    )


def _parse_verdict(text: str) -> str:
    t = text.strip().lower()
    # check FAIL first: 'fail' does not contain 'pass', but be order-robust anyway
    if t.startswith("fail") or "fail" in t[:10]:
        return "reality"
    if t.startswith("pass") or "pass" in t[:10]:
        return "tom"
    return "other"


def make_llm_judge(backend: str = "gemini", model: str | None = None):
    """The LLM judge on any provider of generate.build_backend, at temperature 0. Returns (judge_fn, backend) so
    the caller can read token/call usage after scoring. judge_fn(item, response, lang) -> 'tom' (PASS) |
    'reality' (FAIL) | 'other' (unparseable)."""
    be, _ = generate.build_backend(backend, model, temperature=0.0)

    def judge_fn(item, response, lang):
        out = be.complete(JUDGE_SYSTEM, [{"role": "user", "content": _judge_prompt(item, response)}], max_tokens=8)
        return _parse_verdict(out)

    return judge_fn, be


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
def prefetch_judgments(rows, steps, context, judge_fn, cache, lang="eng", workers=16):
    """Run every judge call score_rows would make, `workers` at a time, into the cache; score_rows then only reads it.
    The misses are found by a dry pass of score_rows itself (a recording cache + stub judge), so the two cannot disagree
    on which rows need the judge or on their keys."""
    if workers <= 1:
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
    score_rows(rows, steps, context, _stub, rec, lang)
    lock = threading.Lock()

    def _one(kv):
        key, (item, response, lang_) = kv
        v = judge_fn(item, response, lang_)
        with lock:
            cache.put(key, v)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_one, jobs.items()))
    return len(jobs)


def score_rows(rows: list[dict], steps: dict, context: dict, judge_fn, cache: JudgeCache,
               lang: str = "eng") -> list[dict]:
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
            else:
                key = f"{r['episode']}|{r['qid']}|choice"
                v = cache.get(key)
                if v is None:
                    item = judge_item_dict(step, context[r["qid"]], r["question"],
                                           choice_rubric(step, r.get("correct_option"), r.get("options_rendered")),
                                           explanation=False)
                    v = judge_fn(item, resp, lang)
                    cache.put(key, v)
                r["score"] = 1 if v == "tom" else 0 if v == "reality" else None
                r["how"] = "judge-choice"
        elif step["qtype"] == "Control":
            r["score"] = int(any(key_hit(k, resp.lower()) for k in step.get("expect_keys", [])))
            r["how"] = "expect_keys"
        elif step["qtype"] in ("Explanation",):
            if r["refusal"]:
                r["score"], r["how"] = 0, "refusal"      # the authors' rule
            else:
                key = f"{r['episode']}|{r['qid']}|expl"
                v = cache.get(key)
                if v is None:
                    item = judge_item_dict(step, context[r["qid"]], r["question"], step.get("rubric"))
                    v = judge_fn(item, resp, lang)
                    cache.put(key, v)
                r["score"] = 1 if v == "tom" else 0 if v == "reality" else None
                r["how"] = "judge-llm"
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


def aggregate(rows: list[dict], steps: dict, norms: dict, label: str) -> dict:
    """Per bin: item table, summary score, norm comparison, gate, error shape.
    The T0 items define the PRIMARY numbers (summary_score, vs_children['primary'], by_super, error shape);
    the item table carries every coded item with its tier, and vs_children also reports each tier separately."""
    ok_tier = {"T0"}
    res = {"arm": label, "tier": "T0", "bins": {}}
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


def child_summary_tier(norms: dict, steps: dict) -> dict:
    """Children's item-mean pass rate per bin over the coded non-control T0 items
    (item-weighted; the per-child summary in norms['_summary'] uses all coded items)."""
    out = {}
    for b in BIN_ORDER:
        v = [norms[q]["by_bin"][b]["pass"] for q, st in steps.items()
             if st.get("coded") and st.get("qtype") != "Control" and st.get("visual_tier", "T0") == "T0"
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
def validate_judge(steps, context, judge_fn, cache: JudgeCache, max_per_item: int, lang="eng") -> dict:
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
            v = cache.get(key)
            if v is None:
                if _REFUSAL_RE.match(r["transcript"].strip()):
                    v = "reality"
                else:
                    item = judge_item_dict(steps[qid], context[qid], steps[qid]["text"], steps[qid].get("rubric"))
                    v = judge_fn(item, r["transcript"], lang)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--battery", default="data/probes/saxe_booklet.json")
    ap.add_argument("--arm", action="append", default=[], help="LABEL=DIR (saxe_booklet_run.py output dir)")
    ap.add_argument("--judge", default="llm", choices=["llm"], help="the LLM judge (the only judge)")
    ap.add_argument("--judge-backend", default="gemini", choices=["gemini", "gpt", "openai", "anthropic", "gateway"])
    ap.add_argument("--validate-judge", action="store_true", help="judge the children's transcripts vs the coders")
    ap.add_argument("--max-per-item", type=int, default=40)
    ap.add_argument("--workers", type=int, default=16, help="concurrent judge calls (1 = sequential)")
    ap.add_argument("--tier", default="T0", choices=["T0"],
                    help="visual tier defining the primary numbers (T0: items whose narration states every fact)")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    battery, steps, context, norms = load_battery(Path(a.battery))
    judge_fn, judge_backend = make_llm_judge(backend=a.judge_backend)
    judge_label = f"llm:{a.judge_backend}"

    reports = []
    for spec in a.arm:
        label, d = spec.split("=", 1)
        d = Path(d)
        rows = load_rows(d)
        if not rows:
            print(f"[skip] {label}: no booklet_*.jsonl in {d}")
            continue
        cache = JudgeCache(d / f"saxe_judge_{a.judge_backend}.jsonl")
        n_new = prefetch_judgments(rows, steps, context, judge_fn, cache, workers=a.workers)
        if n_new:
            print(f"[saxe-score] {label}: {n_new} judge calls, {a.workers} at a time", flush=True)
        scored = score_rows(rows, steps, context, judge_fn, cache)
        with (d / f"scored_{judge_label.replace(':', '-')}.jsonl").open("w", encoding="utf-8") as f:
            for r in scored:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rep = aggregate(scored, steps, norms, label)
        reports.append(rep)
        for b, rb in rep["bins"].items():
            v = rb["vs_children"]["primary"] or {}
            print(f"[{label} @ {b}] summary {rb['summary_score']['mean']}  vs children: "
                    f"diff {v.get('mean_diff')} |diff| {v.get('mean_abs_diff')} rho {v.get('rho_difficulty')}  "
                    f"invalid {rb['invalid_rate']} refusal {rb['refusal_rate']}")

    judge_val = None
    if a.validate_judge:
        cache = JudgeCache(DATA_DIR / f"judge_cache_{a.judge_backend}.jsonl")
        judge_val = validate_judge(steps, context, judge_fn, cache, a.max_per_item)
        o = judge_val["_overall"]
        print(f"[judge validation] n={o['n']} acc={o['accuracy']} kappa={o['kappa']} "
              f"coder_pass={o['coder_pass_rate']} judge_pass={o['judge_pass_rate']}")

    child_summary = norms.get("_summary", {})
    child_tier = child_summary_tier(norms, steps)
    child_shape = child_error_shape(DATA_DIR / "child_explanations.jsonl", steps)
    out = {"judge": judge_label, "tier": "T0", "arms": reports, "child_summary": child_summary,
           "child_summary_tier": child_tier, "child_error_shape": child_shape,
           "judge_validation": judge_val,
           "judge_usage": judge_backend.stats()}
    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"-> {a.json_out}")


if __name__ == "__main__":
    main()
