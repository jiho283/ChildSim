#!/usr/bin/env python3
"""Does the answer follow the thought? (2026-11-10, for the trace-only steering claim "competence lives in the thought")

Booklet two-option (2AFC) coded items at ages 4 and 5-6. A judge reads ONLY the model's reasoning trace (question and the two
options, never the answer) and says which option the reasoning settles on, or NONE. Against the answer the model gave (runtime
choice) this gives, per arm x age x item group (false-belief items / the rest):
  decided      share of traces that settle on an option
  trace acc    the trace's option is the correct one (decided traces)
  agree        answer = trace's option (decided traces)
  err in trace P(trace settled on the wrong option | wrong answer)   -- the error was already in the thought
  repair       P(answer correct | trace settled on the wrong option) -- the unsteered answer pass undoes a wrong thought
Under trace-only steering the answer pass is unsteered, so a high "err in trace" with low "repair" means the lowered competence
is carried by the thought alone. CIs: item-cluster bootstrap (1,000).

Judge = Gemini 3.8 Flash at temperature 0 (GEMINI_ROUTE decides the gateway), one call per row, cached in
data/generated/eng/paper/review_cpu/trace_answer_cache.jsonl. Rows whose runtime choice could not be parsed are dropped (counted).

  GEMINI_ROUTE=gateway python scripts/paper/review_trace_answer.py   -> review_cpu/{trace_answer.md, trace_answer.json}
"""
import glob, hashlib, json, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from generate import build_backend  # noqa: E402

OUT = ROOT / "data/generated/eng/paper/review_cpu"
CACHE = OUT / "trace_answer_cache.jsonl"
S, P = ROOT / "data/generated/eng/saxe", ROOT / "data/generated/eng/saxe/steer_parts"
BINS = ["4", "5-6"]
# label -> booklet dirs (generated parts or assembled arms); missing dirs are skipped, so a rerun picks up new arms
ARMS = {
    "unsteered α0 s0": [P / "HF_27b_at4nokl_s0_4", P / "HF_27b_at4nokl_s0_5-6"],
    "unsteered α0 s2": [P / "HF_27b_at4nokl_s2_4", P / "HF_27b_at4nokl_s2_5-6"],
    "both-phase r s0": [S / "BALR_27b_at4own"],
    "both-phase r s2": [S / "BALR_27b_at4nokl_s2own"],
    "trace-only r s0": [P / "BALT_27b_at4own_4", P / "BALT_27b_at4own_5-6"],
    "trace-only r s2": [P / "BALT_27b_at4nokl_s2own_4", P / "BALT_27b_at4nokl_s2own_5-6"],
    "trace-only r s3": [P / "BALT_27b_at4nokl_s3own_4", P / "BALT_27b_at4nokl_s3own_5-6"],
    "trace-only random s0": [P / "BALT_27b_at4ownR_4", P / "BALT_27b_at4ownR_5-6"],
}
SYSTEM = "You read a child's private reasoning and report which answer it settles on. Reply with one letter: A, B or N."
PROMPT = """A child was asked a question with two options and thought aloud before answering. You see only the thinking, not the answer.

Question: {q}
Option A: {a}
Option B: {b}

Thinking:
\"\"\"{t}\"\"\"

Which option does the thinking settle on as the answer? Reply A or B. Reply N only if the thinking does not point to either option."""


def rows():
    out = []
    for lab, dirs in ARMS.items():
        for d in dirs:
            for f in sorted(glob.glob(str(d / "booklet_*.jsonl"))):
                for line in open(f):
                    r = json.loads(line)
                    if r["kind"] != "ask" or not r.get("coded") or r["qtype"] != "2AFC" or r["target_bin"] not in BINS:
                        continue
                    out.append({"arm": lab, "bin": r["target_bin"], "qid": r["qid"], "episode": r["episode"],
                                "fb": (r.get("concept") or "").startswith("False Belief"), "q": r["question"],
                                "opts": r["options_rendered"], "correct": r["correct_option"],
                                "ans_ok": r.get("runtime_correct") if r.get("runtime_choice") is not None else None,
                                "trace": (r.get("think_trace") or "").strip(), "trunc": bool(r.get("trace_truncated"))})
    return out


def key(r):
    return hashlib.sha1(json.dumps([r["q"], r["opts"], r["trace"]]).encode()).hexdigest()


def judge_all(rs):
    cache = {}
    if CACHE.exists():
        for line in CACHE.open():
            d = json.loads(line); cache[d["k"]] = d["v"]
    todo = {key(r): r for r in rs if key(r) not in cache and r["trace"]}
    if todo:
        be, _ = build_backend("gemini", temperature=0.0)

        def one(item):
            k, r = item
            msg = PROMPT.format(q=r["q"], a=r["opts"][0], b=r["opts"][1], t=r["trace"])
            for _ in range(3):
                try:
                    txt = be.complete(SYSTEM, [{"role": "user", "content": msg}], 8).strip().upper()
                    return k, txt[:1] if txt[:1] in "ABN" else "N"
                except Exception as e:  # noqa: BLE001
                    err = repr(e)
            return k, "ERR:" + err[:80]
        with ThreadPoolExecutor(12) as ex, CACHE.open("a") as fh:
            for i, (k, v) in enumerate(ex.map(one, todo.items())):
                if not v.startswith("ERR"):
                    cache[k] = v; fh.write(json.dumps({"k": k, "v": v}) + "\n")
                if i % 500 == 0:
                    print(f"  judged {i}/{len(todo)}", flush=True)
    for r in rs:
        v = cache.get(key(r), "N" if not r["trace"] else None)
        r["trace_opt"] = None if v in (None, "N") else r["opts"]["AB".index(v)]
        r["trace_ok"] = None if r["trace_opt"] is None else r["trace_opt"] == r["correct"]


def stats(rs, rng, B=1000):
    rs = [r for r in rs if r["ans_ok"] is not None]
    by_item = defaultdict(list)
    for r in rs:
        by_item[r["qid"]].append(r)
    items = sorted(by_item)

    def m(sample):
        dec = [r for r in sample if r["trace_ok"] is not None]
        wrong = [r for r in dec if not r["ans_ok"]]
        twrong = [r for r in dec if not r["trace_ok"]]
        mean = lambda xs: float(np.mean(xs)) if xs else float("nan")  # noqa: E731
        return {"n": len(sample), "ans_acc": mean([r["ans_ok"] for r in sample]), "decided": mean([r["trace_ok"] is not None for r in sample]),
                "trace_acc": mean([r["trace_ok"] for r in dec]), "agree": mean([(r["trace_opt"] == r["correct"]) == r["ans_ok"] for r in dec]),
                "err_in_trace": mean([not r["trace_ok"] for r in wrong]), "n_wrong": len(wrong),
                "repair": mean([r["ans_ok"] for r in twrong]), "n_trace_wrong": len(twrong)}
    out = m(rs)
    boots = defaultdict(list)
    for _ in range(B):
        s = [r for q in rng.choice(items, len(items)) for r in by_item[q]]
        for k, v in m(s).items():
            if k in ("agree", "err_in_trace", "repair"):
                boots[k].append(v)
    for k, v in boots.items():
        v = np.sort(np.array(v)[~np.isnan(v)])
        out[k + "_ci"] = [float(v[int(.025 * len(v))]), float(v[int(.975 * len(v)) - 1])] if len(v) > 20 else None
    return out


def f(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}".replace("0.", ".", 1)


def fc(v, k):
    c = v.get(k + "_ci")
    return f"{f(v[k])} [{f(c[0])}, {f(c[1])}]" if c else f(v[k])


def main():
    rs = rows()
    print(f"{len(rs)} rows, arms present: {sorted({r['arm'] for r in rs})}", flush=True)
    judge_all(rs)
    rng = np.random.default_rng(0)
    J = {}
    L = ["# Does the answer follow the thought? (booklet 2AFC, ages 4 and 5–6)", "",
         "A judge (Gemini, temperature 0) reads only the reasoning trace and names the option it settles on (or none). "
         "*agree* = the answer is the trace's option; *err in trace* = P(trace settled on the wrong option | wrong answer); "
         "*repair* = P(correct answer | trace settled on the wrong option). Under trace-only steering the answer pass is unsteered. "
         "CIs: item-cluster bootstrap (1,000).", ""]
    for grp, gl in ((True, "false-belief items"), (False, "other 2AFC items")):
        L += [f"## {gl}", "", "| arm | age | n | answer correct | trace decided | trace correct | agree | err in trace (n wrong) | repair (n trace wrong) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for lab in ARMS:
            for b in BINS:
                sub = [r for r in rs if r["arm"] == lab and r["bin"] == b and r["fb"] == grp]
                if not sub:
                    continue
                v = stats(sub, rng)
                v["dropped_unparsed"] = sum(r["ans_ok"] is None for r in sub)
                v["truncated"] = sum(r["trunc"] for r in sub)
                J.setdefault(gl, {}).setdefault(lab, {})[b] = v
                L.append(f"| {lab} | {b} | {v['n']} | {f(v['ans_acc'])} | {f(v['decided'])} | {f(v['trace_acc'])} | {fc(v, 'agree')} | "
                         f"{fc(v, 'err_in_trace')} ({v['n_wrong']}) | {fc(v, 'repair')} ({v['n_trace_wrong']}) |")
        L.append("")
    drop = sum(r["ans_ok"] is None for r in rs); trunc = sum(r["trunc"] for r in rs)
    L += [f"Dropped (answer not parsed): {drop} of {len(rs)} rows. Truncated traces (768-token cap): {trunc}."]
    (OUT / "trace_answer.json").write_text(json.dumps(J, indent=1))
    (OUT / "trace_answer.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
