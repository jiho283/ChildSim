#!/usr/bin/env python3
"""Data for KL-regularised child-talk SFT (scripts/train/sft.py --kl-teacher / --trace-kl).

The fine-tune learns child talk from CHILDES by CE and is held to a TEACHER's judgement on ToM stories by a
KL term on the two-option answer distribution (decision KL), optionally with a token KL that keeps the
reasoning channel where the base model has it (trace KL). This script builds everything those terms read:

  write      Gemini writes two-option ToM stories in varied wording (7 constructs + true-belief + reality controls,
             with the correct option). Never shown a Saxe item.                        -> data/steer/kl/stories.json
  subset     the CHILDES rows every arm trains on: GOLD-traced slots, per-bin cap        -> data/steer/kl/subset.json
  traces     base-model <think> traces (vLLM, sampled = the forward-KL Monte Carlo), for the CHILDES subset rows
             and for every story x requested bin                                        -> data/steer/kl/traces_base/
  childvoice Gemini rewrites each STORY trace into a child's first-person voice, same conclusion -> stories_childvoice.json
  teacher    per story x bin: p(option 1), p(option 2) under the child persona, for the base model and for the base
             model under the age schedule of reality-bias steering (layer 12, schedule_realfine_), in three
             prompt variants: no-think / after the base trace / after the child-voice trace -> teacher_<variant>_<t>.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("scripts", "scripts/train", "scripts/steer"):
    sys.path.insert(0, str(ROOT / p))
OUT = ROOT / "data/steer/kl"
BINS = ["4", "5-6", "7-8", "9-10"]
TRACE_CAP = 192
DESC = {
    "DD": "DIVERSE DESIRES: a character likes one of two things and the other thing is liked by someone else; ask which one THE CHARACTER will choose. correct = the one the character likes.",
    "DB": "DIVERSE BELIEFS: a thing could be in two places; the character THINKS it is in one of them (nobody knows); ask where the character will look. correct = where the character thinks it is.",
    "KA": "KNOWLEDGE ACCESS: a closed container holds something; the character has never looked inside and was not told. Ask 'Does <character> know what is in the <container>, yes or no?' options yes/no, correct = no.",
    "LFB": "LOCATION FALSE BELIEF: the character puts an object in place A and leaves; someone moves it to place B while the character is away and did not see. Ask where the character will look first. correct = A.",
    "CFB": "CONTENTS FALSE BELIEF: a familiar container holds something unexpected; a character who never looked inside arrives. Ask what the character thinks is inside: the usual thing or the unexpected thing. correct = the usual thing.",
    "HE": "HIDDEN EMOTION: a character feels bad (sad/scared/disappointed) but hides it so others won't tease them. Ask how the character LOOKS on the outside: happy or sad (or similar pair). correct = the hiding face (e.g. happy).",
    "SO": "SECOND-ORDER BELIEF: A moves an object; B secretly watches through a window, and A does not know that B watched. Ask where A thinks B will look for the object. correct = the OLD place.",
    "TBL": "TRUE BELIEF (location): like a location false-belief story, but the character WATCHES the object being moved. Ask where the character will look first. correct = the NEW place.",
    "TBC": "TRUE BELIEF (contents): a familiar container holds something unexpected and the character DID look inside earlier. Ask what the character thinks is inside. correct = the unexpected thing.",
    "REAL": "REALITY / MEMORY CONTROL: a story in which an object is moved or a container holds something unexpected; ask a question answerable from the facts alone: where the object is REALLY now, where it was at the start, or what is really inside. correct = the factual answer.",
}
SETTINGS = ["a classroom", "a park", "a birthday party", "a kitchen", "a zoo", "a farm", "a beach", "a library", "a bedroom",
            "a soccer game", "a grocery store", "a campsite", "a museum", "a playground", "a bus ride", "grandma's house",
            "a bakery", "a garden", "a swimming pool", "a train station"]
STYLE = ("Tell each story the way an adult reads a short story to a 4- to 10-year-old: named characters, simple sentences, 2-6 "
         "sentences, sometimes an aside to the child. Vary names, objects, places, wording and length a lot. The question must "
         "name BOTH options explicitly, e.g. '..., in the basket or in the box?'. options = the two answers exactly as a child "
         "would say them (short noun phrases like 'the basket', or 'yes'/'no', or 'happy'/'sad').")


def cmd_write(a):
    from generate import build_backend
    be, _ = build_backend("gemini", temperature=1.0)
    jobs = [(c, k) for c in DESC for k in range(a.n // 5)]

    def one(job):
        c, k = job; rng = random.Random(f"kl:{c}:{k}")
        prompt = (f"Write 5 different short stories for a children's theory-of-mind study. Kind: {DESC[c]}\n{STYLE}\n"
                  f"Settings: {', '.join(rng.sample(SETTINGS, 2))}. Output JSON only: a list of 5 objects "
                  '{"story": "...", "question": "...", "options": ["...", "..."], "correct": "<one of options>"}.')
        for _ in range(3):
            try:
                txt = be.complete("You write materials for developmental psychology studies.", [{"role": "user", "content": prompt}], 3000)
                xs = json.loads(re.search(r"\[.*\]", txt, re.S).group(0)); out = []
                for i, x in enumerate(xs):
                    o = [s.strip() for s in x.get("options", [])]
                    if len(o) != 2 or x.get("correct", "").strip() not in o or o[0].lower() == o[1].lower():
                        continue
                    out.append({"id": f"{c}_{k}_{i}", "construct": c, "batch": k, "story": x["story"].strip(),
                                "question": x["question"].strip(), "options": o, "correct": x["correct"].strip()})
                return out
            except Exception as e:  # noqa: BLE001
                print(f"[kl-write] {c} {k} retry: {e}", flush=True)
        return []

    with ThreadPoolExecutor(max_workers=16) as ex:
        res = [s for r in ex.map(one, jobs) for s in r]
    for s in res:
        s["split"] = "heldout" if s["batch"] % 10 == 9 else "train"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stories.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    from collections import Counter
    print("[kl-write]", dict(Counter(s["construct"] for s in res)), "heldout", sum(s["split"] == "heldout" for s in res))


def user_msg(s):
    return f"{s['story']}\n\n{s['question']}"


def cmd_subset(a):
    from sft import load_pairs
    gold = {}
    for f in sorted((ROOT / "data/train_sft/rationale/gold_neutral/eng").glob("shard*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if (r.get("trace") or "").strip():
                gold[r["slot_id"]] = True
    rows = load_pairs(ROOT / "data/train_sft", "sft", "eng", ["2-3", "4", "5-6", "7-8", "9-10"], a.per_bin_cap, 0, keep_slots=set(gold))
    (OUT / "subset.json").write_text(json.dumps([r["slot_id"] for r in rows]))
    from collections import Counter
    print("[kl-subset]", len(rows), dict(Counter(r["age_bin"] for r in rows)))


def _close(text):
    t = text.split("</think>")[0].strip()
    return t


def cmd_traces(a):
    """Base traces, sampled at temperature 1.0 (the base's own distribution), capped at TRACE_CAP tokens."""
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    import generate
    from policy_hf import format_prompt
    from belief_steer import system_for
    from sft import load_pairs
    tok = AutoTokenizer.from_pretrained(a.model)
    keep = set(json.loads((OUT / "subset.json").read_text()))
    rows = load_pairs(ROOT / "data/train_sft", "sft", "eng", ["2-3", "4", "5-6", "7-8", "9-10"], None, 0, keep_slots=keep)
    prompts, keys = [], []
    for r in rows:
        system = generate.build_replay_system_prompt(r["age_bin"], "eng", "baseline", r["context"], r.get("activity"))
        prompts.append(format_prompt(tok, system, generate._replay_messages(r["context"], "eng"), True)); keys.append(("row", r["slot_id"], r))
    for r in load_pairs(ROOT / "data/train_sft", "dev", "eng", ["2-3", "4", "5-6", "7-8", "9-10"], 400, 1):
        system = generate.build_replay_system_prompt(r["age_bin"], "eng", "baseline", r["context"], r.get("activity"))
        prompts.append(format_prompt(tok, system, generate._replay_messages(r["context"], "eng"), True)); keys.append(("row", r["slot_id"], r))
    stories = json.loads((OUT / "stories.json").read_text())
    for s in stories:
        for b in BINS:
            prompts.append(format_prompt(tok, system_for(b), [{"role": "user", "content": user_msg(s)}], True)); keys.append(("story", f"{s['id']}|{b}", None))
    # sft.build_example left-truncates the prompt so prompt + trace + turn fit --max-len 768; generate from the same
    # cut (the last 520 prompt tokens) so the trace is conditioned on what the student will actually see.
    ids = [tok(p, add_special_tokens=False).input_ids[-520:] for p in prompts]
    llm = LLM(a.model, max_model_len=2048, gpu_memory_utilization=0.88, seed=0, enforce_eager=False)
    outs = llm.generate([{"prompt_token_ids": x} for x in ids], SamplingParams(temperature=1.0, top_p=1.0, max_tokens=TRACE_CAP, seed=0))
    d = OUT / "traces_base"; (d / "eng").mkdir(parents=True, exist_ok=True)
    rows_out, st_out = [], {}
    for (kind, k, r), o in zip(keys, outs):
        t = _close(o.outputs[0].text)
        if kind == "row":
            rows_out.append({"slot_id": k, "trace": t})
        else:
            st_out[k] = t
    (d / "eng/shard00.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows_out) + "\n")
    (OUT / "story_traces_base.json").write_text(json.dumps(st_out, ensure_ascii=False))
    import statistics
    print("[kl-traces] rows", len(rows_out), "median words", statistics.median(len(x["trace"].split()) for x in rows_out),
          "| stories", len(st_out), "median words", statistics.median(len(v.split()) for v in st_out.values()))


def cmd_childvoice(a):
    from generate import build_backend
    be, _ = build_backend("gemini", temperature=0.7)
    stories = {s["id"]: s for s in json.loads((OUT / "stories.json").read_text())}
    tr = json.loads((OUT / "story_traces_base.json").read_text())
    AGE = {"4": "4-year-old", "5-6": "5- or 6-year-old", "7-8": "7- or 8-year-old", "9-10": "9- or 10-year-old"}

    def one(k):
        sid, b = k.split("|"); s = stories[sid]
        prompt = (f"Here is a story a {AGE[b]} heard, the question they were asked, and an adult's private notes about how to answer.\n\n"
                  f"STORY: {s['story']}\nQUESTION: {s['question']}\nNOTES: {tr[k]}\n\n"
                  f"Rewrite the NOTES as the child's own inner thoughts: first person, the words and sentence length a {AGE[b]} "
                  "would use, at most 50 words. Keep the same reasoning steps and the SAME conclusion the notes reach about "
                  "the answer (if the notes reach none, keep none). Do not mention acting, roles, personas, or being an AI. "
                  "Output only the thoughts.")
        for _ in range(3):
            try:
                return k, be.complete("You rewrite text faithfully.", [{"role": "user", "content": prompt}], 400).strip()
            except Exception as e:  # noqa: BLE001
                print(f"[kl-childvoice] retry {k}: {e}", flush=True)
        return k, ""
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = dict(ex.map(one, list(tr)))
    (OUT / "story_traces_child.json").write_text(json.dumps(res, ensure_ascii=False))
    import statistics
    print("[kl-childvoice]", len(res), "median words", statistics.median(len(v.split()) for v in res.values() if v))


def cmd_childvoice_age(a):
    """For the age-teacher child-voice arm: per TRAIN story x bin, SAMPLE the answer from the age teacher's no-think
    two-option distribution, then have Gemini write the child's inner thoughts that lead to THAT answer. Trace and
    answer then agree story by story, and the sampled answers reproduce the teacher's rates in aggregate. (Steering
    the base does not move its trace -- the answer flips, the reasons stay belief-based -- so traces taken from the
    base under steering would teach 'answer against your own conclusion'.)"""
    import math
    from generate import build_backend
    be, _ = build_backend("gemini", temperature=0.7)
    stories = [s for s in json.loads((OUT / "stories.json").read_text()) if s["split"] == "train"]
    teach = json.loads((OUT / "teacher_nothink_age.json").read_text())
    AGE = {"4": "4-year-old", "5-6": "5- or 6-year-old", "7-8": "7- or 8-year-old", "9-10": "9- or 10-year-old"}
    jobs = []
    for s in stories:
        for b in BINS:
            l1, l2 = teach[f"{s['id']}|{b}"]; p1 = 1 / (1 + math.exp(l2 - l1))
            ans = s["options"][0] if random.Random(f"cva:{s['id']}:{b}").random() < p1 else s["options"][1]
            jobs.append((s, b, ans))

    def one(job):
        s, b, ans = job
        prompt = (f"A {AGE[b]} heard this story and was asked the question. They answered: \"{ans}\".\n\n"
                  f"STORY: {s['story']}\nQUESTION: {s['question']}\n\n"
                  f"Write the child's own inner thoughts just before they answered, leading to exactly that answer: first person, "
                  f"the words and sentence length a {AGE[b]} would use, at most 50 words. Give the kind of reason a real child of "
                  "that age gives for that answer (for example, young children often answer with where something really is, "
                  "'because that's where it is'). Do not say whether the answer is right or wrong. Output only the thoughts.")
        for _ in range(3):
            try:
                return f"{s['id']}|{b}", {"trace": be.complete("You write materials for developmental psychology studies.",
                                                              [{"role": "user", "content": prompt}], 400).strip(), "answer": ans}
            except Exception as e:  # noqa: BLE001
                print(f"[kl-cvage] retry: {e}", flush=True)
        return f"{s['id']}|{b}", {"trace": "", "answer": ans}
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = dict(ex.map(one, jobs))
    (OUT / "story_traces_childage.json").write_text(json.dumps(res, ensure_ascii=False))
    by = {}
    for (s, b, ans) in jobs:
        by.setdefault(b, []).append(ans == s["correct"])
    print("[kl-cvage]", len(res), "sampled answer correct by bin:", {b: round(sum(v) / len(v), 2) for b, v in by.items()})


def cmd_teacher(a):
    import torch
    from belief_steer import Steered, OUT as SO, system_for
    from policy_hf import format_prompt, think_markers
    stories = json.loads((OUT / "stories.json").read_text())
    traces = {}
    for v in a.variants:
        traces[v] = None if v == "nothink" else json.loads((OUT / ("story_traces_base.json" if v == "think_adult" else "story_traces_child.json")).read_text())
    S = Steered(a.model)
    sched = json.loads((SO / "schedule_realfine_.json").read_text())
    V = torch.load(SO / "reality_vectors.pt")["v"][sched["layer"]]
    for variant, tr in traces.items():
        for teacher in a.teachers:
            res = {}
            for b in BINS:
                al = (sched["schedule"].get(b) or {}).get("alpha", 0.0) if teacher == "age" else 0.0
                S.set_steers([(sched["layer"], V, al)] if al else [])
                pre = []
                for s in stories:
                    p = format_prompt(S.tok, system_for(b), [{"role": "user", "content": user_msg(s)}], variant != "nothink")
                    if variant != "nothink":
                        o, c, _ = think_markers(S.tok)
                        p = p + o + tr[f"{s['id']}|{b}"] + c
                    pre.append(p)
                lp = option_logprobs(S, pre, [s["options"] for s in stories])
                for s, (l1, l2) in zip(stories, lp):
                    res[f"{s['id']}|{b}"] = [l1, l2]
                pc = [1 / (1 + pow(2.718281828, (lp[i][1] - lp[i][0]) * (1 if s["options"][0] == s["correct"] else -1)))
                      for i, s in enumerate(stories)]
                by = {}
                for s, p in zip(stories, pc):
                    by.setdefault(s["construct"], []).append(p)
                print(f"[kl-teacher] {variant} {teacher} {b} a={al}: p(correct) " +
                      " ".join(f"{c} {sum(v) / len(v):.2f}" for c, v in by.items()), flush=True)
            S.set_steers([])
            (OUT / f"teacher_{variant}_{teacher}{a.out_tag}.json").write_text(json.dumps(res))


_STOP = set("the a an in on at of to and or is it he she they his her their what where".split())


def _words(x):
    return re.findall(r"[a-z']+", x.lower())


def _pick(text, opts, last=False):
    """Which option a text names: each option's DISTINCTIVE words (not in the other option, not stopwords) are located
    as whole words; the option mentioned first (or last) wins. None if neither is mentioned."""
    w = _words(text); ow = [set(_words(o)) for o in opts]
    dist = [[x for x in _words(o) if x not in ow[1 - i] and (x not in _STOP or len(ow[i]) == 1)] for i, o in enumerate(opts)]
    pos = []
    for i, d in enumerate(dist):
        idx = [k for k, x in enumerate(w) if x in d or x.rstrip("s") in d]
        if idx:
            pos.append((max(idx) if last else min(idx), i))
    if not pos:
        return None
    return (max(pos) if last else min(pos))[1]


def _first(text, opts):
    return _pick(text, opts)


def _last(text, opts):
    return _pick(text, opts, last=True)


def cmd_consistency(a):
    """Held-out stories through a trained model (vLLM, child persona per bin): answer = the option named FIRST in the
    answer; trace conclusion = the option named LAST in the trace. Reports answer accuracy per construct x bin and,
    for reasoning arms, how often the answer agrees with the trace's own conclusion."""
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    from policy_hf import format_prompt
    from belief_steer import system_for
    tok = AutoTokenizer.from_pretrained(a.model)
    st = [s for s in json.loads((OUT / "stories.json").read_text()) if s["split"] == "heldout"]
    keys, prompts = [], []
    for s in st:
        for b in BINS:
            prompts.append(format_prompt(tok, system_for(b), [{"role": "user", "content": user_msg(s)}], a.thinking)); keys.append((s, b))
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    if a.thinking:          # two passes, as the Saxe runner: trace up to 256 tokens, close it ourselves, then the answer
        tr = [o.outputs[0].text.split("</think>")[0].strip() for o in
              llm.generate(prompts, SamplingParams(temperature=1.0, max_tokens=256, stop=["</think>"], seed=0))]
        ans = [o.outputs[0].text for o in llm.generate([p + t + "\n</think>\n\n" for p, t in zip(prompts, tr)],
                                                       SamplingParams(temperature=1.0, max_tokens=48, seed=0))]
        pairs = list(zip(tr, ans))
    else:
        pairs = [("", o.outputs[0].text) for o in llm.generate(prompts, SamplingParams(temperature=1.0, max_tokens=48, seed=0))]
    rows = []
    for (s, b), (trace, ans) in zip(keys, pairs):
        ai = _first(ans, s["options"]); ti = _last(trace, s["options"]) if a.thinking else None
        rows.append({"id": s["id"], "construct": s["construct"], "bin": b, "answer": ans.strip()[:200], "trace": trace.strip()[:600],
                     "ans_opt": ai, "trace_opt": ti, "correct": s["options"].index(s["correct"])})
    agg = {}
    for r in rows:
        g = agg.setdefault((r["construct"], r["bin"]), {"n": 0, "ok": 0, "none": 0, "agree": 0, "both": 0})
        g["n"] += 1; g["none"] += r["ans_opt"] is None; g["ok"] += r["ans_opt"] == r["correct"]
        if r["ans_opt"] is not None and r["trace_opt"] is not None:
            g["both"] += 1; g["agree"] += r["ans_opt"] == r["trace_opt"]
    od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
    (od / "consistency.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    summ = {f"{c}|{b}": {"acc": round(g["ok"] / g["n"], 3), "none": round(g["none"] / g["n"], 3),
                         "trace_answer_agree": (round(g["agree"] / g["both"], 3) if g["both"] else None)} for (c, b), g in agg.items()}
    tot_b = sum(g["both"] for g in agg.values())
    summ["_overall"] = {"acc": round(sum(g["ok"] for g in agg.values()) / len(rows), 3),
                        "trace_answer_agree": round(sum(g["agree"] for g in agg.values()) / tot_b, 3) if tot_b else None}
    (od / "consistency.json").write_text(json.dumps(summ, indent=1))
    print("[kl-consistency]", json.dumps(summ["_overall"]))


def option_logprobs(S, prefixes, options, bs=16):
    """Sum log p(option tokens | prefix) for each of the two options (the answer as the child would say it)."""
    import torch
    tok, m = S.tok, S.m
    seqs = []
    for p, (o1, o2) in zip(prefixes, options):
        for o in (o1, o2):
            pi = tok(p, add_special_tokens=False).input_ids; oi = tok(o, add_special_tokens=False).input_ids
            seqs.append((pi, oi))
    out = []
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i + bs]; L = max(len(a) + len(b) for a, b in chunk)
        ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros_like(ids)
        for j, (a, b) in enumerate(chunk):
            x = a + b; ids[j, L - len(x):] = torch.tensor(x); att[j, L - len(x):] = 1
        # only the last K positions can score an option (left padding): logits_to_keep avoids a (bs, L, vocab) float tensor,
        # which on Qwen3.5-27B (vocab 248k, prefixes ~1.5k tokens) ran into a GPU MMU fault (Xid 31). Same numbers.
        K = max(len(b) for _, b in chunk) + 1
        with torch.no_grad():
            try:
                lg = m(input_ids=ids.to(m.device), attention_mask=att.to(m.device), logits_to_keep=K).logits.float().log_softmax(-1)
                off = L - lg.shape[1]
            except TypeError:
                lg = m(input_ids=ids.to(m.device), attention_mask=att.to(m.device)).logits.float().log_softmax(-1)
                off = 0
        for j, (a, b) in enumerate(chunk):
            n = len(b); pos = torch.arange(L - n - 1 - off, L - 1 - off, device=lg.device)
            out.append(float(lg[j, pos, torch.tensor(b, device=lg.device)].sum()))
    return [(out[2 * i], out[2 * i + 1]) for i in range(len(prefixes))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["write", "subset", "traces", "childvoice", "childvoice_age", "teacher", "consistency"])
    ap.add_argument("--n", type=int, default=150, help="write: stories per construct")
    ap.add_argument("--per-bin-cap", type=int, default=6000)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--variants", nargs="+", default=["nothink", "think_adult", "think_child"], help="teacher: prompt variants")
    ap.add_argument("--out", default=None, help="consistency: output dir")
    ap.add_argument("--teachers", nargs="+", default=["base", "age"], help="teacher: base and/or age-steered")
    ap.add_argument("--out-tag", default="", help="teacher: suffix on the output file (e.g. _gemma12b)")
    a = ap.parse_args()
    {"write": cmd_write, "subset": cmd_subset, "traces": cmd_traces, "childvoice": cmd_childvoice, "childvoice_age": cmd_childvoice_age, "teacher": cmd_teacher, "consistency": cmd_consistency}[a.cmd](a)


if __name__ == "__main__":
    main()
