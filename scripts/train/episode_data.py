#!/usr/bin/env python3
"""Competence-preserving rehearsal data (experiment A): multi-turn ToM EPISODES answered CORRECTLY in a child's voice.

Why this and not the earlier rehearsal: 1,000 template rows of one-turn two-option stories kept those stories at 1.00/1.00
but left the Saxe booklet exactly where child-talk SFT had it -- a FORMAT fit. These episodes vary what that did not:
several questions per story, mixed constructs in one episode, "Why?" follow-ups that need a reason, controls, the child's
own preferences, emotion and moral questions, and long narration between questions. Written by Gemini from a construct
list (never shown a Saxe item). Every answer is the CORRECT one, said the way a child says it (few words, simple reason).

  write   -> data/steer/kl/episodes.json        (split train / heldout by batch)
  build   -> data/train_sft_ep/  (CHILDES corpus + episode rows, replay format, activity language_test)
             + data/steer/kl/subset_ep.json (the 30k CHILDES slots + the episode rows)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("scripts", "scripts/train"):
    sys.path.insert(0, str(ROOT / p))
OUT = ROOT / "data/steer/kl"
SFT = ROOT / "data/train_sft"
BINS = ["4", "5-6", "7-8", "9-10"]
KINDS = ["first-order false belief about a LOCATION (object moved while the character was away)",
         "first-order false belief about CONTENTS (a familiar box holds something unexpected)",
         "true belief (the character SAW the change)", "knowledge access (did the character see / was told?)",
         "diverse desires (first ask what the CHILD likes, then what the character who likes the other thing will choose)",
         "diverse beliefs (the character thinks something the child may not)", "belief-based emotion (how the character feels "
         "when they THINK something, before they find out)", "desire-based emotion (gets / does not get what they want)",
         "hidden emotion (feels one thing, shows another)", "second-order belief (what A thinks B thinks)",
         "moral judgment with a false belief (someone causes harm by mistake: is that naughty? why?)",
         "a white lie or sarcasm (what did they really mean? why did they say that?)"]
# Coverage set (experiment A4): the constructs the A1/A2 rehearsal never asked and on which the trained model fell BELOW
# 9-10-year-olds before any steering -- emotion that depends on the character's past, emotion that depends on a belief,
# shown vs felt emotion, and moral judgment that weighs what the actor knew and meant. Steering can only lower a rate,
# so a construct that is under the children at 9-10 unsteered cannot be fixed downstream.
KINDS_COV = ["emotion from a PAST experience (something good or bad happened with a person, animal or thing earlier in the "
             "story; later the character meets it again although nothing bad/good is happening right now -- how do they feel "
             "NOW, and why? the answer depends on what they remember, not on how the thing looks now; vary what it is -- a toy, a slide, a neighbour, a game, a place, a food -- not mostly animals)",
             "emotion from a past experience, the other way (looks scary or sad now, but the character remembers it was fun "
             "or kind before)",
             "belief-based emotion (the character WRONGLY thinks something good or bad is coming -- how do they feel before "
             "they find out? and after?)",
             "belief-based emotion about a surprise (someone does not know about a surprise or a loss yet -- how do they feel?)",
             "hidden emotion (how does the character really feel inside, and what face do they show, and why hide it?)",
             "mixed emotions (one event that makes the character feel two things at once)",
             "desire-based emotion (they get or do not get what they wanted -- how do they feel?)",
             "moral judgment with a TRUE belief (the character KNEW and did something unkind on purpose -- is that naughty? why?) "
             "contrasted in the same episode with an accident by someone who did not know",
             "moral judgment about intentions (someone tried to help but it went wrong, someone tried to be mean but nothing "
             "bad happened -- who was naughtier? why?)"]
SETTINGS = ["a classroom", "a park", "a birthday party", "a kitchen", "a zoo", "a farm", "a beach", "a library", "a bedroom",
            "a soccer game", "a grocery store", "a campsite", "a museum", "a playground", "a bus ride", "grandma's house",
            "a bakery", "a garden", "a swimming pool", "a train station", "a pet shop", "a snowy yard"]
PROMPT = """Write {k} different episodes for a children's theory-of-mind study, read aloud by a friendly adult to a child.
Each episode is ONE story told in 3-6 short narration steps, with 4-7 questions spread through it (not all at the end).
Use these kinds of questions across the episode (mix at least three kinds): {kinds}.
Also include: at least one "Why?" or "How do you know?" follow-up right after a question, one control question that can be
answered from the facts alone (where is it really / what happened first), and where natural a question about what the CHILD
likes. Choice questions must name both options ("... the basket or the box?").
For every question give the answer a child who UNDERSTANDS gives -- always the correct one -- in a child's words: a few
words, simple grammar, a short reason for Why questions (e.g. "because she didn't see him move it"). For a question about
the child's own preference, pick one. Settings: {settings}. Vary names, objects, wording and length a lot.
Output JSON only: a list of {k} objects {{"steps": [{{"narrate": "..."}} or {{"ask": "...", "answer": "...", "kind": "<short label>"}}, ...]}}."""


def cmd_write(a):
    from generate import build_backend
    be, _ = build_backend("gemini", temperature=1.0)

    def one(k):
        if a.set == "cov":
            rng = random.Random(f"epcov:{k}")
            kinds = rng.sample(KINDS_COV, 4) + rng.sample(KINDS, 1)
        else:
            rng = random.Random(f"ep:{k}")
            kinds = rng.sample(KINDS, 5)
        p = PROMPT.format(k=3, kinds="; ".join(kinds), settings=", ".join(rng.sample(SETTINGS, 3)))
        for _ in range(3):
            try:
                txt = be.complete("You write materials for developmental psychology studies.", [{"role": "user", "content": p}], 6000)
                xs = json.loads(re.search(r"\[.*\]", txt, re.S).group(0)); out = []
                for i, x in enumerate(xs):
                    st = [s for s in x.get("steps", []) if isinstance(s, dict) and (s.get("narrate") or (s.get("ask") and s.get("answer")))]
                    if sum("ask" in s for s in st) >= 3:
                        out.append({"id": f"{'epc' if a.set == 'cov' else 'ep'}{k}_{i}", "batch": k, "split": "heldout" if k % 10 == 9 else "train", "steps": st})
                return out
            except Exception as e:  # noqa: BLE001
                print(f"[ep-write] {k} retry: {e}", flush=True)
        return []
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = [e for r in ex.map(one, range(a.n // 3)) for e in r]
    (OUT / ("episodes_cov.json" if a.set == "cov" else "episodes.json")).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    n_q = sum(sum("ask" in s for s in e["steps"]) for e in res)
    print(f"[ep-write] {len(res)} episodes, {n_q} questions, heldout {sum(e['split'] == 'heldout' for e in res)}")


def cmd_build(a):
    eps = [e for f in a.episodes for e in json.loads((OUT / f).read_text()) if e["split"] == "train"]
    dst = ROOT / a.dst
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "sft/eng").mkdir(parents=True)
    os.symlink(SFT / "dev", dst / "dev")
    for f in SFT.iterdir():
        if f.is_file():
            os.symlink(f, dst / f.name)
    new_ids, stats = [], {}
    for f in sorted((SFT / "sft/eng").glob("*.jsonl")):
        b = f.stem; extra = []
        if b in BINS:
            for e in eps:
                ctx, pending = [], []
                for j, s in enumerate(e["steps"]):
                    if s.get("narrate"):
                        pending.append(s["narrate"].strip()); continue
                    ctx.append({"role": "adult", "text": " ".join(pending + [s["ask"].strip()]), "n_utts": 1}); pending = []
                    gold = s["answer"].strip()
                    sid = f"ep:{e['id']}:{b}:{j}"
                    extra.append(json.dumps({"slot_id": sid, "language": "eng", "file": "synthetic/tom_episodes", "corpus": "ToMEpisodes",
                                             "age_months": None, "age_bin": b, "age_source": "synthetic", "target_speaker": "CHI",
                                             "child_uid": f"ep::{e['id']}", "context": list(ctx), "activity": "language_test",
                                             "activity_source": "synthetic", "prompt_role": "adult", "peer_turns": 0, "peer_tokens": 0,
                                             "gold": gold, "gold_n_tokens": len(gold.split()), "gold_n_utts": 1, "gold_utts": [gold],
                                             "n_context_turns": len(ctx), "tom_kind": s.get("kind")}, ensure_ascii=False))
                    new_ids.append(sid)
                    ctx.append({"role": "child", "text": gold, "n_utts": 1})
        lines = f.read_text(encoding="utf-8").splitlines()
        (dst / "sft/eng" / f.name).write_text("\n".join(lines + extra) + "\n", encoding="utf-8")
        stats[b] = len(extra)
    sub = json.loads((OUT / "subset.json").read_text())
    (OUT / a.subset_out).write_text(json.dumps(sub + new_ids))
    print("[ep-build] episode rows per bin", stats, "| subset", len(sub), "->", len(sub) + len(new_ids))


AGE = {"4": "4-year-old", "5-6": "5- or 6-year-old", "7-8": "7- or 8-year-old", "9-10": "9- or 10-year-old"}


def cmd_traces(a):
    """Reasoning-arm data: for every TRAIN episode x requested bin, Gemini writes the child's inner thoughts before each
    answer -- first person, that age's words, at most 40 words, reasoning that leads to the given (correct) answer."""
    from generate import build_backend
    be, _ = build_backend("gemini", temperature=0.7)
    eps = [e for f in a.episodes for e in json.loads((OUT / f).read_text()) if e["split"] == "train"]
    jobs = [(e, b) for e in eps for b in BINS]

    def one(job):
        e, b = job
        lines, qs = [], []
        for j, s in enumerate(e["steps"]):
            if s.get("narrate"):
                lines.append(f"STORY: {s['narrate']}")
            else:
                lines.append(f"Q{j}: {s['ask']}\nANSWER{j}: {s['answer']}"); qs.append(j)
        prompt = (f"A {AGE[b]} is listening to this story and answering the questions.\n\n" + "\n".join(lines) +
                  f"\n\nFor EACH question, write the child's own inner thoughts just before giving that answer: first person, the words "
                  f"and short sentences a {AGE[b]} uses, at most 40 words, reasoning step by step to exactly that answer (who saw what, "
                  "who knows what, who wants what). For a question about the child's own preference, just think about what they like. "
                  "Do not mention being tested, roles or AI. Output JSON only: an object mapping each question number to its thoughts, "
                  'e.g. {"' + str(qs[0]) + '": "..."}.')
        for _ in range(3):
            try:
                txt = be.complete("You write materials for developmental psychology studies.", [{"role": "user", "content": prompt}], 3000)
                d = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
                return {f"{e['id']}|{b}|{j}": str(d.get(str(j), "")).strip() for j in qs}
            except Exception as ex:  # noqa: BLE001
                print(f"[ep-traces] retry {e['id']} {b}: {ex}", flush=True)
        return {}
    res = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for r in ex.map(one, jobs):
            res.update(r)
    (OUT / a.traces_out).write_text(json.dumps(res, ensure_ascii=False))
    import statistics
    print("[ep-traces]", len(res), "empty", sum(not v for v in res.values()), "median words", statistics.median(len(v.split()) for v in res.values() if v))


def cmd_full(a):
    """Full-data variant: the CHILDES rows SFT_9b trained on (per-bin cap 20000, seed 0) + every episode row DUPLICATED
    (x2, so episodes stay ~17% of the corpus) -> data/train_sft_ep2/ + subset_full_ep.json; the episode traces also go to a
    trace corpus that joins the GOLD traces (data/train_sft/rationale/gold_ep/) for the reasoning arm."""
    from sft import load_pairs
    src = ROOT / "data/train_sft_ep"; dst = ROOT / "data/train_sft_ep2"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "sft/eng").mkdir(parents=True)
    os.symlink(SFT / "dev", dst / "dev")
    for f in SFT.iterdir():
        if f.is_file():
            os.symlink(f, dst / f.name)
    ep_ids = []
    for f in sorted((src / "sft/eng").glob("*.jsonl")):
        out = []
        for l in open(f, encoding="utf-8"):
            r = json.loads(l); out.append(l.rstrip("\n"))
            if r.get("corpus") == "ToMEpisodes":
                ep_ids.append(r["slot_id"]); r2 = dict(r, slot_id=r["slot_id"] + ":dup"); out.append(json.dumps(r2, ensure_ascii=False)); ep_ids.append(r2["slot_id"])
        (dst / "sft/eng" / f.name).write_text("\n".join(out) + "\n", encoding="utf-8")
    childes = [r["slot_id"] for r in load_pairs(SFT, "sft", "eng", ["2-3", "4", "5-6", "7-8", "9-10"], 20000, 0)]
    (OUT / "subset_full_ep.json").write_text(json.dumps(childes + ep_ids))
    print("[ep-full] CHILDES", len(childes), "+ episode rows", len(ep_ids))
    tr = OUT / "episode_traces.json"
    if tr.exists():
        T = json.loads(tr.read_text()); gd = SFT / "rationale/gold_ep/eng"
        if gd.parent.exists():
            shutil.rmtree(gd.parent)
        gd.mkdir(parents=True)
        for f in sorted((SFT / "rationale/gold_neutral/eng").glob("*.jsonl")):
            os.symlink(f, gd / f.name)
        rows = []
        for sid in ep_ids:
            _, eid, b, j = sid.replace(":dup", "").split(":")
            rows.append({"slot_id": sid, "trace": T.get(f"{eid}|{b}|{j}", "")})
        (gd / "episodes.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n")
        gold = [json.loads(l)["slot_id"] for f in sorted((SFT / "rationale/gold_neutral/eng").glob("shard*.jsonl")) for l in open(f)
                if (json.loads(l).get("trace") or "").strip()]
        (OUT / "subset_gold_ep.json").write_text(json.dumps(gold + ep_ids))
        print("[ep-full] reasoning-arm slots: GOLD-traced", len(gold), "+ episodes", len(ep_ids))
        print("[ep-full] trace corpus: GOLD shards +", len(rows), "episode traces,", sum(not x["trace"] for x in rows), "empty")


def cmd_tracedir(a):
    """Trace corpus for a reasoning arm on an arbitrary episode corpus: the GOLD CHILDES shards (symlinked) + one trace
    per episode row of --dst's corpus, looked up in every --traces file -> data/train_sft/rationale/<--trace-name>/eng/."""
    T = {}
    for f in a.traces:
        T.update(json.loads((OUT / f).read_text()))
    gd = SFT / "rationale" / a.trace_name / "eng"
    if gd.parent.exists():
        shutil.rmtree(gd.parent)
    gd.mkdir(parents=True)
    for f in sorted((SFT / "rationale/gold_neutral/eng").glob("*.jsonl")):
        os.symlink(f, gd / f.name)
    rows = []
    for f in sorted((ROOT / a.dst / "sft/eng").glob("*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("corpus") == "ToMEpisodes":
                _, eid, b, j = r["slot_id"].replace(":dup", "").split(":")
                rows.append({"slot_id": r["slot_id"], "trace": T.get(f"{eid}|{b}|{j}", "")})
    (gd / "episodes.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n")
    print("[ep-tracedir]", gd, "episode traces", len(rows), "empty", sum(not x["trace"] for x in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["write", "build", "traces", "full", "tracedir"])
    ap.add_argument("--n", type=int, default=450)
    ap.add_argument("--set", choices=["base", "cov"], default="base", help="write: the A1/A2 construct list or the coverage list")
    ap.add_argument("--episodes", nargs="+", default=["episodes.json"], help="build: episode files under data/steer/kl")
    ap.add_argument("--dst", default="data/train_sft_ep", help="build: output corpus dir")
    ap.add_argument("--subset-out", default="subset_ep.json", help="build: slot list written under data/steer/kl")
    ap.add_argument("--traces-out", default="episode_traces.json", help="traces: output file under data/steer/kl")
    ap.add_argument("--traces", nargs="+", default=["episode_traces.json"], help="tracedir: trace files under data/steer/kl")
    ap.add_argument("--trace-name", default="gold_ep3", help="tracedir: rationale dir name")
    a = ap.parse_args()
    {"write": cmd_write, "build": cmd_build, "traces": cmd_traces, "full": cmd_full, "tracedir": cmd_tracedir}[a.cmd](a)


if __name__ == "__main__":
    main()
