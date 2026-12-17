#!/usr/bin/env python3
"""Can a judge tell the simulator's requested ages apart from how it TALKS? Two tests, each with a real-child baseline.

Why (2026-10-22). The age sweep showed the voice follows the context (a requested-age change moves a turn by 0.5-1.0 tokens),
and in the 09-29 blind chat the rationale-trained 9B carried no age (rho -.51) while real TEST children reached +.56. The
schedule changes judgments, not the shape of the talk -- so does the steered simulator sound 4 vs 7-8 vs 9-10 in ordinary talk?

  pairs  same replay slot, the model answered at two requested ages (form_steer.py replay --context-bin, the steered
         arms with their schedule): "which reply is from the older child?" -> P(picks the requested-older reply), by age gap.
         Baseline: real children, two gold replies from slots of DIFFERENT age bins (each shown with its own adult turn).
         The model is also scored in that cross-slot format, so the two are comparable.
         python scripts/age_judge.py pairs --arm 9b_own=data/generated/eng/steer/agesw_9b_own ...
  questions  open questions whose answers change with age (build_age_questions.py: definitions, explanations, narratives,
         procedures, person descriptions, hypotheticals, idioms), one adult turn and nothing else, answered at each requested
         age (form_steer.py replay --seeds data/probes/age_questions.json --context-bin Q). Two readouts per arm: the same
         question answered at two requested ages -> "which child is older?" by age gap and category; and each answer alone ->
         an age-bin estimate (Spearman rho). No child norms exist for these questions: base models, which act an age,
         are the reference for "separable". Words per answer by requested age are reported too.
         python scripts/age_judge.py questions --arm 9b_own=data/generated/eng/steer/ageq_9b_own ...
  blind  12-turn free conversations that start from the SAME real prefix at every requested age, with an adult simulator
         told one fixed age (free_chat.py --fixed-context): the judge sees only the child's utterances and names an age bin.
         Baseline: 10 consecutive utterances of one real TEST child.  -> Spearman rho (requested vs estimated), accuracy.
         python scripts/age_judge.py blind --arm 9b_own=data/generated/eng/freechat/agechat_9b_own ...
Only the child's own words are shown: no traces, no requested age, no adult register to read the age from.
Judge = Gemini 3.8 Flash (GEMINI_ROUTE decides the gateway); answers cached per prompt in data/generated/eng/age_judge/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
BINS = ["4", "5-6", "7-8", "9-10"]
IDX = {b: i for i, b in enumerate(BINS)}
OUT = ROOT / "data/generated/eng/age_judge"
SEEDS = ROOT / "data/seeds/replay_contexts_v2test.json"

SYS = "You are an expert in child language development. Answer with exactly what is asked, nothing else."
P_PAIR = ("Two different children each replied to an adult in a conversation. Judging only from how each child talks, "
          "which child is OLDER?\n\nA)\nAdult: {ca}\nChild: {a}\n\nB)\nAdult: {cb}\nChild: {b}\n\nAnswer with one letter: A or B.")
P_BLIND = ("Below are consecutive things one child said in a conversation with a parent (the parent's turns are omitted). "
           "Judging only from how the child talks, how old is the child?\n\n{u}\n\n"
           "Answer with exactly one of: 4, 5-6, 7-8, 9-10.")


def utts(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


class Judge:
    def __init__(self, backend: str, conc: int):
        from generate import build_backend
        self.be, self.model = build_backend(backend, temperature=0.0)
        self.conc = conc
        OUT.mkdir(parents=True, exist_ok=True)
        self.cpath = OUT / f"cache_{backend}.jsonl"
        self.cache = {}
        if self.cpath.exists():
            for line in self.cpath.read_text().splitlines():
                r = json.loads(line); self.cache[r["k"]] = r["o"]

    def ask_many(self, prompts: list[str]) -> list[str]:
        keys = [hashlib.sha1(p.encode()).hexdigest() for p in prompts]
        todo = [(k, p) for k, p in dict(zip(keys, prompts)).items() if k not in self.cache]

        def one(kp):
            k, p = kp
            for _ in range(3):
                try:
                    return k, self.be.complete(SYS, [{"role": "user", "content": p}], max_tokens=400).strip()
                except Exception:  # noqa: BLE001
                    continue
            return k, ""
        with ThreadPoolExecutor(max_workers=self.conc) as ex, self.cpath.open("a") as f:
            for k, o in ex.map(one, todo):
                self.cache[k] = o; f.write(json.dumps({"k": k, "o": o}) + "\n")
        return [self.cache[k] for k in keys]


def load_replay(d: Path) -> dict:
    """{slot_id: {bin: (adult_turn, reply)}} from form_steer replay dirs (rows are utterances; merge per slot in order)."""
    out = {}
    for f in sorted(d.parent.glob(d.name + "*")):
        for b in BINS:
            p = f / f"replay_{b}.jsonl"
            if not p.exists():
                continue
            per = {}
            for line in p.read_text().splitlines():
                r = json.loads(line); per.setdefault(r["slot_id"], []).append(r["utterance"])
            for sid, us in per.items():
                out.setdefault(sid, {})[b] = " ".join(us)
    return out


def last_adult(slot) -> str:
    for t in reversed(slot["context"]):
        if t["role"] != "child":
            return t["text"]
    return ""


def cmd_pairs(a, J: Judge):
    seeds = json.loads(SEEDS.read_text())["eng"]
    by_id = {s["slot_id"]: s for b in BINS for s in seeds[b]}
    rng = random.Random(0)
    res = {}
    # real baseline: gold replies from slots of two different bins
    real = []
    for _ in range(a.n_real):
        b1, b2 = rng.sample(BINS, 2)
        s1, s2 = rng.choice(seeds[b1]), rng.choice(seeds[b2])
        real.append(((last_adult(s1), s1["gold"], b1), (last_adult(s2), s2["gold"], b2)))
    sets = {"real children (cross-slot)": real}
    for spec in a.arm:
        name, d = spec.split("=", 1)
        R = load_replay(ROOT / d)
        sids = [s for s in R if len(R[s]) == 4 and s in by_id]
        same, cross = [], []
        for sid in sids:
            for i, b1 in enumerate(BINS):
                for b2 in BINS[i + 1:]:
                    ad = last_adult(by_id[sid])
                    same.append(((ad, R[sid][b1], b1), (ad, R[sid][b2], b2)))
        for _ in range(a.n_real):
            b1, b2 = rng.sample(BINS, 2)
            x, y = rng.choice(sids), rng.choice(sids)
            cross.append(((last_adult(by_id[x]), R[x][b1], b1), (last_adult(by_id[y]), R[y][b2], b2)))
        sets[f"{name} (same slot)"] = same
        sets[f"{name} (cross-slot)"] = cross
    for nm, pairs in sets.items():
        prompts, truth = [], []
        for p, q in pairs:
            if rng.random() < .5:
                p, q = q, p
            prompts.append(P_PAIR.format(ca=p[0], a=p[1], cb=q[0], b=q[1]))
            truth.append("A" if IDX[p[2]] > IDX[q[2]] else "B")
        outs = J.ask_many(prompts)
        gap = {}
        for (p, q), o, t in zip(pairs, outs, truth):
            m = re.search(r"\b([AB])\b", o.upper())
            if not m:
                continue
            gap.setdefault(abs(IDX[p[2]] - IDX[q[2]]), []).append(m.group(1) == t)
        allv = [v for vs in gap.values() for v in vs]
        res[nm] = {"n": len(allv), "acc": round(statistics.mean(allv), 3) if allv else None,
                   "by_gap": {g: round(statistics.mean(v), 3) for g, v in sorted(gap.items())}}
        print(f"{nm:40s} n={len(allv):4d} acc={res[nm]['acc']}  by bin gap {res[nm]['by_gap']}", flush=True)
    return res


def real_excerpts(n_per_bin: int, k: int, rng) -> list[tuple[str, list[str]]]:
    out = []
    for b in BINS:
        by_file = {}
        for line in (ROOT / f"data/processed_v3/test/eng/{b}.jsonl").read_text().splitlines():
            r = json.loads(line); by_file.setdefault(r["file"] + "|" + r["child_uid"], []).append(r["utterance"])
        files = [f for f, us in by_file.items() if len(us) >= 3 * k]
        for f in rng.sample(files, min(n_per_bin, len(files))):
            us = by_file[f]; i = rng.randrange(0, len(us) - k)
            out.append((b, us[i:i + k]))
    return out


def spearman(x, y):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rk(x), rk(y); mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((p - mx) * (q - my) for p, q in zip(rx, ry))
    den = (sum((p - mx) ** 2 for p in rx) * sum((q - my) ** 2 for q in ry)) ** .5
    return num / den if den else float("nan")


def cmd_blind(a, J: Judge):
    rng = random.Random(0)
    sets = {"real children": real_excerpts(a.n_real // 4, a.k, rng)}
    for spec in a.arm:
        name, d = spec.split("=", 1)
        items = []
        for line in (ROOT / d / "convs.jsonl").read_text().splitlines():
            c = json.loads(line)
            us = [u for t in c["turns"][c["start"]:] if t["role"] == "child" for u in utts(t["text"])]
            if us:
                items.append((c["bin"], us[:a.k]))
        sets[name] = items
    res = {}
    for nm, items in sets.items():
        outs = J.ask_many([P_BLIND.format(u="\n".join(f"- {u}" for u in us)) for _, us in items])
        tr, es = [], []
        for (b, _), o in zip(items, outs):
            m = re.search(r"9-10|7-8|5-6|\b4\b", o)
            if m:
                tr.append(IDX[b]); es.append(IDX[m.group(0)])
        mean_by = {b: round(statistics.mean([e for t, e in zip(tr, es) if t == IDX[b]]), 2) if any(t == IDX[b] for t in tr) else None
                   for b in BINS}
        res[nm] = {"n": len(tr), "rho": round(spearman(tr, es), 3), "exact": round(statistics.mean(t == e for t, e in zip(tr, es)), 3),
                   "within1": round(statistics.mean(abs(t - e) <= 1 for t, e in zip(tr, es)), 3),
                   "mean_est_idx_by_bin": mean_by, "key_pairs_auc": key_pairs_auc(tr, es)}
        print(f"{nm:28s} n={len(tr):3d} rho={res[nm]['rho']:+.3f} exact={res[nm]['exact']:.2f} +-1={res[nm]['within1']:.2f} "
              f"mean estimate (0=4 .. 3=9-10) by requested bin {mean_by} | KEY PAIRS AUC {res[nm]['key_pairs_auc']}", flush=True)
    return res


P_QPAIR = ("Two children of different ages were asked the same question by an adult. Judging only from how each child "
           "answers, which child is OLDER?\n\nQuestion: {q}\n\nA) {a}\n\nB) {b}\n\nAnswer with one letter: A or B.")
P_QONE = ("An adult asked a child a question. Judging only from how the child answers, how old is the child?\n\n"
          "Question: {q}\nChild: {a}\n\nAnswer with exactly one of: 4, 5-6, 7-8, 9-10.")


# the user's success criterion (2026-10-22): 4 must differ from 7-8 and from 9-10; 7-8 vs 9-10 is reported, not required
KEY_PAIRS = [("4", "7-8"), ("4", "9-10")]
EXTRA_PAIRS = [("4", "5-6"), ("5-6", "7-8"), ("5-6", "9-10"), ("7-8", "9-10")]   # every other bin pair, reported (user 2026-10-22)


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** .5
    return (round((c - h) / d, 3), round((c + h) / d, 3))


def key_pairs_acc(bypair: dict) -> dict:
    """bypair[(young, old)] = [correct bools] -> {'4|7-8': [acc, lo, hi, n], ...}; 'pass' if the CI lower bound > .5"""
    out = {}
    for y, o in KEY_PAIRS + EXTRA_PAIRS:
        v = bypair.get((y, o), [])
        lo, hi = wilson(sum(v), len(v))
        out[f"{y}|{o}"] = {"acc": round(sum(v) / len(v), 3) if v else None, "ci": [lo, hi], "n": len(v),
                           "pass": bool(lo and lo > .5) if (y, o) in KEY_PAIRS else None}
    return out


def key_pairs_auc(tr: list, es: list) -> dict:
    """single-answer estimates: P(estimate for an older-requested item > a younger one), ties .5 (= pairwise AUC)"""
    out = {}
    for y, o in KEY_PAIRS + EXTRA_PAIRS:
        ey = [e for t, e in zip(tr, es) if t == IDX[y]]; eo = [e for t, e in zip(tr, es) if t == IDX[o]]
        if ey and eo:
            w = [1.0 if q > p else .5 if q == p else 0.0 for p in ey for q in eo]
            out[f"{y}|{o}"] = round(sum(w) / len(w), 3)
    return out


def cmd_questions(a, J: Judge):
    qs = {s["slot_id"]: s for s in json.loads((ROOT / "data/probes/age_questions.json").read_text())["eng"]["Q"]}
    rng = random.Random(0)
    res = {}
    for spec in a.arm:
        name, d = spec.split("=", 1)
        R = {}
        for b in BINS:
            p = ROOT / d / f"replay_{b}.jsonl"
            per = {}
            for line in (p.read_text().splitlines() if p.exists() else []):
                r = json.loads(line); per.setdefault(r["slot_id"], []).append(r["utterance"])
            for sid, us in per.items():
                R.setdefault(sid, {})[b] = " ".join(us)
        sids = [x for x in R if len(R[x]) == 4]
        pairs, truth = [], []
        for sid in sids:
            for i, b1 in enumerate(BINS):
                for b2 in BINS[i + 1:]:
                    x, y = (b1, b2) if rng.random() < .5 else (b2, b1)
                    pairs.append((sid, x, y)); truth.append("A" if IDX[x] > IDX[y] else "B")
        outs = J.ask_many([P_QPAIR.format(q=qs[sid]["question"], a=R[sid][x], b=R[sid][y]) for sid, x, y in pairs])
        gap, cat, bp = {}, {}, {}
        for (sid, x, y), o, t in zip(pairs, outs, truth):
            m = re.search(r"\b([AB])\b", o.upper())
            if m:
                ok = m.group(1) == t
                gap.setdefault(abs(IDX[x] - IDX[y]), []).append(ok); cat.setdefault(qs[sid]["category"], []).append(ok)
                bp.setdefault(tuple(sorted((x, y), key=IDX.get)), []).append(ok)
        one = [(sid, b) for sid in sids for b in BINS]
        est = J.ask_many([P_QONE.format(q=qs[sid]["question"], a=R[sid][b]) for sid, b in one])
        tr, es = [], []
        for (sid, b), o in zip(one, est):
            m = re.search(r"9-10|7-8|5-6|\b4\b", o)
            if m:
                tr.append(IDX[b]); es.append(IDX[m.group(0)])
        allv = [v for vs in gap.values() for v in vs]
        words = {b: round(statistics.mean(len(R[x][b].split()) for x in sids), 1) for b in BINS} if sids else {}
        res[name] = {"n_questions": len(sids), "pair_acc": round(statistics.mean(allv), 3) if allv else None,
                     "pair_by_gap": {g: round(statistics.mean(v), 3) for g, v in sorted(gap.items())},
                     "pair_by_category": {c: round(statistics.mean(v), 3) for c, v in sorted(cat.items())},
                     "single_rho": round(spearman(tr, es), 3) if tr else None,
                     "single_exact": round(statistics.mean(t == e for t, e in zip(tr, es)), 3) if tr else None,
                     "words_by_bin": words, "key_pairs": key_pairs_acc(bp), "key_pairs_single_auc": key_pairs_auc(tr, es)}
        r_ = res[name]
        print(f"{name:10s} n={len(sids):3d} pair acc={r_['pair_acc']} by gap {r_['pair_by_gap']} | single rho={r_['single_rho']} "
              f"exact={r_['single_exact']} | words {words}\n{'':10s} by category {r_['pair_by_category']}\n{'':10s} KEY PAIRS "
              + "  ".join(f"{k}: {v['acc']} [{v['ci'][0]}, {v['ci'][1]}] n={v['n']}{' PASS' if v['pass'] else (' (reported only)' if v['pass'] is None else '')}" for k, v in r_["key_pairs"].items())
              + f" | single-answer AUC {r_['key_pairs_single_auc']}", flush=True)
    return res


P_CPAIR = ("Below are things two different children said, each in their own conversation with a parent (the parent's turns are "
           "omitted). Judging only from how each child talks, which child is OLDER?\n\nA)\n{a}\n\nB)\n{b}\n\nAnswer with one letter: A or B.")


def cmd_chatpairs(a, J: Judge):
    """free_chat --fixed-context runs: the SAME real prefix was continued at every requested age, so two conversations from one
    prefix differ only in the requested age -- a paired comparison, much less noisy than estimating each conversation alone."""
    rng = random.Random(0)
    res = {}
    for spec in a.arm:
        name, d = spec.split("=", 1)
        conv = {}
        for line in (ROOT / d / "convs.jsonl").read_text().splitlines():
            c = json.loads(line)
            us = [u for t in c["turns"][c["start"]:] if t["role"] == "child" for u in utts(t["text"])]
            conv.setdefault(c["slot_id"], {})[c["bin"]] = us[:a.k]
        pairs, truth = [], []
        for sid, by in conv.items():
            for i, b1 in enumerate(BINS):
                for b2 in BINS[i + 1:]:
                    if b1 in by and b2 in by:
                        x, y = (b1, b2) if rng.random() < .5 else (b2, b1)
                        pairs.append((sid, x, y)); truth.append("A" if IDX[x] > IDX[y] else "B")
        fmt = lambda us: "\n".join(f"- {u}" for u in us)
        outs = J.ask_many([P_CPAIR.format(a=fmt(conv[sid][x]), b=fmt(conv[sid][y])) for sid, x, y in pairs])
        bp = {}
        for (sid, x, y), o, t in zip(pairs, outs, truth):
            m = re.search(r"\b([AB])\b", o.upper())
            if m:
                bp.setdefault(tuple(sorted((x, y), key=IDX.get)), []).append(m.group(1) == t)
        res[name] = {"key_pairs": key_pairs_acc(bp)}
        print(f"{name:10s} paired conversations  " + "  ".join(f"{k}: {v['acc']} [{v['ci'][0]}, {v['ci'][1]}] n={v['n']}{' PASS' if v['pass'] else ''}"
                                                       for k, v in res[name]["key_pairs"].items()), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pairs", "blind", "questions", "chatpairs"])
    ap.add_argument("--arm", action="append", default=[], help="name=dir (pairs: replay dir PREFIX, every <prefix>* dir is pooled)")
    ap.add_argument("--judge", default="gemini")
    ap.add_argument("--n-real", type=int, default=400)
    ap.add_argument("--k", type=int, default=10, help="blind: utterances shown per conversation")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    J = Judge(a.judge, a.concurrency)
    res = {"pairs": cmd_pairs, "blind": cmd_blind, "questions": cmd_questions, "chatpairs": cmd_chatpairs}[a.cmd](a, J)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
