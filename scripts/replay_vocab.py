"""VOCABULARY LEVEL on the paired replay slots -- the lexical axis the length columns do not see.

Every model turn is paired with the real child's turn in the same TEST slot (grouped as replay_score.pair_slots).
Three families of measures, all computed the same way on both sides of the pair:

  AoA       Kuperman (2012) age of acquisition over CONTENT tokens (NOUN/VERB/ADJ/ADV, spaCy POS on the
            turn; lemma lookup, word form as fallback). aoa = mean years; aoa>8 = share of content tokens
            acquired after age 8 (an adult-vocabulary leak). Per token, so turn length does not move it.
  RARE      share of content tokens that real children rarely say: frequency < RARE_PM per million in the
            TRAIN-side child speech of bins 4..9-10 (data/processed_v3/train -- corpus-disjoint from the TEST
            slots, so the yardstick is not fitted to the evaluation set). Word forms, lower-cased.
  DIVERSITY types in a fixed random sample of N_TOK pooled tokens per (arm, bin) (rarefaction: the only
            fair type count when arms produce different amounts of text) + MATTR (window 25).

And the AGE question: does the vocabulary get older with the requested age the way the children's does?
For each measure, (9-10) - (4) for the arm next to the same difference for the gold, with a slot bootstrap CI.

  python scripts/replay_vocab.py --arm "unsteered=data/generated/eng/steer/q27_27b_at4nokl_hf" ... \
      --json-out data/generated/eng/paper/replay_vocab.json --md-out data/generated/eng/paper/replay_vocab.md

The table scripts use its core-vocabulary helpers (child_core, core_profile); the paper's core-vocabulary rho comes
from there.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compute_norms import load_aoa  # noqa: E402
from replay_score import slot_key  # noqa: E402

BINS = ["4", "5-6", "7-8", "9-10"]
CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}
RARE_PM = 10.0
N_TOK, MATTR_W, BOOT = 1000, 25, 1000
GOLD_DIR = "data/generated/eng/positive_control/replay_contexts_v2test_all"


def child_freq() -> tuple[Counter, int]:
    c, n = Counter(), 0
    for b in BINS:
        for line in (ROOT / f"data/processed_v3/train/eng/{b}.jsonl").open(encoding="utf-8"):
            toks = [t.lower() for t in json.loads(line)["tokens"]]
            c.update(toks)
            n += len(toks)
    return c, n


CORE_N = 100


def norm_tok(t: str) -> str:
    t = t.lower().replace("\u2019", "'").strip(".,!?;:\"()[]")
    return t if t and any(ch.isalpha() for ch in t) else ""


def child_core(bins: list[str] = BINS) -> dict[str, list[str]]:
    """The CORE_N most frequent word forms in TRAIN-side child speech, per bin (all words, not only content)."""
    core = {}
    for b in bins:
        c = Counter()
        for line in (ROOT / f"data/processed_v3/train/eng/{b}.jsonl").open(encoding="utf-8"):
            c.update(w for w in map(norm_tok, json.loads(line)["tokens"]) if w and w not in ("xxx", "yyy", "www"))
        core[b] = [w for w, _ in c.most_common(CORE_N)]
    return core


def spearman(x: list[float], y: list[float]) -> float | None:
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    if len(x) < 3:
        return None
    rx, ry = rank(x), rank(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def core_profile(pairs: list[dict], core: list[str], rng: random.Random | None) -> dict:
    """How the arm uses the children's core vocabulary, next to the real child in the same slots."""
    cs = set(core)
    gen = [[w for w in map(norm_tok, p["gen"]) if w] for p in pairs]
    gold = [[w for w in map(norm_tok, p["gold"]) if w] for p in pairs]

    def share(tl):
        n = sum(map(len, tl))
        return sum(w in cs for t in tl for w in t) / n if n else None

    def rates(tl):
        c, n = Counter(w for t in tl for w in t), sum(map(len, tl))
        return {w: 1000 * c[w] / n for w in core} if n else None, c

    idx = list(range(len(pairs)))
    boots = sorted((share([gen[i] for i in ii]) or 0) - (share([gold[i] for i in ii]) or 0)
                   for ii in (rng.choices(idx, k=len(idx)) for _ in range(BOOT))) if rng else [float("nan")] * BOOT
    rg, cg = rates(gen)
    ro, co = rates(gold)
    diff = sorted(((rg[w] - ro[w], w) for w in core), key=lambda x: x[0])
    return {"share": {"gen": round(share(gen), 4), "gold": round(share(gold), 4),
                      "delta_ci": [round(boots[int(0.025 * BOOT)], 4), round(boots[int(0.975 * BOOT)], 4)]},
            "rho_vs_child": spearman([rg[w] for w in core], [ro[w] for w in core]),
            "under": [(w, round(rg[w], 1), round(ro[w], 1)) for d, w in diff[:6]],
            "over": [(w, round(rg[w], 1), round(ro[w], 1)) for d, w in diff[::-1][:6]]}


def load_pairs(d: Path, b: str) -> list[dict]:
    f = d / f"replay_{b}.jsonl"
    if not f.exists():
        return []
    return pairs_from_rows([json.loads(l) for l in f.open(encoding="utf-8")])


def pairs_from_rows(rows: list[dict]) -> list[dict]:
    by = {}  # same grouping as replay_score.pair_slots (rows are sentence-split at save time), raw tokens kept
    for r in rows:
        k = slot_key(r)
        e = by.setdefault(k, {"gen": [], "gold": r["gold"].split()})
        e["gen"] += r["tokens"]
    return [v for _, v in sorted(by.items())]


class Scorer:
    def __init__(self, aoa: dict, freq: Counter, n_tok: int):
        import spacy
        self.nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        self.aoa, self.freq, self.n = aoa, freq, n_tok

    def turns(self, token_lists: list[list[str]]) -> list[dict]:
        out = []
        for doc in self.nlp.pipe((" ".join(t) for t in token_lists), batch_size=256):
            ages, rare, n_c = [], 0, 0
            for t in doc:
                if t.pos_ not in CONTENT_POS or not t.is_alpha:
                    continue
                w, lem = t.text.lower(), t.lemma_.lower()
                n_c += 1
                a = self.aoa.get(lem, self.aoa.get(w))
                if a is not None:
                    ages.append(a)
                if self.freq.get(w, 0) * 1e6 / self.n < RARE_PM:
                    rare += 1
            out.append({"aoa": statistics.fmean(ages) if ages else None,
                        "aoa8": (sum(a > 8 for a in ages) / len(ages)) if ages else None,
                        "rare": (rare / n_c) if n_c else None, "n_c": n_c})
        return out


def mattr(toks: list[str], w: int = MATTR_W) -> float | None:
    if len(toks) < w:
        return None
    return statistics.fmean(len(set(toks[i:i + w])) / w for i in range(0, len(toks) - w + 1))


def rarefied_types(turns: list[list[str]], rng: random.Random) -> float | None:
    pool = [t.lower() for tt in turns for t in tt]
    if len(pool) < N_TOK:
        return None
    return statistics.fmean(len(set(rng.sample(pool, N_TOK))) for _ in range(20))


def boot_ci(xs: list[float], rng: random.Random) -> tuple[float, float]:
    if len(xs) < 5:
        return (float("nan"), float("nan"))
    ms = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(BOOT))
    return ms[int(0.025 * BOOT)], ms[int(0.975 * BOOT)]


def arm_report(label: str, d: Path, sc: Scorer, core: dict | None = None) -> dict | None:
    rng = random.Random(0)
    rep = {"arm": label, "dir": str(d), "bins": {}}
    per_bin_vals = {}
    for b in BINS:
        pairs = load_pairs(d, b)
        if not pairs:
            continue
        g = sc.turns([p["gen"] for p in pairs])
        o = sc.turns([p["gold"] for p in pairs])
        rb = {"n_slots": len(pairs)}
        for m in ("aoa", "aoa8", "rare"):
            dd = [x[m] - y[m] for x, y in zip(g, o) if x[m] is not None and y[m] is not None]
            gv = [x[m] for x in g if x[m] is not None]
            ov = [y[m] for y in o if y[m] is not None]
            lo, hi = boot_ci(dd, rng)
            rb[m] = {"gen": round(statistics.fmean(gv), 4) if gv else None,
                     "gold": round(statistics.fmean(ov), 4) if ov else None,
                     "delta": round(statistics.fmean(dd), 4) if dd else None, "ci": [round(lo, 4), round(hi, 4)],
                     "n_paired": len(dd)}
            per_bin_vals[(b, m)] = gv
        rb["content_per_turn"] = {"gen": round(statistics.fmean(x["n_c"] for x in g), 3),
                                  "gold": round(statistics.fmean(y["n_c"] for y in o), 3)}
        rb["types@%d" % N_TOK] = {"gen": rarefied_types([p["gen"] for p in pairs], rng),
                                 "gold": rarefied_types([p["gold"] for p in pairs], rng)}
        rb["mattr"] = {"gen": mattr([t.lower() for p in pairs for t in p["gen"]]),
                       "gold": mattr([t.lower() for p in pairs for t in p["gold"]])}
        if core:
            rb["core"] = core_profile(pairs, core[b], rng)
        rep["bins"][b] = rb
    if not rep["bins"]:
        return None
    # age step 4 -> 9-10 of the ARM's own level, with a bootstrap CI over its turns
    rep["age_step"] = {}
    for m in ("aoa", "aoa8", "rare"):
        a, z = per_bin_vals.get(("4", m)), per_bin_vals.get(("9-10", m))
        if a and z:
            diffs = sorted(statistics.fmean(rng.choices(z, k=len(z))) - statistics.fmean(rng.choices(a, k=len(a)))
                           for _ in range(BOOT))
            rep["age_step"][m] = {"step": round(statistics.fmean(z) - statistics.fmean(a), 4),
                                  "ci": [round(diffs[int(0.025 * BOOT)], 4), round(diffs[int(0.975 * BOOT)], 4)]}
    return rep


def fmt(v, nd=2):
    return "--" if v is None else f"{v:+.{nd}f}" if isinstance(v, float) and nd < 0 else f"{v:.{nd}f}"


def render(reps: list[dict]) -> str:
    L = ["# Replay vocabulary level -- paired with the real child in the same TEST slot", "",
         f"Content tokens = NOUN/VERB/ADJ/ADV. **AoA** = Kuperman mean (years). **AoA>8** = share acquired after 8. "
         f"**rare** = share of content tokens under {RARE_PM:g} per million in TRAIN-side child speech (bins 4-9-10, "
         f"corpus-disjoint from these slots). **types@{N_TOK}** = distinct words in {N_TOK} pooled tokens (rarefied). "
         "Cells = model / real child; Δ = paired mean (model - child) [95% slot-bootstrap CI].", ""]
    for m, name, nd in (("aoa", "AoA (years)", 2), ("aoa8", "AoA>8 share", 3), ("rare", "rare-word share", 3)):
        L += [f"## {name}", "", "| arm | " + " | ".join(BINS) + " | 9-10 − 4 (arm) | 9-10 − 4 (child) |",
              "|---|" + "---|" * (len(BINS) + 2)]
        gold = next((r for r in reps if r["arm"].startswith("real child")), None)
        for r in reps:
            cells = []
            for b in BINS:
                x = r["bins"].get(b, {}).get(m)
                if not x or x["gen"] is None:
                    cells.append("--")
                    continue
                if r is gold:
                    cells.append(f"{x['gen']:.{nd}f}")
                else:
                    cells.append(f"{x['gen']:.{nd}f} (Δ {x['delta']:+.{nd}f} [{x['ci'][0]:+.{nd}f}, {x['ci'][1]:+.{nd}f}])")
            s = r.get("age_step", {}).get(m)
            gs = gold.get("age_step", {}).get(m) if gold else None
            cells.append(f"{s['step']:+.{nd}f} [{s['ci'][0]:+.{nd}f}, {s['ci'][1]:+.{nd}f}]" if s else "--")
            cells.append(f"{gs['step']:+.{nd}f}" if gs else "--")
            L.append(f"| {r['arm']} | " + " | ".join(cells) + " |")
        L.append("")
    L += [f"## Lexical diversity (types in {N_TOK} pooled tokens, model / child) and content words per turn", "",
          "| arm | " + " | ".join(f"{b} types" for b in BINS) + " | " + " | ".join(f"{b} content/turn" for b in BINS) + " |",
          "|---|" + "---|" * (2 * len(BINS))]
    for r in reps:
        t = []
        for b in BINS:
            x = r["bins"].get(b, {}).get(f"types@{N_TOK}")
            t.append("--" if not x or x["gen"] is None else f"{x['gen']:.0f} / {x['gold']:.0f}" if x["gold"] else f"{x['gen']:.0f}")
        c = []
        for b in BINS:
            x = r["bins"].get(b, {}).get("content_per_turn")
            c.append("--" if not x else f"{x['gen']:.2f} / {x['gold']:.2f}")
        L.append(f"| {r['arm']} | " + " | ".join(t + c) + " |")
    L += ["", f"## Children's core vocabulary (the {CORE_N} most frequent words in TRAIN-side child speech, per bin)", "",
          "**share** = fraction of all tokens that are core words (model / real child in the same slots; Δ CI = slot "
          "bootstrap). **ρ** = rank correlation between the model's and the real child's per-word rates over the "
          f"{CORE_N} core words (1 = same usage profile). Under/over = largest per-1000-token rate gaps (model vs child).", "",
          "| arm | bin | share (model / child) | Δ 95% CI | ρ | most UNDER-used (model/child per 1k) | most OVER-used |",
          "|---|---|---|---|---|---|---|"]
    for r in reps:
        for b in BINS:
            x = r["bins"].get(b, {}).get("core")
            if not x:
                continue
            sh = x["share"]
            rho = "--" if x["rho_vs_child"] is None else f"{x['rho_vs_child']:.2f}"
            un = ", ".join(f"{w} {g:.0f}/{o:.0f}" for w, g, o in x["under"][:5])
            ov = ", ".join(f"{w} {g:.0f}/{o:.0f}" for w, g, o in x["over"][:5])
            L.append(f"| {r['arm']} | {b} | {sh['gen']:.3f} / {sh['gold']:.3f} | [{sh['delta_ci'][0]:+.3f}, "
                     f"{sh['delta_ci'][1]:+.3f}] | {rho} | {un} | {ov} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], help="LABEL=DIR")
    ap.add_argument("--aoa", default=str(ROOT / "data/lexicon/AoA_Kuperman.csv"))
    ap.add_argument("--json-out")
    ap.add_argument("--md-out")
    a = ap.parse_args()
    arms = [("real child (gold)", GOLD_DIR)] + [tuple(s.split("=", 1)) for s in a.arm]
    freq, n = child_freq()
    sc = Scorer(load_aoa(Path(a.aoa)), freq, n)
    core = child_core()
    reps = []
    for label, d in arms:
        r = arm_report(label, ROOT / d, sc, core)
        if r is None:
            print(f"[skip] {label}: no replay files in {d}")
            continue
        reps.append(r)
        b4, b9 = r["bins"].get("4", {}), r["bins"].get("9-10", {})
        print(f"[{label}] aoa 4 {b4.get('aoa', {}).get('gen')} 9-10 {b9.get('aoa', {}).get('gen')} | "
              f"rare 4 {b4.get('rare', {}).get('gen')} 9-10 {b9.get('rare', {}).get('gen')}", flush=True)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(reps, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.md_out:
        Path(a.md_out).write_text(render(reps), encoding="utf-8")
    print("->", a.md_out or a.json_out or "(stdout only)")


if __name__ == "__main__":
    main()
