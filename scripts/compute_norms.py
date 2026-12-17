#!/usr/bin/env python3
"""Compute per-bin developmental norms from extracted child utterances.

Reads data/processed/{lang}/{bin}.jsonl (output of extract_childes.py) and
produces a quantitative developmental profile per age bin — the "measuring
stick" against which generated child dialogue is scored. The design goal is
*age discrimination*: a 5-year-old and a 12-year-old must come out clearly
different on these metrics.

Outputs (per language):
  data/processed/norms/{lang}.json        machine-readable list of per-bin profiles
  data/processed/norms/{lang}_report.md   human-readable side-by-side comparison

All metrics here are self-contained (no external lexica / parsers). Lexical
sophistication via age-of-acquisition norms (Kuperman) and syntactic tree
depth via spaCy are deliberately left as opt-in Tier-2 extensions; see
--aoa for the AoA hook.

Usage:
  python scripts/compute_norms.py                       # all languages found
  python scripts/compute_norms.py --languages eng
  python scripts/compute_norms.py --aoa data/lexicon/AoA_Kuperman.csv
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

# Age bins in developmental order — keep in sync with extract_childes.py.
BIN_ORDER = ["2-3", "4", "5-6", "7-8", "9-10", "11-12"]

# Minimal English closed-class / function-word set (no nltk-data download).
FUNCTION_WORDS = {
    # pronouns
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "mine", "yours", "this", "that",
    "these", "those", "who", "whom", "whose", "which", "what",
    # determiners / quantifiers
    "a", "an", "the", "some", "any", "no", "every", "each", "all", "both", "few",
    "many", "much", "more", "most", "another", "other",
    # prepositions
    "of", "in", "on", "at", "by", "for", "with", "about", "from", "to", "into",
    "over", "under", "up", "down", "out", "off", "as",
    # conjunctions
    "and", "or", "but", "so", "if", "because", "while", "when", "where", "than",
    "though", "although", "since", "until", "unless", "whereas",
    # auxiliaries / copula / negation
    "am", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "have", "has", "had", "will", "would", "can", "could", "shall", "should",
    "may", "might", "must", "not", "n't",
}

# Subordinating conjunctions — proxy for syntactic embedding / complexity.
SUBORDINATORS = {
    "because", "if", "when", "while", "although", "though", "since", "after",
    "before", "until", "unless", "whereas", "as", "so",
}

# Utterance-initial wh-words — proxy for question formation.
WH_WORDS = {"what", "where", "when", "who", "whom", "whose", "why", "how", "which"}

# Single-token "filler"/backchannel utterances (kept in corpus by design).
FILLERS = {
    "uhhuh", "mhm", "hm", "hmm", "mm", "yeah", "yes", "yep", "no", "nope", "ok",
    "okay", "oh", "um", "uh", "ah", "huh", "uhoh", "wow", "hey", "right",
}


def mattr(tokens: list[str], window: int = 50) -> float | None:
    """Moving-average type-token ratio — length-robust lexical diversity."""
    if len(tokens) < window:
        return len(set(tokens)) / len(tokens) if tokens else None
    ratios = []
    for i in range(len(tokens) - window + 1):
        win = tokens[i : i + window]
        ratios.append(len(set(win)) / window)
    return sum(ratios) / len(ratios)


def _mtld_pass(tokens: list[str], threshold: float = 0.72) -> float:
    """One directional MTLD pass: mean length of TTR 'factors'."""
    factors = 0.0
    types: set[str] = set()
    count = 0
    for tok in tokens:
        count += 1
        types.add(tok)
        ttr = len(types) / count
        if ttr <= threshold:
            factors += 1
            types, count = set(), 0
    if count > 0:  # partial trailing factor
        ttr = len(types) / count
        factors += (1 - ttr) / (1 - threshold)
    return len(tokens) / factors if factors else float(len(tokens))


def mtld(tokens: list[str], threshold: float = 0.72) -> float | None:
    """Measure of Textual Lexical Diversity (McCarthy & Jarvis 2010)."""
    if len(tokens) < 10:
        return None
    return (_mtld_pass(tokens, threshold) + _mtld_pass(tokens[::-1], threshold)) / 2


def percentiles(values: list[int], ps=(10, 25, 50, 75, 90, 95)) -> dict[str, float]:
    if not values:
        return {f"p{p}": None for p in ps}
    s = sorted(values)
    out = {}
    for p in ps:
        # linear interpolation between closest ranks
        k = (len(s) - 1) * (p / 100)
        lo, hi = math.floor(k), math.ceil(k)
        out[f"p{p}"] = float(s[lo]) if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)
    return out


from child_identity import is_band_register  # noqa: E402


def load_aoa(path: Path) -> dict[str, float]:
    """Load Kuperman AoA norms (rated age of acquisition, in years).

    Accepts the original BRM file (`Word`, `Rating.Mean`) or the widely
    mirrored merged list `AoA_51715_words.csv` (`Word`, `AoA_Kup`).
    """
    import csv

    aoa: dict[str, float] = {}
    with path.open(encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []

        def pick(cands: list[str]) -> str | None:
            for cand in cands:
                for c in fields:
                    if c.lower() == cand:
                        return c
            return None

        wcol = pick(["word"])
        rcol = pick(["aoa_kup", "rating.mean", "aoa"]) or next(
            (c for c in fields if "aoa" in c.lower()), None
        )
        if not wcol or not rcol:
            raise ValueError(f"AoA file needs a Word + AoA column; got {fields}")
        for row in reader:
            try:
                aoa[row[wcol].strip().lower()] = float(row[rcol])
            except (ValueError, KeyError, TypeError):
                continue  # blank / NA cells
    return aoa


def spacy_metrics(rows: list[dict], nlp, sample_n: int = 4000, seed: int = 42) -> dict:
    """Dependency-parse-based syntactic-complexity metrics on a fixed sample.

    Computed on a deterministic sub-sample per bin (parsing is the slow step);
    the sample size is reported alongside so the numbers are interpretable.
    """
    import random

    rng = random.Random(seed)
    pool = [r for r in rows if r["tokens"]]
    sample = pool if len(pool) <= sample_n else rng.sample(pool, sample_n)
    texts = [r["utterance"] for r in sample]

    # Clausal dependency relations (subordinate / embedded clauses).
    CLAUSAL = {"ccomp", "xcomp", "advcl", "relcl", "acl", "csubj", "csubjpass"}

    depths, dep_dists, clauses, verbs = [], [], [], []
    for doc in nlp.pipe(texts, batch_size=256):
        if len(doc) == 0:
            continue
        # tree height = max edges from any token to its ROOT
        h = 0
        for tok in doc:
            d, cur, guard = 0, tok, 0
            while cur.head != cur and guard < 100:
                d += 1
                cur = cur.head
                guard += 1
            h = max(h, d)
        depths.append(h)
        dists = [abs(tok.i - tok.head.i) for tok in doc if tok.head != tok]
        if dists:
            dep_dists.append(sum(dists) / len(dists))
        clauses.append(sum(1 for tok in doc if tok.dep_ in CLAUSAL))
        verbs.append(sum(1 for tok in doc if tok.pos_ in ("VERB", "AUX")))

    n = len(depths)
    return {
        "spacy_sample_n": n,
        "parse_tree_depth_mean": round(statistics.mean(depths), 3) if n else None,
        "dependency_distance_mean": round(statistics.mean(dep_dists), 3) if dep_dists else None,
        "subord_clauses_per_utt": round(statistics.mean(clauses), 3) if n else None,
        "verbs_per_utt": round(statistics.mean(verbs), 3) if n else None,
    }


# Cheap, monotonic surface metrics banded per-child for the surface age scorer
# (surface_score.py). Unlike the ToM markers (which saturate across middle childhood),
# these keep rising and separate 5-6/7-8/9-10/11-12. Mirror of tom_markers' band_per_child.
# mlu_words / subordination_rate are per-UTTERANCE (unit-sensitive: their value depends on
# how speech was segmented into utterances). function_word_ratio / subordinators_per_token are
# per-TOKEN (UNIT-INVARIANT: unaffected by segmentation, so they anchor the FORM comparison even
# if a generated transcript's utterance boundaries differ from CHILDES). See docs §0.2 / surface_score.
SURFACE_BAND_METRICS = ["mlu_words", "subordination_rate", "function_word_ratio", "subordinators_per_token"]


def surface_bands(rows: list[dict], min_utts: int = 10) -> dict:
    """Per-child value of each surface metric -> {mean, sd, n_children}: the band a
    transcript is scored against by surface_score.py (each child weighted equally,
    children with < min_utts dropped so per-child rates aren't noise)."""
    agg: dict[str, dict] = {}
    for r in rows:
        c = agg.setdefault(r.get("child_uid", r["child_id"]),
                           {"len": [], "sub": 0, "utt": 0, "func": 0, "tok": 0, "subtok": 0})
        toks = [t.lower() for t in r["tokens"]]
        c["len"].append(r["n_tokens"])
        c["utt"] += 1
        c["tok"] += len(toks)
        c["func"] += sum(1 for t in toks if t in FUNCTION_WORDS)
        c["subtok"] += sum(1 for t in toks if t in SUBORDINATORS)
        if any(t in SUBORDINATORS for t in toks):
            c["sub"] += 1
    per_child: dict[str, list[float]] = {m: [] for m in SURFACE_BAND_METRICS}
    for c in agg.values():
        if c["utt"] < min_utts or c["tok"] == 0:
            continue
        per_child["mlu_words"].append(statistics.mean(c["len"]))
        per_child["subordination_rate"].append(c["sub"] / c["utt"])
        per_child["function_word_ratio"].append(c["func"] / c["tok"])
        per_child["subordinators_per_token"].append(c["subtok"] / c["tok"])
    band = {}
    for m, vals in per_child.items():
        band[m] = {
            "mean": round(statistics.mean(vals), 4) if vals else None,
            "sd": round(statistics.pstdev(vals), 4) if len(vals) > 1 else None,
            "n_children": len(vals),
        }
    return band


def profile_bin(rows: list[dict], aoa: dict[str, float] | None, nlp=None) -> dict:
    """Compute the full developmental profile for one age bin."""
    n_utt = len(rows)
    lengths = [r["n_tokens"] for r in rows]
    all_tokens = [t.lower() for r in rows for t in r["tokens"]]
    n_tok = len(all_tokens)
    types = set(all_tokens)

    # --- per-child MLU (each child weighted equally — the standard for MLU) ---
    by_child: dict[str, list[int]] = {}
    for r in rows:
        by_child.setdefault(r.get("child_uid", r["child_id"]), []).append(r["n_tokens"])
    child_mlus = [statistics.mean(v) for v in by_child.values()]
    child_mlus_3 = [statistics.mean(v) for v in by_child.values() if len(v) >= 3]

    # --- discourse / pragmatic ---
    single = sum(1 for x in lengths if x == 1)
    filler = sum(1 for r in rows if r["utterance"].strip().lower() in FILLERS)
    wh_init = sum(1 for r in rows if r["tokens"] and r["tokens"][0].lower() in WH_WORDS)

    # --- syntactic-complexity proxies ---
    sub_utt = sum(1 for r in rows if any(t.lower() in SUBORDINATORS for t in r["tokens"]))
    func_tok = sum(1 for t in all_tokens if t in FUNCTION_WORDS)
    content_tokens = [t for t in all_tokens if t not in FUNCTION_WORDS]
    mean_word_len = statistics.mean(len(t) for t in content_tokens) if content_tokens else None

    prof = {
        "age_bin": rows[0]["age_bin"],
        "language": rows[0]["language"],
        "n_utterances": n_utt,
        "n_children": len(by_child),
        "n_tokens": n_tok,
        # length / MLU
        "mlu_words_overall": round(statistics.mean(lengths), 3),
        "mlu_words_per_child_mean": round(statistics.mean(child_mlus), 3),
        "mlu_words_per_child_sd": round(statistics.pstdev(child_mlus), 3) if len(child_mlus) > 1 else None,
        "mlu_words_per_child_min3_mean": round(statistics.mean(child_mlus_3), 3) if child_mlus_3 else None,
        "utt_len_pctiles": {k: round(v, 2) if v is not None else None for k, v in percentiles(lengths).items()},
        "utt_len_max": max(lengths) if lengths else None,
        # lexical diversity
        "vocab_types": len(types),
        "ttr": round(len(types) / n_tok, 4) if n_tok else None,
        "mattr_w50": round(mattr(all_tokens) or 0, 4) if n_tok else None,
        "mtld": round(mtld(all_tokens) or 0, 2) if n_tok else None,
        "hapax_ratio": round(sum(1 for c in Counter(all_tokens).values() if c == 1) / len(types), 4) if types else None,
        "mean_content_word_len": round(mean_word_len, 3) if mean_word_len else None,
        # morphosyntax proxies
        "function_word_ratio": round(func_tok / n_tok, 4) if n_tok else None,
        "subordination_rate": round(sub_utt / n_utt, 4) if n_utt else None,
        # discourse / pragmatic
        "single_token_rate": round(single / n_utt, 4) if n_utt else None,
        "filler_rate": round(filler / n_utt, 4) if n_utt else None,
        "wh_initial_rate": round(wh_init / n_utt, 4) if n_utt else None,
    }

    if aoa is not None:
        tok_aoa = [aoa[t] for t in all_tokens if t in aoa]
        type_aoa = [aoa[t] for t in types if t in aoa]
        prof["aoa_coverage_types"] = round(len(type_aoa) / len(types), 3) if types else None
        prof["aoa_token_mean"] = round(statistics.mean(tok_aoa), 3) if tok_aoa else None
        prof["aoa_type_mean"] = round(statistics.mean(type_aoa), 3) if type_aoa else None

    if nlp is not None:
        prof.update(spacy_metrics(rows, nlp))

    prof["surface_band_per_child"] = surface_bands(rows)
    return prof


# Columns surfaced in the comparison report (key, label, format).
REPORT_COLS = [
    ("n_utterances", "Utts", "{:,}"),
    ("n_children", "Kids", "{}"),
    ("mlu_words_per_child_mean", "MLU(w)/child", "{:.2f}"),
    ("utt_len_pctiles.p90", "len p90", "{:.0f}"),
    ("mtld", "MTLD", "{:.1f}"),
    ("mattr_w50", "MATTR", "{:.3f}"),
    ("mean_content_word_len", "WordLen", "{:.2f}"),
    ("function_word_ratio", "Func%", "{:.1%}"),
    ("subordination_rate", "Subord%", "{:.1%}"),
    ("wh_initial_rate", "Wh-Q%", "{:.1%}"),
    ("single_token_rate", "1tok%", "{:.1%}"),
    ("filler_rate", "Filler%", "{:.1%}"),
    ("aoa_token_mean", "AoA(tok)", "{:.2f}"),
    ("aoa_type_mean", "AoA(type)", "{:.2f}"),
    ("parse_tree_depth_mean", "TreeDepth", "{:.2f}"),
    ("dependency_distance_mean", "DepDist", "{:.2f}"),
    ("subord_clauses_per_utt", "SubClause", "{:.2f}"),
    ("verbs_per_utt", "Verbs/utt", "{:.2f}"),
]


def _dig(prof: dict, dotted: str):
    cur = prof
    for part in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def write_report(profiles: list[dict], path: Path, lang: str) -> None:
    profiles = sorted(profiles, key=lambda p: BIN_ORDER.index(p["age_bin"]))
    # Drop columns that are entirely empty (e.g. AoA when --aoa not supplied).
    cols = [c for c in REPORT_COLS if any(_dig(p, c[0]) is not None for p in profiles)]
    lines = [
        f"# Developmental norms — {lang}",
        "",
        "Per-bin profile computed from child-produced utterances by "
        "`scripts/compute_norms.py`. Read top-to-bottom: each metric should move "
        "monotonically with age if it discriminates development.",
        "",
        "| Metric | " + " | ".join(p["age_bin"] for p in profiles) + " |",
        "|" + "---|" * (len(profiles) + 1),
    ]
    for key, label, fmt in cols:
        cells = []
        for p in profiles:
            v = _dig(p, key)
            cells.append(fmt.format(v) if v is not None else "—")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "**Reading the metrics**",
        "- `MLU(w)/child` — mean utterance length in words, averaged per child (each child weighted equally).",
        "- `MTLD`/`MATTR` — length-robust lexical diversity; raw `ttr` is in the JSON but is length-biased, prefer these.",
        "- `Subord%` — share of utterances containing a subordinating conjunction (syntactic embedding proxy).",
        "- `Func%` — function-word share of tokens; *rises* with age here, tracking grammatical elaboration (more auxiliaries, prepositions, subordinators), not vocabulary growth.",
        "- `1tok%`/`Filler%` — single-word and backchannel rate; high in younger bins *by design*, not noise.",
        "- `AoA(tok)`/`AoA(type)` — mean age-of-acquisition (years; Kuperman et al. 2012) of tokens / word types used. Token-weighted is flatter (frequent early-acquired function words dominate); type-weighted tracks lexical sophistication more sharply. Only present with `--aoa`.",
        "- `TreeDepth`/`DepDist`/`SubClause`/`Verbs/utt` — spaCy dependency-parse metrics on a fixed per-bin sample (`spacy_sample_n` in JSON): parse-tree height, mean dependency distance, embedded-clause count, finite-verb count per utterance. Only present with `--spacy`.",
        "",
        "See `" + path.with_suffix(".json").name + "` for the full machine-readable profile (percentiles, SDs, hapax, etc.).",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", default="data/processed", help="root holding {lang}/{bin}.jsonl")
    ap.add_argument("--languages", nargs="*", help="subset of languages (default: all found)")
    ap.add_argument("--aoa", help="path to Kuperman AoA CSV (Word + AoA column) to add AoA metrics")
    ap.add_argument("--spacy", action="store_true", help="add dependency-parse syntactic metrics (needs spaCy + en_core_web_sm)")
    ap.add_argument("--spacy-model", default="en_core_web_sm", help="spaCy model to load with --spacy")
    ap.add_argument("--no-band-register", action="store_true",
                    help="do NOT restrict the band to a constant register. Default IS to "
                         "restrict (child_identity.is_band_register): HSLLD meal time only, "
                         "peer-dyad corpora excluded. Without it the v3 TEST 9-10 band sits "
                         "below 7-8 and Mode B reads adult-like output as childlike there. "
                         "See docs/data/filtering.md")
    args = ap.parse_args()
    band_scope = not args.no_band_register

    root = Path(args.processed_dir)
    out_dir = root / "norms"
    out_dir.mkdir(parents=True, exist_ok=True)

    aoa = load_aoa(Path(args.aoa)) if args.aoa else None
    if aoa is not None:
        print(f"Loaded {len(aoa):,} AoA entries from {args.aoa}")

    nlp = None
    if args.spacy:
        import spacy

        nlp = spacy.load(args.spacy_model, disable=["ner", "lemmatizer"])
        print(f"Loaded spaCy model {args.spacy_model} for syntactic metrics")

    langs = args.languages or sorted(d.name for d in root.iterdir() if d.is_dir() and d.name != "norms")
    for lang in langs:
        lang_dir = root / lang
        profiles = []
        for b in BIN_ORDER:
            fp = lang_dir / f"{b}.jsonl"
            if not fp.exists():
                continue
            rows = [json.loads(line) for line in fp.open(encoding="utf-8")]
            n_all = len(rows)
            kids_all = len({r.get("child_uid") for r in rows})
            if band_scope:
                rows = [r for r in rows
                        if is_band_register(r.get("corpus", ""), r.get("file", ""))]
                if not rows:
                    print(f"[{lang}/{b}] band scope removed every row -- skipping")
                    continue
            if not rows:
                continue
            # AoA list and en_core_web_sm parser are English-only.
            use_aoa = aoa if lang == "eng" else None
            use_nlp = nlp if lang == "eng" else None
            prof = profile_bin(rows, use_aoa, use_nlp)
            # Record the band scope IN the band file: a reader must be able to see that
            # these numbers describe a register-restricted subset, not the whole bin.
            prof["band_scope"] = ("register_restricted" if band_scope else "all_conversational")
            if band_scope:
                prof["band_scope_dropped"] = {
                    "utterances": n_all - len(rows),
                    "children": kids_all - len({r.get("child_uid") for r in rows}),
                    "rule": "child_identity.is_band_register -- HSLLD meal time only, "
                            "peer-dyad corpora excluded",
                }
            profiles.append(prof)
            p = profiles[-1]
            print(f"{lang}/{b}: {p['n_utterances']:>6,} utt | MLU/child {p['mlu_words_per_child_mean']:.2f} | MTLD {p['mtld']}")
        if not profiles:
            print(f"[{lang}] no per-bin jsonl found, skipping")
            continue
        (out_dir / f"{lang}.json").write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
        write_report(profiles, out_dir / f"{lang}_report.md", lang)
        print(f"[{lang}] wrote norms/{lang}.json + norms/{lang}_report.md\n")


if __name__ == "__main__":
    main()
