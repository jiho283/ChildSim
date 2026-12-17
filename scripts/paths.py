#!/usr/bin/env python3
"""Where the production band set lives. Single source of truth.

Promotion history
-----------------
2026-09-08  **v3 promoted.** The production bands are now the TASK-FILTERED, corpus-disjoint
            TEST side: `data/processed_v3/test`. Every scorer's `--processed-dir` default
            points here, so `surface_score` / `tom_score` / `tom_robustness` /
            `evaluate_child_llm` read v3 unless told otherwise.
2026-06-09  conversation-only promoted (`--register conversation` became the default).
            All-register archived at `data/processed_allreg`.

Why v3 and not the v1-equivalent filtered set
---------------------------------------------
Both exist. `data/processed` (stage 1, all 7 NORM corpora, uncapped) has MORE school-age
children -- 157/91 at `7-8`/`9-10` against v3 TEST's 74/48 -- and separates `5-6` from `7-8`
better (MLU resolution d 0.49 vs 0.26). v3 TEST is corpus-DISJOINT from the training side and
capped per child, which is what makes a train-vs-eval number non-circular at all, and it
resolves the young bins better (d 0.56 / 0.45 against 0.39 / 0.29). The SFT work needs the
non-circularity, so v3 is the default; the trade is real and `--processed-dir data/processed`
switches back for a school-age-focused reading.

Known cost, unchanged by promotion: v3 TEST `9-10` is single-corpus (HSLLD) and its band sits
BELOW `7-8` (3.43 < 3.80), so **Mode B mis-orders at 9-10**. That is the corpus confound
(docs/data/split_v2.md, docs/data/mlu.md 7), not task material -- filtering does not touch it.

Korean is not split
-------------------
`kor` is `2-3` only, 11 children, 3 corpora -- there is no train/test split to make, so
`data/processed_v3/test/norms/kor.json` is a COPY of the stage-1 band (recorded in the v3
`split_manifest.json` under "korean"). A `--lang kor` score therefore has no corpus-disjoint
guarantee behind it; that is a data limit, not an oversight. Note too that only the
`monologue` rule of the task filter is language-agnostic -- the other three are English-only,
so on Korean the filter removed 57 turns / 462 utterances and nothing else.

Directory map (docs/data/filtering.md has the full table)
---------------------------------------------------------
  data/processed/            stage 1, TASK-FILTERED, eng+kor      <- production input to the split
  data/processed_train/      stage 1 TRAIN side, task-filtered
  data/processed_v3/         the split: test/ + train/ + norms    <- PRODUCTION BANDS
  data/processed_v2/         frozen: same split, UNfiltered source
  data/processed_v1/         frozen: the band set Exp 1-6 used
  data/processed_v1_train/   frozen
  data/processed_allreg/     frozen: all-register archive (pre-2026-06-09)
"""
from __future__ import annotations

# What the scorers read by default.
PRODUCTION_NORMS_DIR = "data/processed_v3/test"

# Stage 1 (task-filtered extraction) -- the input to scripts/split_corpora.py, and the
# alternative band set described above.
PROCESSED_DIR = "data/processed"
PROCESSED_TRAIN_DIR = "data/processed_train"

# The split that PRODUCTION_NORMS_DIR lives inside.
SPLIT_DIR = "data/processed_v3"

# Where GENERATED output goes. Independent of the band dir on purpose: this used to be
# derived as `Path(processed_dir).parent / "generated"`, which silently followed the band
# path and wrote eval output into data/processed_v3/ after the promotion.
GENERATED_DIR = "data/generated"

# Frozen sets. Historical scripts pin these explicitly so they keep reproducing the numbers
# they were written against; do not repoint them at production.
V1_DIR = "data/processed_v1"
V1_TRAIN_DIR = "data/processed_v1_train"
V2_SPLIT_DIR = "data/processed_v2"
ALLREG_DIR = "data/processed_allreg"
