#!/usr/bin/env bash
# Data: CHILDES (TalkBank) + TalkMoves -> conversation-only, task-filtered, corpus-disjoint splits -> SFT corpus,
# and the replay openings (test split) rebuilt from their released pointers. See README "Data".
source "$(dirname "$0")/common.sh"

# 1. raw transcripts. Download the 38 CHILDES corpora by hand into data/raw/eng/<Corpus>/ or
#    data/raw/train/eng/<Corpus>/ (README, "Data"), or try the downloader (TalkBank login in .env):
#      python scripts/download_childes.py --unpack                 # -> data/raw/eng
#      python scripts/download_childes.py --unpack --split train   # -> data/raw/train/eng
git clone https://github.com/SumnerLab/TalkMoves data/raw/external/TalkMoves
python scripts/ingest_talkmoves.py                                # 4th grade -> data/raw/train/eng/TalkMoves (bin 9-10)
python scripts/check_raw.py                                       # stops here if a corpus is missing or incomplete

# 2. stimulus-echo lexicon of the task filter (built once from the unfiltered extraction)
python scripts/extract_childes.py --raw-dir data/raw --languages eng --keep-task-turns --out-dir data/processed_tasks
python scripts/extract_childes.py --raw-dir data/raw/train --languages eng --keep-task-turns --out-dir data/processed_train_tasks
python scripts/split_corpora.py --paper --src data/processed_tasks/eng data/processed_train_tasks/eng --out-dir data/processed_v2
python scripts/task_filter.py --build-lexicon

# 3. conversation-only, task-filtered extraction and the corpus-disjoint split
python scripts/extract_childes.py --raw-dir data/raw --languages eng
python scripts/extract_childes.py --raw-dir data/raw/train --languages eng --out-dir data/processed_train
python scripts/split_corpora.py --paper                           # -> data/processed_v3/{test,train}

# 4. SFT corpus: conversation context -> the child's next turn (training corpora + TalkMoves)
python scripts/build_sft_corpus.py --extra-train-corpus TalkMoves --split-dir data/processed_v3

# 5. replay openings (test corpora): rebuilt from pointers and checked against their SHA-1
python scripts/rebuild_slots.py --pointers data/seeds/replay_contexts_v2test.pointers.json \
    --out data/seeds/replay_contexts_v2test.json

# 6. ToM test: booklet scripts and child data from OSF (https://osf.io/g5zpv/) -> battery + per-item child norms
#    put ToMBooklet1-Data.xlsx and ToMBooklet2-Data.xlsx in data/external/saxe_tom_booklet/ first
python scripts/build_saxe_booklet.py --validate

# 7. the rebuilt training data contains every turn the paper's runs trained on
python scripts/check_raw.py --built
