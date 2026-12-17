#!/usr/bin/env bash
# Data: CHILDES (TalkBank) + TalkMoves -> conversation-only, task-filtered, corpus-disjoint splits -> SFT corpus,
# and the replay openings (test split) rebuilt from their released pointers. See README "Data".
source "$(dirname "$0")/common.sh"

# 1. raw transcripts. Download the 38 CHILDES corpora by hand, placed as in the paper: Gleason, HSLLD, OCSC and
#    Sachs in data/raw/eng/<Corpus>/, the other 34 in data/raw/train/eng/<Corpus>/ (README, "Data"; the SFT sample
#    depends on the placement), or try the downloader (TalkBank login in .env), which places them the same way:
#      python scripts/download_childes.py --unpack
git clone https://github.com/SumnerLab/TalkMoves data/raw/external/TalkMoves
python scripts/ingest_talkmoves.py                                # 4th grade -> data/raw/train/eng/TalkMoves (bin 9-10)
python scripts/check_raw.py                                       # stops here if a corpus is missing, incomplete or misplaced

# 2. stimulus-echo lexicon of the task filter (built once from the unfiltered extraction)
python scripts/extract_childes.py --raw-dir data/raw --keep-task-turns --out-dir data/processed_tasks
python scripts/extract_childes.py --raw-dir data/raw/train --keep-task-turns --out-dir data/processed_train_tasks
python scripts/split_corpora.py --paper --src data/processed_tasks/eng data/processed_train_tasks/eng --out-dir data/processed_v2
python scripts/task_filter.py --build-lexicon

# 3. conversation-only, task-filtered extraction and the corpus-disjoint split
python scripts/extract_childes.py --raw-dir data/raw
python scripts/extract_childes.py --raw-dir data/raw/train --out-dir data/processed_train
python scripts/split_corpora.py --paper                           # -> data/processed_v3/{test,train}

# 4. SFT corpus: conversation context -> the child's next turn (training corpora + TalkMoves)
python scripts/build_sft_corpus.py --extra-train-corpus TalkMoves --split-dir data/processed_v3

# 5. replay openings (test corpora): rebuilt from pointers and checked against their SHA-1.
#    (released) how the pointer file was made: openings harvested from the eight test corpora (placed as in step 1),
#    then stripped of their text. The released file was harvested before the age_source field existed and got its
#    activity tags in a later pass over the same openings; today's harvest_replay.py writes both fields directly.
# python scripts/harvest_replay.py --raw-dir data/raw data/raw/train \
#     --corpus Bliss Evans Fletcher Garvey Gleason HSLLD Warren Wells --per-bin 500 --per-file 3 \
#     --out data/seeds/replay_contexts_v2test.json
# python scripts/rebuild_slots.py --make-pointers data/seeds/replay_contexts_v2test.json \
#     --out data/seeds/replay_contexts_v2test.pointers.json
python scripts/rebuild_slots.py --pointers data/seeds/replay_contexts_v2test.pointers.json \
    --out data/seeds/replay_contexts_v2test.json
# adult example turns for the adult simulator of the free conversations (run/08), checked against their SHA-1
python scripts/harvest_seeds.py                                   # -> data/seeds/dialogue_seeds.json

# 6. ToM test: booklet scripts and child data from OSF (https://osf.io/g5zpv/) -> battery + per-item child norms
#    put ToMBooklet1-Data.xlsx and ToMBooklet2-Data.xlsx in data/external/saxe_tom_booklet/ first
python scripts/build_saxe_booklet.py --validate

# 7. the rebuilt training data contains every turn the paper's runs trained on
python scripts/check_raw.py --built
