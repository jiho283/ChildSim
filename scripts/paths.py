"""Default locations of the extracted data (split_corpora.py, build_sft_corpus.py)."""
from __future__ import annotations

# extract_childes.py outputs: data/raw -> PROCESSED_DIR, data/raw/train -> PROCESSED_TRAIN_DIR
PROCESSED_DIR = "data/processed"
PROCESSED_TRAIN_DIR = "data/processed_train"

# the corpus-disjoint split (split_corpora.py): SPLIT_DIR/{test,train}/eng
SPLIT_DIR = "data/processed_v3"
