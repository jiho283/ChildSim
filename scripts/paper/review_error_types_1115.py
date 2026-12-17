#!/usr/bin/env python3
"""Error-type labels of failed ToM-test explanations for the arms of Table 20 (snapshot saxe/_frozen_1113): runs
scripts/saxe_error_types.py (eight labels, Gemini judge, cached) on these arms, training runs and random draws pooled per
arm, ages 4 and 5-6. Its outputs go to review_cpu/err1115/; the labels in the cache are what review1118_errors.py reads.
  python scripts/paper/review_error_types_1115.py [--cache-only]
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import saxe_error_types as E  # noqa: E402

F = "_frozen_1113/"
E.ARMS = [
    ("child-style, no steering", [F + "pre1110/HF0_s0", F + "HF_27b_at4nokl_s2", F + "HF_27b_at4nokl_s3"]),
    ("trace only", [F + "pre1110/BALT_s0", F + "pre1110/BALT_s2", F + "BALT_27b_at4nokl_s3own"]),
    ("both phases", [F + "BALR_27b_at4own", F + "BALR_27b_at4nokl_s2own", F + "BALR_27b_at4nokl_s3own"]),
    ("answer only", [F + "BALA_27b_at4own"]),
    ("trace only, random direction", [F + "BALT_27b_at4ownR", F + "BALT_27b_at4nokl_s2ownR", F + "BALT_27b_at4nokl_s3ownR"]),
    ("trace only, random draws 3010-3013", [F + f"BALT_27b_at4ownR{d}" for d in (3010, 3011, 3012, 3013)]),
]
E.BINS = ["4", "5-6"]
if "--out-dir" not in sys.argv:
    sys.argv += ["--out-dir", str(ROOT / "data/generated/eng/paper/review_cpu/err1115")]
E.main()
