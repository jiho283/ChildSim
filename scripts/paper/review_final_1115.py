#!/usr/bin/env python3
"""(2026-11-15) Final paper numbers: review_short_cpu on the frozen snapshot plus the AT4g78 arm (three training runs, corrected
7-8 target, HF backend). Run with REVIEW_FROZEN=1 REVIEW_B=10000 REVIEW_STEM=final_1115 under ~/anaconda3/bin/python.
AT4g booklets are read from saxe/HF_27b_at4g78_s* (not in the 11-13 snapshot; generated 11-14/15)."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_short_cpu as RS  # noqa: E402

AT4G_BOOK = {s: f"HF_27b_at4g78_s{s}" for s in "023"}
RS.SPEECH["AT4g"] = {s: f"steer/hf_27b_at4g78_s{s}" for s in "023"}
_main = RS.main


def main():
    # REVIEW_FROZEN rewrites every BOOK path to the snapshot inside main(); add AT4g after that rewrite via argv overrides
    RS.BOOK["AT4g"] = {}
    sys.argv += [f"AT4g s{s}={v}" for s, v in AT4G_BOOK.items()]
    _main()


if __name__ == "__main__":
    assert os.environ.get("REVIEW_STEM") and os.environ["REVIEW_STEM"] != "short_checks", "set a new REVIEW_STEM"
    main()
