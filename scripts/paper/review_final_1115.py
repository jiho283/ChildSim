#!/usr/bin/env python3
"""Tables 1 and 14 (ages 4 and 5-6) and the talk tests of Table 15: review_short_cpu.py with training to fail by age
(three training runs) added. Its ToM-test arms (saxe/HF_27b_at4g78_s*) are not in the snapshot, so they are added after
REVIEW_FROZEN has moved the other arms to it.

  REVIEW_FROZEN=1 REVIEW_B=10000 REVIEW_STEM=final_1118 python scripts/paper/review_final_1115.py
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_short_cpu as RS  # noqa: E402

RS.SPEECH["AT4g"] = {s: f"steer/hf_27b_at4g78_s{s}" for s in "023"}


def main():
    sys.argv += [f"AT4g s{s}=HF_27b_at4g78_s{s}" for s in "023"]
    RS.main()


if __name__ == "__main__":
    assert os.environ.get("REVIEW_STEM") and os.environ["REVIEW_STEM"] != "short_checks", "set REVIEW_STEM"
    main()
