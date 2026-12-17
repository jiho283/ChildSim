#!/usr/bin/env python3
"""Print the alpha grid of a released calibration file (the grid each arm was calibrated on).

  python scripts/steer/grid_of.py data/steer/calib_lc27b_at4ownTP_L24.json      ->  8 12 16 17 18 20 24 30 40
"""
import json
import sys

al = sorted({float(k.split("|")[0]) for k in json.load(open(sys.argv[1]))} - {0.0})
print(" ".join(f"{x:g}" for x in al))
