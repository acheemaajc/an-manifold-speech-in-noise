"""Rebuild data/neurograms_wu50_cache from the raw 50-CF neurogram .mat files in data/neurograms_wu50_raw.

The raw files are the auditory-periphery simulations (one folder per condition: 50_CFs_wu_NO_CND, 50_CFs_wu_CND_LS_MS,
50_CFs_wu_CND_all; one sub-folder per listener; VCV_<consonant>_<talker>_..._neurogram_data.mat), by default in
data/neurograms_wu50_raw (or set the CNDCC_RAW_NEUROGRAMS environment variable):

    python scripts/build_neurogram_cache.py --overwrite

The shipped cache already contains the mean-rate arrays and metadata used by every notebook, so this is only needed to
verify or regenerate them.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from cndcc import ae50, paths  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="rebuild even if the cache files exist")
    a = ap.parse_args()
    if not os.path.isdir(paths.RAW_NEUROGRAMS):
        sys.exit(f"raw neurograms not found at {paths.RAW_NEUROGRAMS}; set CNDCC_RAW_NEUROGRAMS")
    for cond in ("NO_CND", "CND_LS_MS", "CND_all"):
        ae50.build_cache(cond, overwrite=a.overwrite)
