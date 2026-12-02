"""Repository-relative locations of data and results (override the raw-neurogram folder with CNDCC_RAW_NEUROGRAMS)."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "data")
RESULTS = os.path.join(REPO, "results")

# 50-CF neurograms: raw .mat simulation files (~11.7 GB) and the mean-rate cache built from them
RAW_NEUROGRAMS = os.environ.get("CNDCC_RAW_NEUROGRAMS", os.path.join(DATA, "neurograms_wu50_raw"))
NEUROGRAM_CACHE = os.path.join(DATA, "neurograms_wu50_cache")

HUMAN = os.path.join(DATA, "human")                      # qvcv_ccm.mat, QVC_Combined.mat, groups.csv
FOLDS_CSV = os.path.join(DATA, "folds", "outer_folds.csv")

AE_COARSE = os.path.join(RESULTS, "autoencoders_coarse_sigma")   # sigma 0, 0.25, 0.5, 1 (seed 42)
AE_FINE = os.path.join(RESULTS, "autoencoders_fine_sigma")       # sigma 0.40-0.75, seeds 42 / 1 / 2
FIGURES = os.path.join(REPO, "figures")                  # every figure as .pdf / .svg / .png (1000 dpi)
TABLES = os.path.join(RESULTS, "tables")
FONTS = os.path.join(REPO, "fonts")                      # optional Helvetica .ttf files (not redistributed)
