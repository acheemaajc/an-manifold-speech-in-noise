"""Generate neurograms per subject from audiograms (Python ``wrapper_for_project.m``).

Edit the settings below and run:

    python scripts/wrapper_for_project.py

Outputs go to a separate ``Neurograms/python/`` tree so the MATLAB results
are never overwritten. Existing files are skipped, so an interrupted run can
be restarted.
"""

from pathlib import Path

from bez2018a.project import run_project

PROJECT = Path("/Volumes/T9/hearingloss and synaptopathy project")

# Stimuli (already padded by the MATLAB wrapper; padding again is a no-op)
INPUT_DIRECTORY = PROJECT / "test" / "wav_files_padded_noise"
EXCEL_FILE = PROJECT / "Data" / "QuickTests_DATA.xlsx"
SHEET_NAME = "Audio and Tymps"

# NO_CND, CND_wu_age_LS_MS or CND_wu_age_all
CONDITION = "CND_wu_age_LS_MS"
# Fibers per CF in a healthy ear (LS, MS, HS) and the population they come from.
# (5, 5, 12) with "5_5_12" is the 22-fiber population used for the paper.
NUMSPONTS_HEALTHY = (5, 5, 12)
POPULATION = "5_5_12"

SEED = 1  # None for unseeded runs (like MATLAB's global random stream)
REPS = None  # e.g. 10 for repeated simulations (files get a _repNN suffix)
N_JOBS = -1  # worker processes; -1 uses all cores

N_FIBERS = sum(NUMSPONTS_HEALTHY)
OUTPUT_DIRECTORY = (PROJECT / "Neurograms" / "python"
                    / f"50_CFs_OHC_Loss_{CONDITION}_{N_FIBERS}_fibers")


def main():
    run_project(INPUT_DIRECTORY, OUTPUT_DIRECTORY, EXCEL_FILE, SHEET_NAME,
                condition=CONDITION, numsponts_healthy=NUMSPONTS_HEALTHY,
                population=POPULATION, species=2, target_fs=44000, pad_mode="noise",
                seed=SEED, reps=REPS, n_jobs=N_JOBS)


if __name__ == "__main__":
    main()
