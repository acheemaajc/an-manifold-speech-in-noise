"""Build the inputs for the O2 runs (run once, locally, before copying to O2).

Writes, under ``o2/data/``:
  subjects/subjects_qvcv.csv   the 94 qVCV subjects: spreadsheet row, ID, age,
                               audiogram (0.25-8 kHz), PTA, ANF survival
  stimuli/VCV_*.wav            the 20 padded qVCV tokens
  populations/ANpopulation_<N>fibers.mat
                               nested fiber populations: the paper's 22 fibers
                               are the first fibers of the 100-fiber population,
                               whose fibers are the first of the 600-fiber one

Usage (from the repo root):
    PYTHONPATH=src python o2/make_inputs.py
"""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import scipy.io as sio

from bez2018a.population import load_an_population, nested_population
from bez2018a.project import read_subjects

PROJECT = Path("/Volumes/T9/hearingloss and synaptopathy project")
O2_DIR = Path(__file__).resolve().parent
POPULATIONS = {100: (23, 23, 54), 600: (136, 136, 328)}  # 5:5:12 ratio, exact totals
POPULATION_SEED = 20261006


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--excel", default=PROJECT / "Data" / "QuickTests_DATA.xlsx")
    p.add_argument("--subject-dir", default=PROJECT / "Neurograms" / "test" / "22 synapses"
                   / "50_CFs_OHC_Loss_NO_CND_22_fibers",
                   help="folder whose subfolders name the subjects to simulate (the paper's 94)")
    p.add_argument("--stimuli", default=PROJECT / "test" / "wav_files_padded_noise")
    a = p.parse_args()
    data = O2_DIR / "data"

    # Subjects: the paper's subject folders, matched to the spreadsheet by Subject ID
    wanted = sorted(d.name for d in Path(a.subject_dir).iterdir()
                    if d.is_dir() and not d.name.startswith("."))
    by_id = {s.subject_id: s for s in read_subjects(a.excel)}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        raise SystemExit(f"Not in the spreadsheet: {missing}")
    (data / "subjects").mkdir(parents=True, exist_ok=True)
    freq = ["0p25k", "0p5k", "0p75k", "1p0k", "1p5k", "2p0k", "3p0k", "4p0k", "6p0k", "8p0k"]
    with open(data / "subjects" / "subjects_qvcv.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject_row", "subject_id", "age"] + [f"thr_{x}" for x in freq] + ["pta", "anf_survival"])
        for sid in wanted:
            s = by_id[sid]
            if np.any(np.isnan(s.ag_dbloss)) or np.isnan(s.anf_survival):
                raise SystemExit(f"{sid}: missing audiogram or ANF_survival")
            w.writerow([s.row, sid, f"{s.age:g}"] + [f"{v:g}" for v in s.ag_dbloss]
                       + [repr(s.pta), repr(s.anf_survival)])
    print(f"Wrote {len(wanted)} subjects")

    # Stimuli
    (data / "stimuli").mkdir(parents=True, exist_ok=True)
    wavs = sorted(p for p in Path(a.stimuli).glob("VCV_*.wav") if not p.name.startswith("._"))
    for wav in wavs:
        shutil.copy2(wav, data / "stimuli" / wav.name)
    print(f"Copied {len(wavs)} stimuli")

    # Nested populations: largest from the paper's 22 fibers, smaller ones by truncation
    (data / "populations").mkdir(parents=True, exist_ok=True)
    base = load_an_population("5_5_12")
    largest = max(POPULATIONS)
    big = nested_population(base, POPULATIONS[largest], rng=POPULATION_SEED)
    for total, numsponts in POPULATIONS.items():
        pop = big if total == largest else nested_population(big, numsponts)
        path = data / "populations" / f"ANpopulation_{total}fibers.mat"
        sio.savemat(str(path), {
            "sponts": pop.sponts, "tabss": pop.tabss, "trels": pop.trels,
            "numsponts_healthy": np.array(numsponts, dtype=float),
            "population_seed": POPULATION_SEED, "base_population": "ANpopulation_5_5_12.mat"})
        loaded = load_an_population(path)
        for t, n in zip(("LS", "MS", "HS"), (5, 5, 12)):
            assert np.array_equal(loaded.sponts[t][:, :n], base.sponts[t])
            assert np.array_equal(loaded.trels[t][:, :n], base.trels[t])
        print(f"Saved {path.name} (LS/MS/HS = {numsponts}); first 22 fibers are the paper's")


if __name__ == "__main__":
    main()
