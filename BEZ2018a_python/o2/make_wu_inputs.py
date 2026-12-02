"""Build the inputs for the Wu et al. (2019) runs (50 CFs in the paper; 128 or 3,000 also possible; 30,000 fibers).

Writes, under ``o2/data/`` (N = number of CFs):
  wu/fiber_counts_healthy.csv     healthy LS, MS, HS fibers for each of the 128 CFs
  wu/fiber_counts_healthy_N.csv   the same for other N
  wu/ANpopulation_wuN.mat         fiber parameters for N CFs, as many fibers of
                                  each type as the largest channel needs

Usage (from the repo root):
    PYTHONPATH=src python o2/make_wu_inputs.py --numcfs 50      # the paper (already built: data/wu/)
"""

import argparse

from pathlib import Path

import numpy as np
import scipy.io as sio

from bez2018a.population import FIBER_TYPES, generate_an_population, load_an_population
from bez2018a.wu2019 import ihcs_per_channel, red_curve, wu_cfs
from run_task_wu import CHANNEL_GRIDS, healthy_for, population_path

O2_DIR = Path(__file__).resolve().parent
WU_DATA = O2_DIR / "data" / "wu"
POPULATION_SEED = 20261023


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--numcfs", type=int, default=50)
    numcfs = p.parse_args().numcfs
    WU_DATA.mkdir(parents=True, exist_ok=True)
    cfs = wu_cfs(numcfs)
    healthy = healthy_for(numcfs)
    nihc = ihcs_per_channel(cfs) if numcfs in CHANNEL_GRIDS else np.ones(numcfs)
    csv = "fiber_counts_healthy.csv" if numcfs == 128 else f"fiber_counts_healthy_{numcfs}.csv"
    with open(WU_DATA / csv, "w") as f:
        f.write("channel,cf_hz,red_per_ihc,ihcs_in_channel,LS,MS,HS,total\n")
        for i, (cf, row) in enumerate(zip(cfs, healthy), 1):
            f.write(f"{i},{cf:.2f},{red_curve(cf)[0]:.3f},{nihc[i - 1]:.3f},"
                    f"{row[0]},{row[1]},{row[2]},{row.sum()}\n")
    print(f"Healthy fibers: {healthy.sum()} (LS/MS/HS {healthy.sum(axis=0).tolist()})")

    size = healthy.max(axis=0)
    pop = generate_an_population(cfs.size, size, rng=POPULATION_SEED)
    path = population_path(numcfs)
    sio.savemat(str(path), {
        "sponts": pop.sponts, "tabss": pop.tabss, "trels": pop.trels, "CFs": cfs,
        "numsponts_healthy_per_cf": healthy.astype(float), "population_seed": POPULATION_SEED})
    loaded = load_an_population(path)
    for t in FIBER_TYPES:
        assert np.array_equal(loaded.sponts[t], pop.sponts[t])
    print(f"Saved {path.name}: {cfs.size} CFs x LS/MS/HS {tuple(int(n) for n in size)}")


if __name__ == "__main__":
    main()
