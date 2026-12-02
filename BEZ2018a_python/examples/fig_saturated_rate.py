"""Saturated discharge rate vs CF (port of testSaturatedRate_BEZ2018a.m).

For 4 high-spont fibers at each of 30 CFs (300 Hz - 20 kHz, cat), the CF
threshold is found and rate-level functions are measured from threshold to
threshold + 54 dB; the maximum rate is plotted against CF, cf. Liberman
(1978) and Fig. 5 of Bruce, Erfani & Zilany (2018).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import find_cf_threshold, get_an_population, model_ihc, model_synapse, tone
from bez2018a.matlab_compat import matlab_round

FIG_DIR = Path(__file__).resolve().parent / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer CFs and fibers")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--show", action="store_true", help="show the figure")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    numcfs = 6 if args.quick else 30
    CFs = np.logspace(np.log10(300), np.log10(20e3), numcfs)  # CF in Hz

    numsponts_healthy = [0, 0, 1] if args.quick else [0, 0, 4]
    numsponts = numsponts_healthy[2]

    # ANpopulation.mat (23 LS, 23 MS, 55 HS) is regenerated if it is too small
    pop = get_an_population(numcfs, numsponts_healthy, path="23_23_55", rng=rng)

    numstims = 55

    rates = np.zeros((numcfs, numsponts, numstims))

    cohc = 1.0  # normal ohc function
    cihc = 1.0  # normal ihc function
    species = 1  # 1 for cat (2 for human with Shera et al. tuning; 3 for human with Glasberg & Moore tuning)
    implnt = 0  # 0 for approximate or 1 for actual implementation of the power-law functions in the synapse
    noise_type = 1  # 1 for variable fGn; 0 for fixed (frozen) fGn
    expliketype = 1  # 1 for shifted softplus (preferred); 0 none; 2 shifted exponential; 3 shifted Boltzmann
    Fs = 100e3  # sampling rate in Hz (must be 100, 200 or 500 kHz)

    # stimulus parameters
    T = 50e-3  # stimulus duration in seconds
    rt = 2.5e-3  # rise/fall time in seconds

    # PSTH parameters
    psthbinwidth = 0.5e-3  # binwidth in seconds
    nrep = 10  # number of stimulus repetitions - Liberman (1978) used 10

    for cflp in range(numcfs):
        CF = CFs[cflp]
        F0 = CF  # stimulus frequency in Hz

        for spontlp in range(numsponts):
            spont, tabs, trel = pop.fiber(cflp, "HS", spontlp)

            thrsh = find_cf_threshold(CF, Fs, cohc, cihc, species, noise_type, implnt, spont, tabs,
                                      trel, expliketype, rng=rng)

            stimdbs = np.arange(thrsh, thrsh + 55)

            for stimlp in range(numstims):
                print(f"CFlp = {cflp + 1}/{numcfs}; spontlp = {spontlp + 1}/{numsponts}; "
                      f"stimlp = {stimlp + 1}/{numstims}", flush=True)

                pin = tone(F0, stimdbs[stimlp], T, Fs, rt)

                vihc = model_ihc(pin, CF, nrep, 1 / Fs, T * 2, cohc, cihc, species)
                psth = model_synapse(vihc, CF, nrep, 1 / Fs, noise_type, implnt, spont, tabs, trel,
                                     expliketype, rng=rng).psth

                psthbins = int(matlab_round(psthbinwidth * Fs))  # number of model samples per PSTH bin
                pr = psth.reshape(-1, psthbins).sum(axis=1) / nrep  # pr of spike in each bin
                psTH = pr / psthbinwidth  # PSTH in units of /s

                ronset = int(matlab_round(1.5e-3 / psthbinwidth)) + 1
                roffset = int(matlab_round(T / psthbinwidth))

                # MATLAB mean(psTH(ronset:ronset+roffset)), 1-based
                rates[cflp, spontlp, stimlp] = np.mean(psTH[ronset - 1:ronset + roffset])

    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.semilogx(CFs / 1e3, rates.max(axis=2), "ko", markerfacecolor="none")
    ax.set_xlim(0.1, 40)
    ax.set_ylim(100, 350)
    ax.set_xlabel("Characteristic Frequency (kHz)")
    ax.set_ylabel("Discharge Rate at Saturation (/s)")

    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "fig_saturated_rate.png", dpi=120)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
