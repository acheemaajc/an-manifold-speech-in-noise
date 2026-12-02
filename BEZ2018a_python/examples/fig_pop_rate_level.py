"""Rate-level functions for a population of AN fibers (port of testPopRateLevel_BEZ2018a.m).

Average discharge rate to 50-ms CF tones (8-kHz CF, cat) as a function of
level for low- (red), medium- (blue) and high-spont (magenta) fibers, cf.
Liberman (1978) and Fig. 3 of Bruce, Erfani & Zilany (2018). High-spont
fibers have low thresholds and saturate within ~20-30 dB; low-spont fibers
have higher thresholds and wider dynamic ranges.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import get_an_population, model_ihc, model_synapse, tone
from bez2018a.matlab_compat import matlab_round

FIG_DIR = Path(__file__).resolve().parent / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer fibers and levels")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--show", action="store_true", help="show the figure")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    numcfs = 1
    CFs = np.array([8e3])  # CF in Hz

    if args.quick:
        numsponts = [2, 2, 6]
        stimdbs = np.arange(-10, 101, 10)
    else:
        # numsponts = [10, 10, 30]  # reduce the number of ANFs to have a shorter simulation time
        numsponts = [20, 20, 60]
        stimdbs = np.arange(-10, 101, 5)

    # ANpopulation.mat (23 LS, 23 MS, 55 HS) is regenerated if it is too small
    pop = get_an_population(numcfs, numsponts, path="23_23_55", rng=rng)

    numstims = stimdbs.size
    rates = np.zeros((numcfs, sum(numsponts), numstims))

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
    nrep = 100  # number of stimulus repetitions - Liberman (1978) used 10

    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)

    for cflp in range(numcfs):
        CF = CFs[cflp]
        F0 = CF  # stimulus frequency in Hz
        sponts, tabss, trels = pop.concat(cflp, numsponts)

        for spontlp in range(sum(numsponts)):
            spont = sponts[spontlp]
            tabs = tabss[spontlp]
            trel = trels[spontlp]

            for stimlp in range(numstims):
                print(f"cflp = {cflp + 1}/{numcfs}; spontlp = {spontlp + 1}/{sum(numsponts)}; "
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

            if spontlp < numsponts[0]:
                color = "r"
            elif spontlp < numsponts[0] + numsponts[1]:
                color = "b"
            else:
                color = "m"
            ax.plot(stimdbs, rates[cflp, spontlp, :], color)

    ax.set_xlabel("Stimulus Level (dB SPL)")
    ax.set_ylabel("Firing Rate (/s)")

    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "fig_pop_rate_level.png", dpi=120)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
