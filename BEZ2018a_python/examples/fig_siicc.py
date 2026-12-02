"""Serial interspike-interval correlation coefficient (port of testSIICC_BEZ2018a.m).

Spontaneous spike trains (20 s) of medium- and high-spont fibers drawn at
random from a population (30 CFs from 300 Hz to 20 kHz) are used to compute
the SIICC between adjacent ISIs, plotted against the mean ISI; trains with
500 ISIs or fewer are rerun. The model's SIICCs scatter around zero, cf.
Fig. 7 of Bruce, Erfani & Zilany (2018).
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import compute_siicc, get_an_population, model_synapse

FIG_DIR = Path(__file__).resolve().parent / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer trials")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--show", action="store_true", help="show the figure")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # model fiber parameters
    species = 1  # 1 for cat (2 for human with Shera et al. tuning; 3 for human with Glasberg & Moore tuning)
    noise_type = 1  # 1 for variable fGn; 0 for fixed (frozen) fGn
    implnt = 0  # 0 for approximate or 1 for actual implementation of the power-law functions in the synapse
    expliketype = 1  # 1 for shifted softplus (preferred); 0 none; 2 shifted exponential; 3 shifted Boltzmann

    trials = 40 if args.quick else 500

    numcfs = 30
    CFs = np.logspace(np.log10(300), np.log10(20e3), numcfs)  # CF in Hz

    numsponts = [0, 10, 30]

    # ANpopulation.mat (23 LS, 23 MS, 55 HS) is regenerated if it is too small
    pop = get_an_population(numcfs, numsponts, path="23_23_55", rng=rng)

    # stimulus parameters
    Fs = 100e3  # sampling rate in Hz (must be 100, 200 or 500 kHz)
    T = 20  # duration in seconds

    # PSTH parameters
    nrep = 1  # number of stimulus repetitions

    vihc = np.zeros(int(round(T * Fs)))  # no stimulus: spontaneous activity

    m = np.zeros(trials)
    p = np.zeros(trials)

    trial = 0
    while trial < trials:
        print(f"trial = {trial + 1}/{trials}", end="", flush=True)

        # random CF and fiber (MATLAB ceil(n*rand(1)), 1-based)
        cfind = max(math.ceil(numcfs * rng.random()), 1) - 1
        CF = CFs[cfind]

        sponts, tabss, trels = pop.concat(cfind, numsponts)
        spontind = max(math.ceil(sum(numsponts) * rng.random()), 1) - 1

        spont = sponts[spontind]
        tabs = tabss[spontind]
        trel = trels[spontind]

        psth = model_synapse(vihc, CF, nrep, 1 / Fs, noise_type, implnt, spont, tabs, trel,
                             expliketype, rng=rng).psth

        sptimes = (np.flatnonzero(psth == 1) + 1) / Fs  # MATLAB find() is 1-based

        ISI = np.diff(sptimes)  # ISIs from spike times
        N = ISI.size

        if N > 500:
            m[trial], p[trial] = compute_siicc(ISI, N)
            trial += 1
            print(f":  {N} spikes in this trial", flush=True)
        else:
            print(f":  only {N} spikes in this trial - rerunning trial", flush=True)

    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.plot(m * 1e3, p, ".")
    ax.plot(m * 1e3, np.zeros(m.size))
    ax.set_xlim(0, 50)
    ax.set_ylim(-0.2, 0.2)
    ax.set_xlabel("Mean ISI (ms)")
    ax.set_ylabel("SIICC")
    ax.grid(True)

    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "fig_siicc.png", dpi=120)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
