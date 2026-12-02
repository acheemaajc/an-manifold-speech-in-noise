"""Histogram of spontaneous rates (port of testSRHist_BEZ2018a.m).

Spontaneous activity (30 s, no stimulus) is simulated for fibers drawn at
random from a population (30 CFs from 300 Hz to 20 kHz; 10 LS, 10 MS and
30 HS fibers per CF). The spont rate of each unit is estimated as 1/mean ISI
and histogrammed in 1 /s bins, cf. the bimodal distribution of Liberman
(1978) and Fig. 2 of Bruce, Erfani & Zilany (2018).
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import get_an_population, model_synapse

FIG_DIR = Path(__file__).resolve().parent / "figures"


def histc(x, edges):
    """MATLAB histc: n[k] counts edges[k] <= x < edges[k+1]; the last bin counts x == edges[-1]."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    idx = np.searchsorted(edges, x, side="right") - 1
    keep = (idx >= 0) & ((idx < edges.size - 1) | (x == edges[-1]))
    return np.bincount(idx[keep], minlength=edges.size)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer units, shorter recordings")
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

    trials = 150 if args.quick else 738

    numcfs = 30
    CFs = np.logspace(np.log10(300), np.log10(20e3), numcfs)  # CF in Hz

    numsponts = [10, 10, 30]

    # ANpopulation.mat (23 LS, 23 MS, 55 HS) is regenerated if it is too small
    pop = get_an_population(numcfs, numsponts, path="23_23_55", rng=rng)

    # stimulus parameters
    Fs = 100e3  # sampling rate in Hz (must be 100, 200 or 500 kHz)
    T = 5 if args.quick else 30  # duration in seconds

    # PSTH parameters
    nrep = 1  # number of stimulus repetitions

    vihc = np.zeros(int(round(T * Fs)))  # no stimulus: spontaneous activity

    m = np.zeros(trials)

    for trial in range(trials):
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

        print(f":  {N} spikes in this trial", flush=True)

        m[trial] = np.mean(ISI) if N > 0 else np.nan  # MATLAB mean([]) is NaN

    edges = np.arange(0, 121)
    with np.errstate(divide="ignore"):
        n = histc(1 / m, edges)

    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.bar(edges, n, width=0.8)
    ax.set_xlabel("Spontaneous Rate (/s)")
    ax.set_ylabel("Number of units")
    ax.set_xlim(-0.5, 120)

    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "fig_sr_hist.png", dpi=120)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
