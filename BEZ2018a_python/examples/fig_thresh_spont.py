"""Threshold vs spontaneous rate (port of testThreshSpont_BEZ2018a.m).

For fibers at 10 CFs from 400 Hz to 15 kHz (4 LS, 4 MS and 12 HS fibers
per CF) the spont rate is measured over 1 s of silence and the CF-tone
threshold is found with find_cf_threshold. Figure 1: thresholds vs CF with
the mean high-spont threshold; figure 2: threshold relative to the mean
high-spont threshold vs spont rate, with a fit to the low- and medium-spont
fibers, cf. Fig. 10 of Liberman (1978) and Fig. 4 of Bruce, Erfani & Zilany
(2018).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import find_cf_threshold, get_an_population, model_synapse

FIG_DIR = Path(__file__).resolve().parent / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer CFs and fibers")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--show", action="store_true", help="show the figures")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    if args.quick:
        numcfs = 3
        numsponts = [1, 1, 2]
    else:
        # numcfs = 40  # number of CF bins from Liberman 1978
        numcfs = 10  # use a smaller number of CF bins for a quicker simulation
        numsponts = [4, 4, 12]
    CFs = np.logspace(np.log10(400), np.log10(15e3), numcfs)  # CF in Hz (range for Fig. 10 of Liberman 1978)

    # ANpopulation.mat (23 LS, 23 MS, 55 HS) is regenerated if it is too small
    pop = get_an_population(numcfs, numsponts, path="23_23_55", rng=rng)

    cohc = 1.0  # normal ohc function
    cihc = 1.0  # normal ihc function
    species = 1  # 1 for cat (2 for human with Shera et al. tuning; 3 for human with Glasberg & Moore tuning)
    implnt = 0  # 0 for approximate or 1 for actual implementation of the power-law functions in the synapse
    noise_type = 1  # 1 for variable fGn; 0 for fixed (frozen) fGn
    expliketype = 1  # 1 for shifted softplus (preferred); 0 none; 2 shifted exponential; 3 shifted Boltzmann
    Fs = 100e3  # sampling rate in Hz (must be 100, 200 or 500 kHz)

    # T = 10  # duration in seconds over which the SR is calculated
    T = 1  # use a shorter duration for a quicker simulation
    nrep = 1  # number of stimulus repetitions

    vihc = np.zeros(int(round(T * Fs)))

    nfib = sum(numsponts)
    thrsh = np.zeros((numcfs, nfib))
    thrsh_meanHS = np.zeros(numcfs)
    SR = np.zeros((numcfs, nfib))
    spontval = np.zeros((numcfs, nfib))

    for cflp in range(numcfs):
        CF = CFs[cflp]
        sponts, tabss, trels = pop.concat(cflp, numsponts)

        for spontlp in range(nfib):
            print(f"CFlp = {cflp + 1}/{numcfs}; spontlp = {spontlp + 1}/{nfib}", flush=True)

            spont = sponts[spontlp]
            tabs = tabss[spontlp]
            trel = trels[spontlp]

            psth = model_synapse(vihc, CF, nrep, 1 / Fs, noise_type, implnt, spont, tabs, trel,
                                 expliketype, rng=rng).psth

            SR[cflp, spontlp] = psth.sum() / T
            spontval[cflp, spontlp] = spont

            thrsh[cflp, spontlp] = find_cf_threshold(CF, Fs, cohc, cihc, species, noise_type, implnt,
                                                     spont, tabs, trel, expliketype, rng=rng)

        hs = SR[cflp, :] > 18
        thrsh_meanHS[cflp] = thrsh[cflp, hs].mean() if hs.any() else np.nan  # MATLAB mean([]) is NaN

    FIG_DIR.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.semilogx(CFs / 1e3, thrsh, "kx")
    ax.semilogx(CFs / 1e3, thrsh_meanHS, "r-")
    ax.set_ylabel("Threshold (dB SPL)")
    ax.set_xlabel("CF (kHz)")
    ax.set_xlim(0.1, 20)
    ax.set_xticks([0.1, 1, 10])
    ax.set_xticklabels(["0.1", "1", "10"])
    fig.savefig(FIG_DIR / "fig_thresh_spont_1_thresholds.png", dpi=120)

    relthrsh = thrsh - thrsh_meanHS[:, None]

    lowmed = SR <= 18
    # NaNs (CFs without any high-spont fiber) are left out of the fits
    ok = np.isfinite(relthrsh)
    p = np.polyfit(np.log10(np.maximum(0.1, SR[lowmed & ok])), relthrsh[lowmed & ok], 1)
    p_allANFs = np.polyfit(np.log10(np.maximum(0.1, SR[ok])), relthrsh[ok], 1)
    print(f"fit to LS & MS fibers: thrsh = {p[0]:.3g}*log10(spont)+{p[1]:.3g}")
    print(f"fit to all fibers:     thrsh = {p_allANFs[0]:.3g}*log10(spont)+{p_allANFs[1]:.3g}")

    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.semilogx(np.maximum(0.1, SR[lowmed]), relthrsh[lowmed], "b^", label="Low & medium spont fibers")
    ax.semilogx(SR[~lowmed], relthrsh[~lowmed], "r^", label="High spont fibers")
    sr_fit = np.logspace(-1, 2, 100)
    ax.semilogx(sr_fit, p[0] * np.log10(sr_fit) + p[1], "b-", linewidth=2.0,
                label="Fit to low & medium spont fibers")
    ax.text(0.15, -5, f"thrsh = {p[0]:.3g}*log10(spont)+{p[1]:.3g}")
    ax.legend()
    ax.set_xlabel("Adjusted Spont Rate (/s)")
    ax.set_ylabel("Relative Threshold (dB)")
    ax.set_xlim(0.1, 150)
    ax.set_xticks([0.1, 1, 10, 100])
    ax.set_xticklabels(["0.1", "1", "10", "100"])
    fig.savefig(FIG_DIR / "fig_thresh_spont_2_relative.png", dpi=120)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
