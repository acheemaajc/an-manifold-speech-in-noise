"""Spike-count standard deviation vs mean for noise stimuli (port of testStdMean4SpikeTrainsYandB_BEZ2018a.m).

White Gaussian noise (2 s, 10 ms ramps, 0-60 dB SPL) is presented 50 times
to LS, MS and HS fibers at 10 CFs (300 Hz - 20 kHz, cat). Spike counts in a
200-ms window late in the response (1.65 - 1.85 s) give the SD vs mean
relationship (Poisson: solid line), cf. Fig. 6a of Young & Barta (1986).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import get_an_population, model_ihc, model_synapse
from bez2018a.matlab_compat import matlab_round

FIG_DIR = Path(__file__).resolve().parent / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer CFs, fibers, levels and trials")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--show", action="store_true", help="show the figure")
    return parser.parse_args()


def rms(x):
    return np.sqrt(np.mean(x ** 2))


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    if args.quick:
        numcfs = 3
        numsponts = [1, 1, 2]
        stimdbs = np.arange(0, 61, 10)
        trials = 10
    else:
        numcfs = 10
        numsponts = [2, 2, 6]
        stimdbs = np.arange(0, 61, 5)
        trials = 50
    CFs = np.logspace(np.log10(300), np.log10(20e3), numcfs)  # CF in Hz

    # ANpopulation.mat (23 LS, 23 MS, 55 HS) is regenerated if it is too small
    pop = get_an_population(numcfs, numsponts, path="23_23_55", rng=rng)

    numstims = stimdbs.size

    cohc = 1.0  # normal ohc function
    cihc = 1.0  # normal ihc function
    species = 1  # 1 for cat (2 for human with Shera et al. tuning; 3 for human with Glasberg & Moore tuning)
    implnt = 0  # 0 for approximate or 1 for actual implementation of the power-law functions in the synapse
    noise_type = 1  # 1 for variable fGn; 0 for fixed (frozen) fGn
    expliketype = 1  # 1 for shifted softplus (preferred); 0 none; 2 shifted exponential; 3 shifted Boltzmann
    Fs = 100e3  # sampling rate in Hz (must be 100, 200 or 500 kHz)

    # stimulus parameters
    T = 2  # stimulus duration in seconds
    rt = 10e-3  # rise/fall time in seconds

    # PSTH parameters
    nrep = 1  # number of stimulus repetitions
    psthbinwidth = 1.25e-3  # binwidth in seconds
    psthbins = int(matlab_round(psthbinwidth * Fs))  # number of model samples per PSTH bin

    mxpts = int(round(T * Fs))  # number of samples in the stimulus
    irpts = int(matlab_round(rt * Fs))

    nfib = sum(numsponts)
    cnt_noise = np.zeros((numcfs, nfib, numstims, trials))

    for cflp in range(numcfs):
        CF = CFs[cflp]
        sponts, tabss, trels = pop.concat(cflp, numsponts)

        for spontlp in range(nfib):
            spont = sponts[spontlp]
            tabs = tabss[spontlp]
            trel = trels[spontlp]

            for stimlp in range(numstims):
                stimdb = stimdbs[stimlp]

                pin = rng.standard_normal(mxpts)  # white Gaussian noise stimulus
                pin = 20e-6 * 10 ** (stimdb / 20) * pin / rms(pin)  # unramped stimulus
                pin[:irpts] = pin[:irpts] * np.arange(irpts) / irpts
                pin[mxpts - irpts - 1:mxpts] = pin[mxpts - irpts - 1:mxpts] * np.arange(irpts, -1, -1) / irpts

                vihc = model_ihc(pin, CF, nrep, 1 / Fs, T, cohc, cihc, species)

                for trial in range(trials):
                    print(f"cflp = {cflp + 1}/{numcfs}; spontlp = {spontlp + 1}/{nfib}; "
                          f"stimlp = {stimlp + 1}/{numstims}; trial = {trial + 1}/{trials}", flush=True)

                    psth = model_synapse(vihc, CF, nrep, 1 / Fs, noise_type, implnt, spont, tabs, trel,
                                         expliketype, rng=rng).psth
                    Psth = psth.reshape(-1, psthbins).sum(axis=1)

                    tvect = np.arange(Psth.size) * psthbinwidth
                    tstart = np.flatnonzero(tvect >= 1.650)[0]
                    tend = np.flatnonzero(tvect >= 1.850)[0]

                    # spike count in the 200-ms window (inclusive of both end bins, as in MATLAB)
                    cnt_noise[cflp, spontlp, stimlp, trial] = Psth[tstart:tend + 1].sum()

    mean_cnt = cnt_noise.mean(axis=3)
    std_cnt = cnt_noise.std(axis=3, ddof=1)

    n1, n2 = numsponts[0], numsponts[0] + numsponts[1]
    mean_cnt_LS, std_cnt_LS = mean_cnt[:, :n1, :], std_cnt[:, :n1, :]
    mean_cnt_MS, std_cnt_MS = mean_cnt[:, n1:n2, :], std_cnt[:, n1:n2, :]
    mean_cnt_HS, std_cnt_HS = mean_cnt[:, n2:, :], std_cnt[:, n2:, :]

    m = np.linspace(0, 40, 100)
    s = np.sqrt(m)

    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    sel = mean_cnt_LS < 35
    ax.plot(mean_cnt_LS[sel], std_cnt_LS[sel], "k^", markersize=4, markerfacecolor="none")
    sel = mean_cnt_MS < 35
    ax.plot(mean_cnt_MS[sel], std_cnt_MS[sel], "ks", markersize=4, markerfacecolor="none")
    sel = mean_cnt_HS < 35
    ax.plot(mean_cnt_HS[sel], std_cnt_HS[sel], "kx", markersize=6)
    ax.plot(m, s, "k-")
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 6)
    ax.set_xlabel("Mean spike count for 200ms")
    ax.set_ylabel("Standard deviation in spike count for 200ms")
    ax.set_title("Cf. Fig. 6a of Young and Barta (1986)")
    ax.grid(True)

    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "fig_std_mean_spike_trains_yandb.png", dpi=120)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
