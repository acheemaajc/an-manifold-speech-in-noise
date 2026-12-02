"""Analytical vs simulated spike-count mean and variance (port of testAnalyticalMeanVarCounts_BEZ2018a.m).

An 8-kHz, 20 dB SPL tone (250 ms, 25 ms onset delay) is presented 1000
times to an 8-kHz cat fiber with spont = 100 /s. For PSTH bin widths of
0.5, 5 and 50 ms, the across-trial mean and variance of the spike counts
(grey bars) are compared with the model's analytical estimates of the mean
(red) and variance (green; mean in blue) of the count, cf. Bruce, Erfani &
Zilany (2018), Hear. Res. 360:40-54.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import model_ihc, model_synapse, tone
from bez2018a.matlab_compat import matlab_round

FIG_DIR = Path(__file__).resolve().parent / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer trials")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--show", action="store_true", help="show the figures")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # model parameters
    CF = 8e3  # CF in Hz
    cohc = 1.0  # normal ohc function
    cihc = 1.0  # normal ihc function
    species = 1  # 1 for cat (2 for human with Shera et al. tuning; 3 for human with Glasberg & Moore tuning)
    noise_type = 1  # 1 for variable fGn; 0 for fixed (frozen) fGn
    spont = 100  # spontaneous firing rate
    tabs = 0.6e-3  # absolute refractory period
    trel = 0.6e-3  # baseline mean relative refractory period
    implnt = 0  # 0 for approximate or 1 for actual implementation of the power-law functions in the synapse
    expliketype = 1  # 1 for shifted softplus (preferred); 0 none; 2 shifted exponential; 3 shifted Boltzmann

    # stimulus parameters
    F0 = CF  # stimulus frequency in Hz
    Fs = 100e3  # sampling rate in Hz (must be 100, 200 or 500 kHz)
    T = 0.25  # stimulus duration in seconds
    rt = 2.5e-3  # rise/fall time in seconds
    stimdb = 20  # stimulus intensity in dB SPL

    # PSTH parameters
    nrep = 1  # number of stimulus repetitions
    psthbinwidths = np.array([5e-4, 5e-3, 5e-2])  # binwidth in seconds
    numpsthbinwidths = psthbinwidths.size
    trials = 100 if args.quick else 1000
    # trials = 10000  # higher number of trials gives more accurate estimates but takes longer to run

    ondelay = 25e-3
    onbin = int(matlab_round(ondelay * Fs))
    tonepin = tone(F0, stimdb, T, Fs, rt)  # ramped tone
    pin = np.zeros(onbin + tonepin.size)
    pin[onbin:] = tonepin

    vihc = model_ihc(pin, CF, nrep, 1 / Fs, 2 * T, cohc, cihc, species)

    psthbins = [int(matlab_round(bw * Fs)) for bw in psthbinwidths]  # model samples per PSTH bin
    timeout = np.arange(vihc.size) / Fs
    psthtime = [timeout[::nb] for nb in psthbins]  # time vector for each PSTH
    psths = [np.zeros((trials, t.size)) for t in psthtime]
    mrs = [np.zeros((trials, t.size)) for t in psthtime]
    vrs = [np.zeros((trials, t.size)) for t in psthtime]

    for lp in range(trials):
        print(f"lp = {lp + 1}/{trials}", flush=True)

        psth, meanrate, varrate, synout, trd_vector, trel_vector = model_synapse(
            vihc, CF, nrep, 1 / Fs, noise_type, implnt, spont, tabs, trel, expliketype, rng=rng)

        for binlp in range(numpsthbinwidths):
            nb = psthbins[binlp]
            psths[binlp][lp, :] = psth.reshape(-1, nb).sum(axis=1)  # spike count in each PSTH bin
            mrs[binlp][lp, :] = meanrate.reshape(-1, nb).mean(axis=1)  # mean theoretical rate in each bin
            vrs[binlp][lp, :] = varrate.reshape(-1, nb).mean(axis=1)  # mean theoretical variance in each bin

    FIG_DIR.mkdir(exist_ok=True)
    for binlp in range(numpsthbinwidths):
        bw = psthbinwidths[binlp]
        mrksize = 6 if bw > 10e-3 else 2
        t = psthtime[binlp]

        fig, axs = plt.subplots(2, 1, figsize=(7, 6), constrained_layout=True)
        edges = np.append(t, t[-1] + bw)  # 'histc' bars: left edges at t
        axs[0].stairs(psths[binlp].mean(axis=0), edges, fill=True, facecolor="0.8", edgecolor="k")
        axs[0].set_ylabel("E[count]")
        axs[0].set_xlabel("Time (s)")
        axs[0].plot(t + bw / 2, mrs[binlp].mean(axis=0) * bw, "ro", markerfacecolor="r",
                    markersize=mrksize, linewidth=1)
        axs[0].set_xlim(t[0], t[-1])
        axs[0].set_title(f"PSTH bin width = {bw * 1e3:.2g}ms")

        axs[1].stairs(psths[binlp].var(axis=0, ddof=1), edges, fill=True, facecolor="0.8", edgecolor="k")
        axs[1].set_xlabel("Time (s)")
        axs[1].set_ylabel("var[count]")
        axs[1].plot(t + bw / 2, vrs[binlp].mean(axis=0) * bw, "go", markerfacecolor="g",
                    markersize=mrksize, linewidth=1)
        axs[1].plot(t + bw / 2, mrs[binlp].mean(axis=0) * bw, "bo", markerfacecolor="b",
                    markersize=mrksize, linewidth=1)
        axs[1].set_xlim(t[0], t[-1])

        fig.savefig(FIG_DIR / f"fig_analytical_mean_var_counts_{bw * 1e3:g}ms.png", dpi=120)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
