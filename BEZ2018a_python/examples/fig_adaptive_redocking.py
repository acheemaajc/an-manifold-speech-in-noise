"""Adaptive redocking during a long tone (port of testAdaptiveRedocking_BEZ2018a.m).

A 5-kHz, 60 dB SPL tone (250 ms, 25 ms onset delay) is presented 1000 times
(one repetition per synapse call) to a 5-kHz cat fiber with spont = 100 /s.
Figures: the PSTH; the mean (+/- SD) synaptic redocking time over trials;
and the release rate S_out, redocking time and relative refractory period of
the first 50 trials. See Bruce, Erfani & Zilany (2018), Hear. Res. 360:40-54.

Only the data the figures use are kept (every 500th sample of the redocking
time for all trials and full traces for the first 50 trials) instead of the
full trials x samples arrays of the MATLAB script (~1.2 GB for 1000 trials).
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
    CF = 5e3  # CF in Hz
    spont = 100  # spontaneous firing rate
    tabs = 0.6e-3  # absolute refractory period
    trel = 0.6e-3  # baseline mean relative refractory period
    cohc = 1.0  # normal ohc function
    cihc = 1.0  # normal ihc function
    species = 1  # 1 for cat (2 for human with Shera et al. tuning; 3 for human with Glasberg & Moore tuning)
    noise_type = 1  # 1 for variable fGn; 0 for fixed (frozen) fGn
    implnt = 0  # 0 for approximate or 1 for actual implementation of the power-law functions in the synapse
    expliketype = 1  # 1 for shifted softplus (preferred); 0 none; 2 shifted exponential; 3 shifted Boltzmann

    # stimulus parameters
    stimdb = 60  # stimulus intensity in dB SPL
    F0 = CF  # stimulus frequency in Hz
    Fs = 100e3  # sampling rate in Hz (must be 100, 200 or 500 kHz)
    T = 0.25  # stimulus duration in seconds
    rt = 2.5e-3  # rise/fall time in seconds
    ondelay = 25e-3
    trials = 100 if args.quick else 1000

    # PSTH parameters
    nrep = 1  # number of stimulus repetitions
    psthbinwidth = 5e-4  # binwidth in seconds
    psthbins = int(matlab_round(psthbinwidth * Fs))  # number of model samples per PSTH bin

    onbin = int(matlab_round(ondelay * Fs))
    tonepin = tone(F0, stimdb, T, Fs, rt)  # ramped tone
    pin = np.zeros(onbin + tonepin.size)
    pin[onbin:] = tonepin

    dt = 1 / Fs  # time step

    vihc = model_ihc(pin, CF, nrep, dt, 2 * T, cohc, cihc, species)

    nkeep = min(50, trials)  # trials whose full traces are plotted
    nsamp = vihc.size
    sub = slice(0, None, 500)  # every 500th sample (5 ms)
    nsub = np.arange(nsamp)[sub].size

    synout_vectors = np.zeros((nkeep, nsamp))
    trel_vectors = np.zeros((nkeep, nsamp))
    trd_vectors_sub = np.zeros((trials, nsub))
    trd_means = np.zeros(trials)
    trd_stds = np.zeros(trials)
    nbins = nsamp // psthbins
    cnt = np.zeros((trials, nbins))
    sp = np.zeros((trials, nbins))

    for trial in range(trials):
        print(f"trial = {trial + 1}/{trials}", flush=True)

        psth, meanrate, varrate, synout, trd_vector, trel_vector = model_synapse(
            vihc, CF, nrep, dt, noise_type, implnt, spont, tabs, trel, expliketype, rng=rng)

        Psth = psth.reshape(-1, psthbins).sum(axis=1)

        cnt[trial, :] = np.cumsum(Psth)  # cumulative spike count in each trial
        sp[trial, :] = Psth
        trd_means[trial] = trd_vector.mean()
        trd_stds[trial] = trd_vector.std(ddof=1)
        trd_vectors_sub[trial, :] = trd_vector[sub]
        if trial < nkeep:
            trel_vectors[trial, :] = trel_vector
            synout_vectors[trial, :] = synout

    simtime = psth.size / Fs
    tvect = np.arange(nbins) * psthbinwidth
    tt = np.arange(nsamp) / Fs

    FIG_DIR.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    # estimated mean spike rate ('histc' bars: left edges at tvect)
    edges = np.append(tvect, tvect[-1] + psthbinwidth)
    ax.stairs(sp.sum(axis=0) / trials / psthbinwidth, edges, fill=True)
    ax.set_ylabel("Firing Rate (/s)")
    ax.set_xlabel("Time (s)")
    ax.set_title("PSTH")
    fig.savefig(FIG_DIR / "fig_adaptive_redocking_1_psth.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.errorbar(tt[sub], trd_vectors_sub.mean(axis=0) * 1e3, trd_vectors_sub.std(axis=0, ddof=1) * 1e3)
    ax.set_ylabel(r"$t_{rd}$ (ms)")
    ax.set_xlabel("Time (s)")
    fig.savefig(FIG_DIR / "fig_adaptive_redocking_2_trd.png", dpi=120)

    fig, axs = plt.subplots(3, 1, figsize=(7, 8), constrained_layout=True)
    axs[0].plot(tt, synout_vectors.T, linewidth=0.5)
    axs[0].set_ylabel(r"$S_{out}$ (/s)")
    axs[1].plot(tt[sub], trd_vectors_sub[:nkeep, :].T * 1e3)
    axs[1].set_ylabel(r"$\tau_{rd}$ (ms)")
    axs[2].plot(tt, trel_vectors.T * 1e3, linewidth=0.5)
    axs[2].set_ylabel(r"$t_{rel}$ (ms)")
    axs[2].set_xlabel("Time (s)")
    fig.savefig(FIG_DIR / "fig_adaptive_redocking_3_traces.png", dpi=120)

    print(f"{trials} trials of {simtime:.2f} s; mean t_rd {trd_means.mean() * 1e3:.3f} ms "
          f"(within-trial SD {trd_stds.mean() * 1e3:.3f} ms)")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
