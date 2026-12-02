"""Fano factor of spontaneous activity vs counting time (port of testFanoFactor_BEZ2018a.m).

Spontaneous spike trains (25 s, 1.5-kHz cat fiber, spont = 50 /s) are
counted in windows T from 1 ms to 10 s. The Fano factor F(T) grows with T
because of the fractional Gaussian noise in the synapse (long-range
dependence, cf. Teich 1989 and Fig. 6 of Zilany et al. 2009); shuffling the
ISIs (dashed lines) removes this and keeps F(T) near or below 1.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import model_ihc, model_synapse, tone
from bez2018a.matlab_compat import matlab_round

FIG_DIR = Path(__file__).resolve().parent / "figures"
EPS = np.finfo(float).eps


def matlab_var(x):
    """MATLAB std(x)^2: N-1 normalisation, and 0 for a single value."""
    return np.var(x, ddof=1) if x.size > 1 else 0.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="shorter spike trains, fewer trials")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--show", action="store_true", help="show the figure")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # model fiber parameters
    CF = 1.5e3  # CF in Hz
    spont = 50  # spontaneous firing rate
    tabs = 0.6e-3  # absolute refractory period
    trel = 0.6e-3  # baseline mean relative refractory period
    cohc = 1.0  # normal ohc function
    cihc = 1.0  # normal ihc function
    species = 1  # 1 for cat (2 for human with Shera et al. tuning; 3 for human with Glasberg & Moore tuning)
    noise_type = 1  # 1 for variable fGn; 0 for fixed (frozen) fGn
    implnt = 0  # 0 for approximate or 1 for actual implementation of the power-law functions in the synapse
    expliketype = 1  # 1 for shifted softplus (preferred); 0 none; 2 shifted exponential; 3 shifted Boltzmann

    # stimulus parameters
    F0 = CF  # stimulus frequency in Hz
    Fs = 100e3  # sampling rate in Hz (must be 100, 200 or 500 kHz)
    T = 5 if args.quick else 25  # stimulus duration in seconds
    rt = 2.5e-3  # rise/fall time in seconds

    stimdb = -np.inf  # stimulus intensity in dB SPL; set to -inf to get spont activity

    trials = 3 if args.quick else 10

    numTs = 14
    dt = 1 / Fs
    Ts = np.logspace(np.log10(1e-3), np.log10(10), numTs)
    Ts = matlab_round(Ts / dt) * dt

    Ft = np.zeros((trials, numTs))
    Ft_shuf = np.zeros((trials, numTs))
    meanrate = np.zeros((trials, numTs))

    # PSTH parameters
    nrep = 1  # number of stimulus repetitions

    pin = tone(F0, stimdb, T, Fs, rt)  # silence for stimdb = -inf

    vihc = model_ihc(pin, CF, nrep, 1 / Fs, 2 * T, cohc, cihc, species)

    for trial in range(trials):
        print(f"trial = {trial + 1}/{trials}", flush=True)

        psth = model_synapse(vihc, CF, nrep, 1 / Fs, noise_type, implnt, spont, tabs, trel,
                             expliketype, rng=rng).psth

        # Shuffle the ISIs and rebuild a spike train. ISIs are kept in samples
        # (MATLAB works with times in s and bins them back with histc).
        spike_samples = np.flatnonzero(psth)
        ISIs = np.diff(spike_samples)
        ISIs_shuf = ISIs[rng.permutation(ISIs.size)]
        spiketimes_shuf = np.cumsum(ISIs_shuf)
        psth_shuf = np.bincount(spiketimes_shuf, minlength=psth.size)[:psth.size].astype(float)

        for Tlp in range(numTs):
            psthbinwidth = Ts[Tlp]
            psthbins = int(matlab_round(psthbinwidth * Fs))  # number of time bins per PSTH bin
            numPsthbins = psth.size // psthbins

            Psth = psth[:psthbins * numPsthbins].reshape(numPsthbins, psthbins).sum(axis=1)
            Psth_shuf = psth_shuf[:psthbins * numPsthbins].reshape(numPsthbins, psthbins).sum(axis=1)

            Ft[trial, Tlp] = matlab_var(Psth) / (np.mean(Psth) + EPS)
            Ft_shuf[trial, Tlp] = matlab_var(Psth_shuf) / (np.mean(Psth_shuf) + EPS)
            meanrate[trial, Tlp] = np.mean(Psth) / Ts[Tlp]

    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.loglog(Ts * 1e3, Ft.T)  # Fano factor curve for each trial
    ax.loglog(Ts * 1e3, Ft.mean(axis=0), "k-", linewidth=2)  # mean Fano factor curve
    ax.set_prop_cycle(None)
    ax.loglog(Ts * 1e3, Ft_shuf.T, "--")  # Fano factor curves for the shuffled ISIs
    ax.loglog(Ts * 1e3, Ft_shuf.mean(axis=0), "k--", linewidth=2)  # mean for the shuffled ISIs
    ax.set_ylabel("F(T)")
    ax.set_xlabel("T (ms)")
    ax.set_xlim(1e0, 1e4)
    ax.set_ylim(0.2, 10)

    print(f"mean rate: {meanrate.mean():.1f} spikes/s")
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "fig_fano_factor.png", dpi=120)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
