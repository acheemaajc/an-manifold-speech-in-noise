"""Response of a single AN fiber to a CF tone (port of testANmodel_BEZ2018a.m).

A 1-kHz, 60 dB SPL tone burst (50 ms, 2.5 ms ramps, 10 ms onset delay) is
presented 100 times to a 1-kHz cat fiber with spont = 100 /s. Three figures:

1. stimulus, IHC potential and PSTH (onset peak followed by adaptation);
2. mean synaptic release rate, analytical mean and variance of the spike rate;
3. mean synaptic release rate, mean redocking time and mean relative
   refractory period (the adaptive redocking of Bruce, Erfani & Zilany 2018).
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import model_ihc, model_synapse, tone
from bez2018a.matlab_compat import matlab_round

FIG_DIR = Path(__file__).resolve().parent / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer stimulus repetitions")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--show", action="store_true", help="show the figures")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # model parameters
    CF = 1e3  # CF in Hz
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
    T = 50e-3  # stimulus duration in seconds
    rt = 2.5e-3  # rise/fall time in seconds
    ondelay = 10e-3

    # PSTH parameters
    nrep = 50 if args.quick else 100  # number of stimulus repetitions
    psthbinwidth = 1e-4  # binwidth in seconds
    psthbins = int(matlab_round(psthbinwidth * Fs))  # number of model samples per PSTH bin

    onbin = int(matlab_round(ondelay * Fs))
    tonepin = tone(F0, stimdb, T, Fs, rt)  # ramped tone
    pin = np.zeros(onbin + tonepin.size)
    pin[onbin:] = tonepin

    dt = 1 / Fs  # time step

    vihc = model_ihc(pin, CF, nrep, dt, 4 * T, cohc, cihc, species)
    psth, meanrate, varrate, synout, trd_vector, trel_vector = model_synapse(
        vihc, CF, nrep, dt, noise_type, implnt, spont, tabs, trel, expliketype, rng=rng)

    Psth = psth.reshape(-1, psthbins).sum(axis=1)
    simtime = psth.size / Fs
    tvect = np.arange(Psth.size) * psthbinwidth

    tt = np.arange(psth.size) / Fs

    px = np.zeros(psth.size)
    px[:pin.size] = pin

    # average over repetitions (MATLAB reshape(x, len/nrep, nrep) then mean over columns)
    Sout = synout.reshape(nrep, -1).mean(axis=0)
    T_rd = trd_vector.reshape(nrep, -1).mean(axis=0)
    T_rel = trel_vector.reshape(nrep, -1).mean(axis=0)

    xl = [math.ceil(tt[0] * 1e3), math.ceil(tt[-1] * 1e3)]
    FIG_DIR.mkdir(exist_ok=True)

    fig, axs = plt.subplots(3, 1, figsize=(7, 8), constrained_layout=True)
    axs[0].plot(tt * 1e3, px)
    axs[0].set_ylabel("Pressure (Pa)")
    axs[0].set_title("Acoustic Stimulus")
    axs[1].plot(tt * 1e3, vihc[:tt.size] * 1e3)
    axs[1].set_ylabel(r"$V_{ihc}$ (mV)")
    axs[1].set_title("IHC relative membrane potential")
    # estimated mean spike rate ('histc' bars: left edges at tvect)
    edges = np.append(tvect, tvect[-1] + psthbinwidth)
    axs[2].stairs(Psth / nrep / psthbinwidth, edges * 1e3, fill=True)
    axs[2].set_ylabel("Firing Rate (/s)")
    axs[2].set_title("PSTH")
    for ax in axs:
        ax.set_xlabel("Time (ms)")
        ax.set_xlim(xl)
    fig.savefig(FIG_DIR / "fig_an_model_1_psth.png", dpi=120)

    fig, axs = plt.subplots(3, 1, figsize=(7, 8), constrained_layout=True)
    axs[0].plot(tt * 1e3, Sout)
    axs[0].set_ylabel(r"$S_{out}$ (/s)")
    axs[0].set_title("Mean Synaptic Release Rate")
    axs[1].plot(tt * 1e3, meanrate)
    axs[1].set_ylabel("Mean Rate (/s)")
    axs[1].set_title("Mean of Spike Rate")
    axs[2].plot(tt * 1e3, varrate)
    axs[2].set_ylabel("Var Rate (/s)")
    axs[2].set_title("Variance in Spike Rate")
    for ax in axs:
        ax.set_xlabel("Time (ms)")
        ax.set_xlim(xl)
    fig.savefig(FIG_DIR / "fig_an_model_2_rates.png", dpi=120)

    fig, axs = plt.subplots(3, 1, figsize=(7, 8), constrained_layout=True)
    axs[0].plot(tt * 1e3, Sout)
    axs[0].set_ylabel(r"$S_{out}$ (/s)")
    axs[0].set_title("Mean Synaptic Release Rate")
    axs[1].plot(tt * 1e3, T_rd * 1e3)
    axs[1].set_ylabel(r"$\tau_{rd}$ (ms)")
    axs[1].set_title("Mean Synaptic Redocking Time")
    axs[2].plot(tt * 1e3, T_rel * 1e3)
    axs[2].set_ylabel(r"$t_{rel}$ (ms)")
    axs[2].set_title("Mean Relative Refractory Period")
    for ax in axs:
        ax.set_xlabel("Time (ms)")
        ax.set_xlim(xl)
    fig.savefig(FIG_DIR / "fig_an_model_3_redocking.png", dpi=120)

    print(f"simulated {simtime * 1e3:.0f} ms x {nrep} repetitions; "
          f"mean rate {psth.sum() / nrep / simtime:.1f} spikes/s")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
