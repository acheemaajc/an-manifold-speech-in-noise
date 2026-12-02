"""Period histograms and instantaneous I/O functions (port of testPeriodhistogram_IO_Horst_BEZ2018a.m).

A low-frequency tone near CF (example high-spont fiber: 600 Hz tone, CF 591
Hz, spont 37 /s; 1 s tone + 0.5 s silence, 400 repetitions) is presented at
-20 to 60 dB SPL. For each level the period histogram is computed and
shifted into sine phase, giving the instantaneous rate vs instantaneous
pressure (I/O) functions, the mean rate and the synchronization index, cf.
Horst et al. (2018) and Bruce, Buller & Zilany (Acoustics 2023), which
introduced the shifted-softplus IHC -> synapse mapping (expliketype).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import model_ihc, model_synapse
from bez2018a.matlab_compat import matlab_round

FIG_DIR = Path(__file__).resolve().parent / "figures"

EXPLIKE_NAMES = {1: "softplus", 0: "no exp-like func", 2: "true exp", 3: "Boltzmann"}

# Example fibers: stimulus frequency (Hz), CF (Hz), spont rate (spikes/s)
FIBERS = {
    "HSR": (600, 591, 37),  # example high spont rate fiber
    "MSR": (700, 700, 12),  # example medium spont rate fiber
    "LSR": (550, 550, 0.1),  # example low spont rate fiber
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer stimulus repetitions")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--show", action="store_true", help="show the figures")
    parser.add_argument("--expliketype", type=int, default=1, choices=[0, 1, 2, 3],
                        help="IHC -> synapse mapping: 1 softplus (default), 0 none, 2 exp, 3 Boltzmann")
    parser.add_argument("--spont", default="HSR", choices=list(FIBERS), help="fiber spont-rate class")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # parameters to explore
    expliketype = args.expliketype  # type of exponential-like function in the IHC -> synapse mapping
    spontstr = args.spont  # 'HSR' for high spont; 'MSR' for medium spont; 'LSR' for low spont
    stimdbs = np.arange(-20, 61, 20)  # stimulus levels in dB SPL
    numdbs = stimdbs.size  # number of stimulation levels

    explikestr = EXPLIKE_NAMES[expliketype]
    F0, CF, spont = FIBERS[spontstr]

    # further stimulus parameters
    Fs = 100e3  # sampling rate in Hz (must be 100, 200 or 500 kHz)
    stimdur = 1  # stimulus duration in seconds
    stimpts = int(matlab_round(stimdur * Fs))  # stimulus duration in samples
    restdur = 0.5  # inter-stimulus silence duration in seconds
    sim_dur = stimdur + restdur  # total simulation duration in seconds
    nrep_stim = 40 if args.quick else 400  # number of stimulus repetitions

    rt = 5e-3  # rise/fall time in seconds
    irpts = int(matlab_round(rt * Fs))  # rise/fall time in samples
    t = np.arange(stimpts) / Fs  # time array for one repetition in seconds
    T0 = 1 / F0  # stimulus period in seconds

    # further AN model parameters
    tabs = 0.7e-3  # absolute refractory period in seconds
    trel = 0.7e-3  # relative refractory period in seconds
    cohc = 1.0  # ohc function; 1 = normal
    cihc = 1.0  # ihc function; 1 = normal
    species = 1  # 1 for cat (2 for human with Shera et al. tuning; 3 for human with Glasberg & Moore tuning)
    noise_type = 1  # 1 for variable fGn (0 for fixed fGn)
    implnt = 0  # 0 for approximate or 1 for actual implementation of the power-law functions in the synapse

    # period histogram parameters
    num_phbins = 32  # number of time bins in the period histogram
    phbinwidth = 1 / F0 / num_phbins  # binwidth in seconds
    t_st = 10e-3  # start time of analysis window for psth
    ind_st = int(matlab_round(t_st * Fs))  # (1-based) index to start of analysis window
    t_end = np.floor((stimdur - 20e-3) / T0) * T0 + t_st  # end time; integer multiple of the period
    ind_end = int(matlab_round(t_end * Fs))  # (1-based) index to end of analysis window

    # generate stimulus waveform (0 dB SPL; scaled for each level below)
    pin = np.sqrt(2) * 20e-6 * np.sin(2 * np.pi * F0 * t)  # unramped stimulus
    pin[:irpts] = pin[:irpts] * np.arange(irpts) / irpts  # apply onset ramp
    pin[stimpts - irpts - 1:stimpts] = pin[stimpts - irpts - 1:stimpts] * np.arange(irpts, -1, -1) / irpts  # offset ramp

    stim_ph = np.zeros((numdbs, num_phbins))  # stimulus waveform over one period
    periodhistograms = np.zeros((numdbs, num_phbins))
    periodhistograms_scaled = np.zeros((numdbs, num_phbins))

    meanrates = np.zeros(numdbs)  # mean rate at each stimulus level
    SIs = np.zeros(numdbs)  # synchronization index at each stimulus level
    numspikes = np.zeros(numdbs)  # number of spikes in the period histogram at each level
    vihcmaxs = np.zeros(numdbs)  # maximum vihc at each level
    phasediffs = np.zeros(numdbs)  # phase difference between period histogram and sine phase
    shiftvals = np.zeros(numdbs, dtype=int)  # shift bringing the period histogram to sine phase

    phasevals = np.arange(num_phbins) / num_phbins * (2 * np.pi)  # phase (rad) of each period histogram bin
    k = np.arange(1, num_phbins + 1)

    ncol = int(np.ceil(numdbs / 2))
    fig_ph, axs_ph = plt.subplots(2, ncol, figsize=(4 * ncol, 7), constrained_layout=True, squeeze=False)
    fig_io, ax_io = plt.subplots(figsize=(6, 4.5), constrained_layout=True)

    for dblp in range(numdbs):
        print(f"Run {dblp + 1}/{numdbs}", flush=True)

        stimdb = stimdbs[dblp]  # stimulus level for this loop

        vihc = model_ihc(pin * 10 ** (stimdb / 20), CF, nrep_stim, 1 / Fs, sim_dur, cohc, cihc, species)
        vihcmaxs[dblp] = np.max(np.abs(vihc))

        psth = model_synapse(vihc, CF, nrep_stim, 1 / Fs, noise_type, implnt, spont, tabs, trel,
                             expliketype, rng=rng).psth  # summed over repetitions
        del vihc

        # MATLAB psth(ind_st:ind_end), 1-based inclusive
        psth_ph_prep = psth[ind_st - 1:ind_end]
        meanrates[dblp] = psth_ph_prep.sum() / (t_end - t_st) / nrep_stim

        tpsth_ph_prep = np.arange(psth_ph_prep.size) / Fs  # time of each PSTH bin in the window
        # period histogram bin of each PSTH bin (1-based); wrap the bins past the end due to rounding
        phbin = matlab_round(np.fmod(2 * np.pi * F0 * tpsth_ph_prep, 2 * np.pi) / (2 * np.pi * F0)
                             / phbinwidth).astype(int) + 1
        phbin = np.where(phbin > num_phbins, np.mod(phbin, num_phbins), phbin)
        periodhistograms[dblp, :] = np.bincount(phbin - 1, weights=psth_ph_prep, minlength=num_phbins)

        # synchronization index from sine and cosine phase components
        SI_sin = periodhistograms[dblp, :] @ np.sin(2 * np.pi * k / num_phbins)
        SI_cos = periodhistograms[dblp, :] @ np.cos(2 * np.pi * k / num_phbins)
        SI_sin = SI_sin / periodhistograms[dblp, :].sum()
        SI_cos = SI_cos / periodhistograms[dblp, :].sum()
        SIs[dblp] = np.sqrt(SI_sin ** 2 + SI_cos ** 2)

        numspikes[dblp] = periodhistograms[dblp, :].sum()

        ph_ph = np.unwrap(np.angle(np.fft.fft(periodhistograms[dblp, :])))  # phase of the period histogram

        # stimulus at sine phase for each period histogram bin in millipascal
        stim_ph[dblp, :] = np.sqrt(2) * 1e3 * 20e-6 * 10 ** (stimdb / 20) * np.sin(phasevals)
        ph_st = np.unwrap(np.angle(np.fft.fft(stim_ph[dblp, :])))  # phase of the stimulus

        phasediffs[dblp] = ph_ph[1] - ph_st[1]  # phase difference at the fundamental
        shiftvals[dblp] = int(matlab_round(phasediffs[dblp] / phasevals[1]))  # number of bins to shift

        # scale the period histogram to spikes/s
        periodhistograms_scaled[dblp, :] = periodhistograms[dblp, :] / nrep_stim / ((t_end - t_st) / num_phbins)
        shifted = np.roll(periodhistograms_scaled[dblp, :], shiftvals[dblp])  # MATLAB circshift

        ax = axs_ph.flat[dblp]
        ax.bar(phasevals, shifted, width=0.8 * phasevals[1])
        ax.set_xlabel("Phase (rad)")
        ax.set_ylabel("Instantaneous Rate (spikes/s)")
        ax.set_title(f"{explikestr}; {spontstr}; {stimdb:g} dB SPL; {numspikes[dblp]:g} spikes", fontsize=9)
        phmax = periodhistograms_scaled[dblp, :].max()
        phmin = periodhistograms_scaled[dblp, :].min()
        ax.plot(phasevals, (phmax - phmin) / 2 * (1 + np.sin(phasevals)) + phmin)

        ax_io.scatter(stim_ph[dblp, :], shifted, facecolors="none", edgecolors=f"C{dblp}",
                      label=f"{stimdb:3d} dB SPL")

    for ax in axs_ph.flat[numdbs:]:
        ax.set_visible(False)

    ax_io.set_xlabel("Instantaneous Pressure (mPa)")
    ax_io.set_ylabel("Instantaneous Rate (spikes/s)")
    ax_io.set_title(f"{explikestr}; {spontstr}")
    ax_io.legend(loc="upper left")

    fig_rate, ax_si = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax_rate = ax_si.twinx()  # MATLAB yyaxis right
    ax_rate.plot(stimdbs, meanrates, color="C1")
    ax_rate.set_ylabel("Mean rate (spikes/s)", color="C1")
    ax_si.plot(stimdbs, SIs, color="C0")
    ax_si.set_ylim(0, 1)
    ax_si.set_ylabel("SI", color="C0")
    ax_si.set_xlabel("Simulus Level (dB SPL)")
    ax_si.set_title(f"{explikestr}; {spontstr}")

    for db, r, si in zip(stimdbs, meanrates, SIs):
        print(f"{db:4d} dB SPL: mean rate {r:6.1f} spikes/s, SI {si:.3f}")

    FIG_DIR.mkdir(exist_ok=True)
    fig_ph.savefig(FIG_DIR / "fig_periodhistogram_io_horst_1_period_histograms.png", dpi=120)
    fig_io.savefig(FIG_DIR / "fig_periodhistogram_io_horst_2_io.png", dpi=120)
    fig_rate.savefig(FIG_DIR / "fig_periodhistogram_io_horst_3_rate_si.png", dpi=120)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
