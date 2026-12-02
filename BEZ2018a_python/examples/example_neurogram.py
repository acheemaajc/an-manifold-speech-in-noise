"""Spectrogram and neurograms of a speech token (port of example_neurogram_code.m).

The bundled sentence ``assets/defineit.wav`` is presented at 70 dB SPL to a
human (Shera et al. 2002 tuning) AN population with a flat 0 dB HL audiogram.
Two figures compare the stimulus spectrogram with the mean-rate (MR) and the
fine-timing (FT) neurograms summed over the LS, MS and HS fibers.

Differences from the MATLAB example: it used a user-specific music file and
the old ``generate_neurogram`` interface, which also returned a synaptic
output (S_out) neurogram; that third figure is dropped because the current
generator has no S_out neurogram.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import default_cfs, generate_neurogram
from bez2018a.matlab_compat import matlab_round
from bez2018a.plotting import plot_neurogram
from bez2018a.stimuli import load_stimulus

FIG_DIR = Path(__file__).resolve().parent / "figures"
WAV_PATH = Path(__file__).resolve().parents[1] / "assets" / "defineit.wav"


def specgram(x, nfft, fs, noverlap):
    """MATLAB ``specgram(x, nfft, fs, nfft, noverlap)`` (Hann window, one-sided)."""
    window = np.hanning(nfft + 2)[1:-1]  # MATLAB hanning(n): symmetric, no zero end points
    step = nfft - noverlap
    ncol = (x.size - noverlap) // step
    frames = np.stack([x[i * step:i * step + nfft] * window for i in range(ncol)], axis=1)
    s = np.fft.fft(frames, axis=0)[:nfft // 2 + 1, :]
    f = np.arange(nfft // 2 + 1) * fs / nfft
    t = np.arange(ncol) * step / fs
    return s, f, t, window


def plot_spectrogram(ax, stim, fs_stim, t_end, winlen, stimdb, fmax_khz, title):
    """Spectrogram in dB SPL, as plotted in the MATLAB examples. Returns the x limits."""
    # pad with eps to the length of the neural response
    npad = max(int(matlab_round(t_end * fs_stim)) - stim.size, 0)
    x = np.concatenate([stim, np.finfo(float).eps * np.ones(npad)])
    s, f, t, window = specgram(x, winlen, fs_stim, int(0.25 * winlen))
    with np.errstate(divide="ignore"):
        spl_db = 20 * np.log10(np.abs(s) / window.sum() * np.sqrt(2) / 20e-6)
    dt, df = t[1] - t[0], f[1] - f[0]
    extent = [t[0] - dt / 2, t[-1] + dt / 2, (f[0] - df / 2) / 1e3, (f[-1] + df / 2) / 1e3]
    im = ax.imshow(spl_db, aspect="auto", origin="lower", extent=extent, interpolation="nearest",
                   vmin=stimdb - 80, vmax=stimdb)
    cb = ax.figure.colorbar(im, ax=ax)
    cb.set_label("SPL")
    ax.set_ylim(0, fmax_khz)
    ax.set_xlabel("Time")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_title(title)
    return extent[:2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="15 instead of 50 CFs")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes over CFs (-1: all cores)")
    parser.add_argument("--show", action="store_true", help="show the figures")
    return parser.parse_args()


def main():
    args = parse_args()

    # Set audiogram
    ag_fs = [125, 250, 500, 1e3, 2e3, 4e3, 8e3]
    ag_dbloss = [0, 0, 0, 0, 0, 0, 0]  # normal hearing

    # Set audiogram
    ag_fs = [125, 250, 500, 1e3, 2e3, 4e3, 8e3, 10e3, 12e3, 16e3]
    ag_dbloss = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # example high-freq hearing loss (here flat 0 dB)

    species = 2  # human cochlear tuning (Shera et al., 2002)

    stimdb = 70  # speech level in dB SPL
    stim, fs_stim = load_stimulus(WAV_PATH, db_spl=stimdb)  # scaled to stimdb (RMS, in Pa)

    CFs = default_cfs(15) if args.quick else default_cfs()  # 50 CFs from 125 Hz to 16 kHz
    ng = generate_neurogram(stim, fs_stim, species, ag_fs, ag_dbloss, CFs=CFs,
                            seed=args.seed, n_jobs=args.jobs, verbose=True)
    neurogram_ft, neurogram_mr = ng.ft_total, ng.mr_total
    t_ft, t_mr, CFs = ng.t_ft, ng.t_mr, ng.CFs
    print(f"MR neurogram max {neurogram_mr.max():.1f}, FT neurogram max {neurogram_ft.max():.1f}")

    winlen = 1024  # window length for the spectrogram analyses
    fmax_khz = min(CFs.max() / 1e3, fs_stim / 2e3)
    FIG_DIR.mkdir(exist_ok=True)

    for kind, t, neurogram, clim, title in [
            ("mr", t_mr, neurogram_mr, (0, 80), "Mean-rate Neurogram"),
            ("ft", t_ft, neurogram_ft, (0, 20), "Fine-timing Neurogram")]:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), constrained_layout=True)
        xl = plot_spectrogram(ax1, stim, fs_stim, t_mr[-1], winlen, stimdb, fmax_khz, "Spectrogram")
        plot_neurogram(t, CFs, neurogram, ax=ax2, vmin=clim[0], vmax=clim[1])
        ax2.set_title(title)
        ax2.set_xlim(xl)
        fig.savefig(FIG_DIR / f"example_neurogram_{kind}.png", dpi=120)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
