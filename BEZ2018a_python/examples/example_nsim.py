"""Neurogram similarity (NSIM) of speech in noise (port of example_nsim_code.m).

The bundled sentence ``assets/defineit.wav`` at 65 dB SPL in quiet (normal
hearing, "reference") is compared with the same sentence in white noise at
0 dB SNR ("test"; normal-hearing audiogram), using the NSIM of Hines &
Harte (Speech Comm. 2010, 2012) on the mean-rate (MR) and fine-timing (FT)
neurograms, with the scaling of Wirtzfeld et al. (JARO 2017). The figure
shows both spectrograms and the MR and FT neurograms.

Differences from the MATLAB example: it used a user-specific audio file and
the old ``generate_neurogram`` interface (whose S_out neurogram is unused
here); the summed LS+MS+HS neurograms are used. The MATLAB script plotted
the reference FT neurogram in the "test" panel by mistake; the test FT
neurogram is plotted here.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import default_cfs, generate_neurogram, mssim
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
    ax.set_ylabel("Frequency (kHz)")
    ax.set_title(title)
    return extent[:2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="15 instead of 50 CFs")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes over CFs (-1: all cores)")
    parser.add_argument("--show", action="store_true", help="show the figure")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # Set "reference" audiogram
    ag_fs_ref = [0, 20e3]
    ag_dbloss_ref = [0, 0]  # normal hearing

    # Set "test" audiogram
    ag_fs_test = [125, 250, 500, 1e3, 2e3, 4e3, 8e3]
    ag_dbloss_test = [0, 0, 0, 0, 0, 0, 0]  # normal hearing

    species = 2

    # NSIM parameters
    weights = {"alpha": 1.0, "beta": 0.0, "gamma": 1.0}
    window_type = 0
    win3x3 = np.ones((3, 3))

    stimdb = 65  # speech level in dB SPL
    SNR = 0  # in dB
    # SNR = np.inf  # in dB; inf -> no background noise

    refstim, fs_stim = load_stimulus(WAV_PATH, db_spl=stimdb)  # scaled to stimdb (RMS, in Pa)
    noisestim = rng.standard_normal(refstim.size) * np.sqrt(np.mean(refstim ** 2)) * 10 ** (-SNR / 20)

    teststim = refstim + noisestim

    CFs = default_cfs(15) if args.quick else default_cfs()  # 50 CFs from 125 Hz to 16 kHz
    # independent spike-generator streams for the two simulations (rep 0 and 1)
    ng_ref = generate_neurogram(refstim, fs_stim, species, ag_fs_ref, ag_dbloss_ref, CFs=CFs,
                                seed=args.seed, rep=0, n_jobs=args.jobs, verbose=True)
    ng_test = generate_neurogram(teststim, fs_stim, species, ag_fs_test, ag_dbloss_test, CFs=CFs,
                                 seed=args.seed, rep=1, n_jobs=args.jobs, verbose=True)
    neurogram_ft_ref, neurogram_mr_ref = ng_ref.ft_total, ng_ref.mr_total
    neurogram_ft_test, neurogram_mr_test = ng_test.ft_total, ng_test.mr_total
    t_ft, t_mr, CFs = ng_test.t_ft, ng_test.t_mr, ng_test.CFs

    response_endtime = refstim.size / fs_stim + 10e-3  # end time of the neural response to the stimulus
    ind_mr = int(np.argmin(np.abs(t_mr - response_endtime)))  # corresponding index in the MR neurogram
    ind_ft = int(np.argmin(np.abs(t_ft - response_endtime)))  # corresponding index in the FT neurogram

    # Scaling method used by Hines and Harte (Speech Comm 2010, 2012)
    # scl_mr = 255 / neurogram_mr_ref[:, :ind_mr + 1].max()
    # scl_ft = 255 / neurogram_ft_ref[:, :ind_ft + 1].max()

    # New scaling method developed by M. R. Wirtzfeld (see Wirtzfeld et al., JARO 2017)
    scl_mr = 1 / 50 / t_mr[1]
    scl_ft = 1 / 50 / t_ft[1]

    # MATLAB neurogram(:, 1:ind) -> [:, :ind + 1]
    NSIM_MR, ssim_mr = mssim(scl_mr * neurogram_mr_ref[:, :ind_mr + 1], scl_mr * neurogram_mr_test[:, :ind_mr + 1],
                             weights, win3x3, window_type)
    NSIM_FT, ssim_ft = mssim(scl_ft * neurogram_ft_ref[:, :ind_ft + 1], scl_ft * neurogram_ft_test[:, :ind_ft + 1],
                             weights, win3x3, window_type)

    print(f"NSIM_MR = {NSIM_MR:.4f}")
    print(f"NSIM_FT = {NSIM_FT:.4f}")

    winlen = 256  # window length for the spectrogram analyses
    fmax_khz = min(CFs.max() / 1e3, fs_stim / 2e3)

    fig, axs = plt.subplots(3, 2, figsize=(14, 10), constrained_layout=True)
    xl = plot_spectrogram(axs[0, 0], refstim, fs_stim, t_mr[-1], winlen, stimdb, fmax_khz,
                          "Reference Stimulus Spectrogram")
    axs[0, 0].set_xlabel("Time")
    plot_spectrogram(axs[0, 1], teststim, fs_stim, t_mr[-1], winlen, stimdb, fmax_khz,
                     "Test Stimulus Spectrogram")
    axs[0, 1].set_xlabel("Time (s)")
    axs[0, 1].set_xlim(xl)

    panels = [
        (axs[1, 0], t_mr, neurogram_mr_ref, (0, 80), "Mean-rate Neurogram for Reference Stimulus"),
        (axs[1, 1], t_mr, neurogram_mr_test, (0, 80), f"Mean-rate Neurogram for Test Stimulus: NSIM_MR = {NSIM_MR:.4g}"),
        (axs[2, 0], t_ft, neurogram_ft_ref, (0, 20), "Fine-timing Neurogram for Reference Stimulus"),
        (axs[2, 1], t_ft, neurogram_ft_test, (0, 20), f"Fine-timing Neurogram for Test Stimulus: NSIM_FT = {NSIM_FT:.4g}"),
    ]
    for ax, t, neurogram, clim, title in panels:
        plot_neurogram(t, CFs, neurogram, ax=ax, vmin=clim[0], vmax=clim[1])
        ax.set_title(title)
        ax.set_xlim(xl)

    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "example_nsim.png", dpi=110)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
