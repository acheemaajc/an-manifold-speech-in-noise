"""Stimulus preparation used by the project pipeline (``wrapper_for_project.m``).

Loading and calibrating WAV files, and padding all tokens to a common length
with silence or with background noise matched in spectrum and level.
"""

import re

import numpy as np
from scipy import linalg, signal

from .matlab_compat import resample

SPL_PATTERN = re.compile(r"_(\d+(?:\.\d+)?)SPL")


def spl_from_name(name):
    """Presentation level in dB SPL encoded in a file name (``..._65.07SPL``)."""
    m = SPL_PATTERN.search(name)
    if m is None:
        raise ValueError(f"No SPL found in filename: {name}")
    return float(m.group(1))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def calibrate(x, db_spl):
    """Scale ``x`` to an RMS level of ``db_spl`` dB SPL (re 20 uPa), in Pa."""
    return x / rms(x) * 20e-6 * 10 ** (db_spl / 20)


def load_stimulus(path, db_spl=None, target_fs=None):
    """Read a WAV file (first channel), calibrate it in Pa and resample.

    ``db_spl`` defaults to the level in the file name.
    """
    import soundfile as sf

    x, fs = sf.read(str(path), always_2d=True)
    x = x[:, 0]
    if db_spl is None:
        db_spl = spl_from_name(str(path))
    x = calibrate(x, db_spl)
    if target_fs is not None and fs != target_fs:
        x = resample(x, target_fs, fs)
        fs = target_fs
    return x, fs


def name_seed(name):
    """Stable per-token seed from a file name (same formula as the MATLAB wrapper)."""
    codes = np.array([ord(c) for c in name], dtype=float)
    return int(np.mod(np.sum(codes * np.arange(1, codes.size + 1)), 2 ** 31 - 1))


def lpc(x, order):
    """Linear-prediction coefficients ``[1, a1, ..., ap]`` (autocorrelation method, as MATLAB ``lpc``)."""
    x = np.asarray(x, dtype=float)
    r = np.correlate(x, x, mode="full")[x.size - 1:x.size + order]
    phi = linalg.solve_toeplitz(r[:order], r[1:order + 1])
    return np.concatenate([[1.0], -phi])


def matched_noise(template, n, rng, n_warmup=2000, order=24):
    """Gaussian noise with the LPC spectral envelope and RMS of ``template``."""
    a = lpc(template * signal.windows.hann(template.size, sym=True), order)
    noise = signal.lfilter([1.0], a, rng.standard_normal(n + n_warmup))
    noise = noise[n_warmup:]
    return noise / rms(noise) * rms(template)


def pad_stimulus(x, target_len, pad_mode="noise", n_edge=880, n_fade=220, seed=None):
    """Pad ``x`` to ``target_len`` samples, split randomly between start and end.

    ``pad_mode`` is ``'zeros'`` (silence) or ``'noise'`` (background noise
    matched to the ``n_edge`` samples at each edge, crossfaded in with an
    equal-power fade of ``n_fade`` samples).

    The split and the noise use numpy's generator seeded with ``seed``; they
    are reproducible but not identical to MATLAB's philox stream.

    Returns ``(y, n_pre, n_post)``.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float).ravel()
    n_pad = target_len - x.size
    if n_pad < 0:
        raise ValueError("Stimulus is longer than target_len")
    n_pre = int(rng.integers(0, n_pad + 1))
    n_post = n_pad - n_pre

    if pad_mode == "zeros":
        y = np.concatenate([np.zeros(n_pre), x, np.zeros(n_post)])
    elif pad_mode == "noise":
        fade_out = np.cos(np.linspace(0, np.pi / 2, n_fade))
        fade_in = np.sin(np.linspace(0, np.pi / 2, n_fade))
        y = x
        if n_pre > 0:
            pre = matched_noise(x[:n_edge], n_pre + n_fade, rng)
            y = np.concatenate([pre[:n_pre], pre[n_pre:] * fade_out + y[:n_fade] * fade_in, y[n_fade:]])
        if n_post > 0:
            post = matched_noise(x[-n_edge:], n_post + n_fade, rng)
            y = np.concatenate([y[:-n_fade], y[-n_fade:] * fade_out + post[:n_fade] * fade_in, post[n_fade:]])
    else:
        raise ValueError(f"Unknown pad_mode: {pad_mode}")
    return y, n_pre, n_post
