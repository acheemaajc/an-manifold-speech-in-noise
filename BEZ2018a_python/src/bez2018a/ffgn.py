"""Fast (exact) fractional Gaussian noise generator, port of ``ffGn_2018a.m``.

Original by B. Scott Jackson (2003-2005), with revisions by M. S. A. Zilany
and I. C. Bruce. The method embeds the covariance matrix in a circulant
matrix (Davies & Harte 1987; Beran 1994; Bardet et al. 2002).
"""

import math
from functools import lru_cache

import numpy as np

from .matlab_compat import LegacyV4Randn, resample
from .rng import as_rng, standard_normal

FROZEN_NOISE_SEED = 37  # randn('seed',37) in ffGn_2018a.m


@lru_cache(maxsize=32)
def _circulant_sqrt_spectrum(N, H):
    """``Zmag`` (cached, like the persistent variables in the MATLAB code)."""
    Nfft = int(2 ** math.ceil(math.log2(2 * (N - 1))))
    NfftHalf = int(round(Nfft / 2))
    k = np.concatenate([np.arange(0, NfftHalf + 1), np.arange(NfftHalf - 1, 0, -1)]).astype(float)
    Zmag = 0.5 * ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
    Zmag = np.real(np.fft.fft(Zmag))
    if np.any(Zmag < 0):
        raise ValueError("The fast Fourier transform of the circulant covariance had negative values.")
    Zmag = np.sqrt(Zmag)
    Zmag.setflags(write=False)
    return Nfft, Zmag


def ffgn(N, tdres, Hinput, noise_type, mu, sigma=None, rng=None):
    """Fractional Gaussian noise (or fractional Brownian motion).

    Parameters
    ----------
    N : int
        Length of the output sequence.
    tdres : float
        Time resolution (1/sampling rate) of the output.
    Hinput : float
        Hurst index, 0 < H <= 2. For H <= 1 the output is fGn with Hurst
        index H; for 1 < H <= 2 it is fBm with Hurst index H-1.
    noise_type : int
        0 for fixed (frozen) fGn, 1 for variable fGn.
    mu : float
        Spontaneous rate of the fiber, used to choose ``sigma``.
    sigma : float, optional
        Standard deviation. By default 1 (mu < 0.2), 10 (mu < 20) or mu/2.
    rng : seed, Generator or RandomState, optional
        Source of randomness for variable fGn. Frozen fGn always uses
        MATLAB's legacy ``randn('seed',37)`` stream and matches MATLAB exactly.
    """
    if not np.isfinite(N) or not np.isfinite(Hinput):
        raise ValueError("All input arguments must be finite real scalars.")
    if N <= 0:
        raise ValueError("Length of the return vector must be positive.")
    if tdres > 1:
        raise ValueError("Original sampling rate should be checked.")
    if Hinput < 0 or Hinput > 2:
        raise ValueError("The Hurst parameter must be in the interval (0,2].")
    if sigma is not None and sigma <= 0:
        raise ValueError("Standard deviation must be greater than zero.")

    # Downsample the number of points to match those of Scott Jackson (tau 1e-1)
    resamp = int(math.ceil(1e-1 / tdres))
    nop = int(N)
    N = int(math.ceil(N / resamp)) + 1
    if N < 10:
        N = 10

    # Determine whether fGn or fBn should be produced
    if Hinput <= 1:
        H = Hinput
        fBn = False
    else:
        H = Hinput - 1
        fBn = True

    if H == 0.5:
        # fGn is white Gaussian noise; the MATLAB code does not reseed here
        y = standard_normal(as_rng(rng), N)
    else:
        Nfft, Zmag = _circulant_sqrt_spectrum(N, float(H))
        if noise_type == 0:  # fixed fGn
            z = LegacyV4Randn(FROZEN_NOISE_SEED).standard_normal(2 * Nfft)
        else:
            z = standard_normal(as_rng(rng), 2 * Nfft)
        Z = Zmag * (z[:Nfft] + 1j * z[Nfft:])
        y = np.real(np.fft.ifft(Z)) * math.sqrt(Nfft)
        y = y[:N]

    if fBn:
        y = np.cumsum(y)

    # Resample back to the original rate (1/tdres) to match the AN model
    y = resample(y, resamp, 1)

    if sigma is None:
        if mu < 0.2:
            sigma = 1.0
        elif mu < 20:
            sigma = 10.0
        else:
            sigma = mu / 2.0
    y = y * sigma
    return y[:nop]


ffGn_2018a = ffgn
