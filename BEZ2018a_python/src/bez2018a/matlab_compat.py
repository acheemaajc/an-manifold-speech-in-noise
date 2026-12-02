"""Small MATLAB-compatible helpers used by the model code.

These reproduce MATLAB's own functions closely enough that the Python model
matches the MEX model: ``resample`` (polyphase FIR with a Kaiser window),
``round`` (halves away from zero), ``interp1(...,'linear','extrap')`` and the
legacy ``randn('seed',s)`` generator used for frozen fGn.
"""

import math
from fractions import Fraction

import numpy as np
from scipy import signal


def matlab_round(x):
    """MATLAB ``round``: halves are rounded away from zero."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def resample(x, p, q):
    """MATLAB ``resample(x, p, q)`` for a vector ``x``.

    MATLAB designs a ``2*10*max(p,q)+1``-tap low-pass FIR (``firls`` times a
    Kaiser window with beta = 5), normalises it to a gain of ``p``, and
    compensates for the filter delay. ``scipy.signal.resample_poly`` with the
    same window builds the same filter and output alignment.
    """
    x = np.asarray(x, dtype=float).ravel()
    frac = Fraction(p) / Fraction(q)
    frac = frac.limit_denominator(10**12)
    p, q = frac.numerator, frac.denominator
    if p == 1 and q == 1:
        return x.copy()
    return signal.resample_poly(x, p, q, window=("kaiser", 5.0))


def interp1_linear_extrap(x, y, xi):
    """MATLAB ``interp1(x, y, xi, 'linear', 'extrap')``."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    xi = np.asarray(xi, dtype=float)
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    idx = np.clip(np.searchsorted(x, xi, side="right") - 1, 0, x.size - 2)
    x0, x1 = x[idx], x[idx + 1]
    y0, y1 = y[idx], y[idx + 1]
    return y0 + (xi - x0) * (y1 - y0) / (x1 - x0)


class LegacyV4Randn:
    """MATLAB's legacy ``randn('seed', s)`` generator (RandStream 'v4').

    A Lehmer generator (multiplier 7^5, modulus 2^31-1) whose state starts at
    ``s * 2^16``, with normals from the Marsaglia polar method (only the first
    of each pair is kept). Verified bit-for-bit against MATLAB R2024a for
    seed 37, the seed ffGn_2018a uses for frozen noise.
    """

    _A = 16807
    _M = 2**31 - 1

    def __init__(self, seed):
        self.state = (int(seed) * 65536) % self._M
        if self.state == 0:
            self.state = 1

    def _uniform(self):
        self.state = (self._A * self.state) % self._M
        return self.state / self._M

    def standard_normal(self, n):
        out = np.empty(int(n))
        i = 0
        while i < out.size:
            v1 = 2.0 * self._uniform() - 1.0
            v2 = 2.0 * self._uniform() - 1.0
            s = v1 * v1 + v2 * v2
            if s >= 1.0 or s == 0.0:
                continue
            out[i] = v1 * math.sqrt(-2.0 * math.log(s) / s)
            i += 1
        return out
