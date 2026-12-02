"""Fiber counts and age-related synaptopathy from Wu et al. (2019).

The healthy ("ideal") population follows the red curve of Wu et al. Fig. 1D
(ANFs per IHC against CF): 30,000 fibers over 128 (or 3,000) CFs
(125 Hz-16 kHz), each channel's share proportional to red(CF) x the number
of IHCs it covers on the human Greenwood map (3,500 IHCs over 35 mm), split
24:24:52 into LS:MS:HS. On the 3,000-CF grid each CF is instead one IHC
(:func:`one_ihc_counts`): each CF gets round(k x red(CF)) fibers, with k
chosen so that they add up to the 128-CF total (29,998).

Counts are rounded per channel (``rounding="channel"``, used for 128 CFs)
or by error diffusion along CF (``rounding="diffuse"``, used for 3,000 CFs,
where channels hold ~1 IHC and a few fibers of each type): every channel
gets the rounded running total minus the previous one, so the counts over
any CF band, and the whole cochlea, match the target to within one fiber.

Age-related loss follows the regression lines of Wu et al. Fig. 2A/B,
taken relative to their age-0 intercepts: apical (CF <= 1 kHz) loses
0.67 %/yr and basal (CF >= 1.4 kHz) 0.83 %/yr, interpolated in log
frequency in between. That loss fraction L is applied in five ways
(:data:`CONDITIONS`).
"""

import numpy as np
from scipy.interpolate import PchipInterpolator

from .matlab_compat import matlab_round

# Wu et al. Fig. 1D, red curve, read off the figure: ANFs per IHC
RED_HZ = np.array([0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.7, 8.0, 11.3, 16.0]) * 1e3
RED_PER_IHC = np.array([3.5, 6.8, 7.7, 8.8, 10.2, 10.1, 10.3, 10.0, 9.1, 8.2, 7.2, 5.6, 4.2, 1.3])
RED_FLOOR = 0.5  # lowest value of the extrapolated curve

NUM_CFS = 128
CF_MIN, CF_MAX = 125.0, 16e3
TOTAL_FIBERS = 30000
SPONT_SPLIT = (0.24, 0.24, 0.52)  # LS, MS, HS
LS_MS_SHARE = SPONT_SPLIT[0] + SPONT_SPLIT[1]

# Human cochlea (Greenwood 1990): place in mm from the apex
COCHLEA_MM = 35.0
NUM_IHCS = 3500

# Fig. 2A/B: line(age) / line(0) = 1 - rate x age
APICAL_RATE = 0.0067  # per year, 0.2-1 kHz (12.3 -> 5.0 fibers/IHC over 89 yr)
BASAL_RATE = 0.0083  # per year, 1.4-8 kHz (14.5 -> 3.8 fibers/IHC over 89 yr)
APICAL_EDGE_HZ, BASAL_EDGE_HZ = 1000.0, 1400.0

CONDITIONS = ("NO_CND", "CND_LS_MS", "CND_all", "Pref_A", "Pref_B")


def wu_cfs(numcfs=NUM_CFS):
    """CFs log-spaced from 125 Hz to 16 kHz."""
    return np.logspace(np.log10(CF_MIN), np.log10(CF_MAX), numcfs)


def red_curve(freq):
    """ANFs per IHC: PCHIP in log frequency, linear extrapolation outside the data."""
    x = np.log10(np.atleast_1d(np.asarray(freq, dtype=float)))
    lf = np.log10(RED_HZ)
    y = PchipInterpolator(lf, RED_PER_IHC)(np.clip(x, lf[0], lf[-1]))
    lo, hi = x < lf[0], x > lf[-1]
    y[lo] = RED_PER_IHC[0] + (x[lo] - lf[0]) * (RED_PER_IHC[1] - RED_PER_IHC[0]) / (lf[1] - lf[0])
    y[hi] = RED_PER_IHC[-1] + (x[hi] - lf[-1]) * (RED_PER_IHC[-1] - RED_PER_IHC[-2]) / (lf[-1] - lf[-2])
    return np.maximum(y, RED_FLOOR)


def greenwood_place(freq):
    """Distance from the apex (mm) of a CF on the human cochlea."""
    return (COCHLEA_MM / 2.1) * np.log10(1 + np.asarray(freq, dtype=float) / 165.4)


def ihcs_per_channel(cfs):
    """IHCs covered by each channel, between geometric midpoints of adjacent CFs."""
    cfs = np.asarray(cfs, dtype=float)
    edges = np.sqrt(cfs[:-1] * cfs[1:])
    edges = np.r_[cfs[0] ** 2 / edges[0], edges, cfs[-1] ** 2 / edges[-1]]
    return np.diff(greenwood_place(edges)) * NUM_IHCS / COCHLEA_MM


def diffuse_round(x, axis=0):
    """Round along ``axis`` by error diffusion: differences of the rounded running total.

    Partial sums of the result are within 1/2 of those of ``x``; for
    ``0 <= x <= n`` with integer ``n`` the result also lies in ``[0, n]``.
    """
    c = matlab_round(np.cumsum(np.asarray(x, dtype=float), axis=axis))
    return np.diff(c, axis=axis, prepend=0).astype(int)


def _round(x, rounding):
    if rounding == "channel":
        return matlab_round(x).astype(int)
    if rounding == "diffuse":
        return diffuse_round(x)
    raise ValueError(f"rounding must be 'channel' or 'diffuse', not {rounding!r}")


def healthy_counts(cfs=None, total=TOTAL_FIBERS, rounding="channel"):
    """Healthy LS, MS, HS fibers per CF, shape ``(numcfs, 3)``.

    ``rounding="channel"``: HS is the remainder after rounding LS and MS, so
    each row adds up to the channel's rounded total. ``rounding="diffuse"``:
    each type is diffusion-rounded along CF on its own (see the module notes).
    """
    cfs = wu_cfs() if cfs is None else np.asarray(cfs, dtype=float)
    w = red_curve(cfs) * ihcs_per_channel(cfs)
    target = total * w / w.sum()
    if rounding == "diffuse":
        return diffuse_round(np.outer(target, SPONT_SPLIT))
    n = _round(target, rounding)
    ls = matlab_round(SPONT_SPLIT[0] * n)
    ms = matlab_round(SPONT_SPLIT[1] * n)
    return np.column_stack([ls, ms, n - ls - ms]).astype(int)


def _scale_for_total(w, total):
    """Smallest k with ``sum(round(k * w)) >= total`` (bisection)."""
    lo, hi = 0.0, 2.0 * total / w.sum() + 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if matlab_round(mid * w).sum() < total else (lo, mid)
    return hi


def one_ihc_counts(cfs, total):
    """Healthy LS, MS, HS fibers when every CF is one IHC, shape ``(numcfs, 3)``.

    Each CF gets ``n = round(k x red(CF))`` fibers, with k in the middle of
    the range of scales for which the ``n`` add up to ``total``; LS and MS
    are ``round(0.24 n)`` and HS the remainder, as in :func:`healthy_counts`.
    """
    w = red_curve(np.asarray(cfs, dtype=float))
    k = (_scale_for_total(w, total) + _scale_for_total(w, total + 1)) / 2
    n = matlab_round(k * w)
    if n.sum() != total:
        raise ValueError(f"no scale gives exactly {total} fibers (closest {int(n.sum())})")
    ls = matlab_round(SPONT_SPLIT[0] * n)
    ms = matlab_round(SPONT_SPLIT[1] * n)
    return np.column_stack([ls, ms, n - ls - ms]).astype(int)


def loss_fraction(cfs, age):
    """Fraction of fibers lost at each CF for a listener of ``age`` years."""
    cfs = np.asarray(cfs, dtype=float)
    w = np.clip((np.log10(cfs) - np.log10(APICAL_EDGE_HZ))
                / (np.log10(BASAL_EDGE_HZ) - np.log10(APICAL_EDGE_HZ)), 0, 1)
    rate = (1 - w) * APICAL_RATE + w * BASAL_RATE
    return np.clip(rate * float(age), 0, 1)


def condition_losses(loss):
    """Loss fractions (LS/MS, HS) for each condition, given total loss ``loss`` per CF.

    - NO_CND: none.
    - CND_LS_MS: LS and MS lose ``loss``; HS intact.
    - CND_all: every type loses ``loss``.
    - Pref_A: total ``loss`` taken from LS/MS first; above their 48% share
      the rest comes from HS.
    - Pref_B: total ``loss`` with LS/MS lost at twice the HS rate; LS/MS
      loss is capped at 100%, the rest coming from HS.

    Returns ``{condition: (lsms_loss, hs_loss)}`` with arrays like ``loss``.
    """
    loss = np.asarray(loss, dtype=float)
    zero = np.zeros_like(loss)
    overflow = np.maximum(loss - LS_MS_SHARE, 0) / SPONT_SPLIT[2]  # HS loss once LS/MS are gone
    b = loss / (2 * LS_MS_SHARE + SPONT_SPLIT[2])
    pref_b_capped = 2 * b > 1
    return {
        "NO_CND": (zero, zero),
        "CND_LS_MS": (loss, zero),
        "CND_all": (loss, loss),
        "Pref_A": (np.minimum(loss / LS_MS_SHARE, 1), overflow),
        "Pref_B": (np.where(pref_b_capped, 1.0, 2 * b), np.where(pref_b_capped, overflow, b)),
    }


def condition_counts(healthy, loss, rounding="channel"):
    """Surviving LS, MS, HS fibers per CF for each condition.

    Each type keeps ``survival x n`` of its healthy ``n`` fibers, rounded per
    channel (MATLAB rounding) or by error diffusion along CF; either way no
    channel keeps more than ``n``, so the conditions are the first fibers of
    the healthy population. Returns ``{condition: int array (numcfs, 3)}``.
    """
    healthy = np.asarray(healthy, dtype=int)
    out = {}
    for c, (lsms, hs) in condition_losses(loss).items():
        surv = np.column_stack([1 - lsms, 1 - lsms, 1 - hs])
        out[c] = _round(surv * healthy, rounding)
    return out
