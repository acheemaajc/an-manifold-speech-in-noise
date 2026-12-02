"""Fit OHC/IHC impairment to an audiogram (port of ``fitaudiogram2.m``).

(c) M. S. A. Zilany and I. C. Bruce, 2013. Gives values of Cohc and Cihc
that produce a desired threshold shift for the cat and human auditory
periphery models of Zilany et al. (2009, 2014) and Bruce, Erfani & Zilany
(2018).
"""

from functools import lru_cache
from importlib import resources

import numpy as np
import scipy.io as sio

THRESHOLD_FILES = {
    1: "THRESHOLD_ALL_CAT.mat",
    2: "THRESHOLD_ALL_HM_Shera.mat",
    3: "THRESHOLD_ALL_HM_GM.mat",
}


@lru_cache(maxsize=3)
def load_threshold_table(species):
    """Threshold lookup table: ``CF`` [37], ``CIHC`` [55], ``COHC`` [56], ``THR`` [37x55x56]."""
    if species not in THRESHOLD_FILES:
        raise ValueError(f"Species # {species} not known")
    ref = resources.files("bez2018a") / "data" / "thresholds" / THRESHOLD_FILES[species]
    with resources.as_file(ref) as p:
        d = sio.loadmat(str(p))
    return d["CF"].ravel(), d["CIHC"].ravel(), d["COHC"].ravel(), d["THR"]


def fit_audiogram(frequencies, db_loss, species=2, dsd_ohc_loss=None):
    """Cohc, Cihc and OHC loss that reproduce an audiogram.

    Parameters
    ----------
    frequencies : array_like
        Frequencies in Hz at which ``db_loss`` is given.
    db_loss : array_like
        Threshold shifts in dB.
    species : int
        1 cat, 2 human (Shera et al. 2002 tuning), 3 human (Glasberg & Moore 1990).
    dsd_ohc_loss : array_like, optional
        Desired threshold shift caused by OHC impairment alone. Defaults to
        2/3 of the total shift (Bruce et al. 2003; Zilany & Bruce 2007;
        Plack et al. 2004).

    Returns
    -------
    cohc, cihc, ohc_loss : numpy.ndarray
    """
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
    db_loss = np.atleast_1d(np.asarray(db_loss, dtype=float))
    CF, CIHC, COHC, THR = load_threshold_table(int(species))
    dBShift = THR - THR[:, :1, :1]

    if dsd_ohc_loss is None:
        dsd_ohc_loss = 2 / 3 * db_loss
    dsd_ohc_loss = np.atleast_1d(np.asarray(dsd_ohc_loss, dtype=float))

    m_count = frequencies.size
    cohc = np.zeros(m_count)
    cihc = np.zeros(m_count)
    ohc_loss = np.zeros(m_count)
    for m in range(m_count):
        n = int(np.argmin(np.abs(CF - frequencies[m])))

        if dsd_ohc_loss[m] > dBShift[n, 0, -1]:
            cohc[m] = 0.0
        else:
            cohc[m] = COHC[np.argmin(np.abs(dBShift[n, 0, :] - dsd_ohc_loss[m]))]
        # interp1(COHC, dBShift(n,1,:), Cohc(m), 'nearest')
        ohc_loss[m] = dBShift[n, 0, int(np.argmin(np.abs(COHC - cohc[m])))]
        ind = int(np.argmin(np.abs(COHC - cohc[m])))

        if db_loss[m] > dBShift[n, -1, ind]:
            cihc[m] = 0.0
        else:
            cihc[m] = CIHC[np.argmin(np.abs(dBShift[n, :, ind] - db_loss[m]))]
    return cohc, cihc, ohc_loss


fitaudiogram2 = fit_audiogram
