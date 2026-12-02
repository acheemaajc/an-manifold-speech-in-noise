"""Analysis helpers: CF thresholds, SIICC, (N)SSIM and sound pressure level.

Ports of ``find_CF_Threshold_BEZ2018a.m``, ``compute_SIICC.m``,
``mssim_v2.m`` (M. R. Wirtzfeld, modified by I. C. Bruce) and ``spl.m``
(C. A. Greene, with slidefun by J. van der Geest).
"""

import numpy as np
from scipy import signal

from .ihc import model_ihc
from .rng import as_rng
from .synapse import model_synapse


def tone(freq, db_spl, duration, fs, rise_fall=2.5e-3):
    """Tone in Pa with linear on/off ramps, as built in the MATLAB test scripts.

    ``db_spl`` may be ``-inf`` for silence.
    """
    t = np.arange(0, duration - 0.5 / fs, 1 / fs)
    mxpts = t.size
    irpts = int(round(rise_fall * fs))
    pin = np.sqrt(2) * 20e-6 * 10 ** (db_spl / 20) * np.sin(2 * np.pi * freq * t)
    pin[:irpts] = pin[:irpts] * np.arange(irpts) / irpts
    # MATLAB: pin((mxpts-irpts):mxpts) .* (irpts:-1:0)/irpts  (irpts+1 samples)
    pin[mxpts - irpts - 1:mxpts] = pin[mxpts - irpts - 1:mxpts] * np.arange(irpts, -1, -1) / irpts
    return pin


def psth_rate(psth, fs, binwidth, nrep):
    """Rebin a PSTH to ``binwidth`` and convert to spikes/s."""
    psthbins = int(round(binwidth * fs))
    n = psth.size // psthbins * psthbins
    pr = psth[:n].reshape(-1, psthbins).sum(axis=1) / nrep
    return pr / binwidth


def find_cf_threshold(cf, fs, cohc, cihc, species, noise_type, implnt, spont, tabs, trel,
                      expliketype, rng=None):
    """CF tone threshold (dB SPL): the level at which the rate exceeds spont + 10 /s.

    The level starts at -10 dB and increases in 1 dB steps up to 50 dB.
    """
    rng = as_rng(rng)
    stimdb = -10
    psthbinwidth = 0.5e-3
    nrep = 200  # Liberman (1978) used 10
    T = 50e-3
    spont_rate = spont
    rate = spont_rate
    while rate < spont_rate + 10 and stimdb < 50:
        stimdb += 1
        pin = tone(cf, stimdb, T, fs)
        vihc = model_ihc(pin, cf, nrep, 1 / fs, T * 2, cohc, cihc, species)
        psth = model_synapse(vihc, cf, nrep, 1 / fs, noise_type, implnt, spont, tabs, trel,
                             expliketype, rng=rng).psth
        psTH = psth_rate(psth, fs, psthbinwidth, nrep)
        ronset = int(round(1.5e-3 / psthbinwidth)) + 1
        roffset = int(round(T / psthbinwidth))
        spont_rate = np.mean(psTH[roffset:])
        rate = np.mean(psTH[ronset - 1:ronset + roffset])
    return stimdb


def compute_siicc(isi, n):
    """Mean ISI and serial interspike-interval correlation coefficient."""
    isi = np.asarray(isi, dtype=float)
    m = np.mean(isi)
    p = (np.sum((isi[:-1] - m) * (isi[1:] - m)) * (n - 1) / (n - 2)
         / np.sum((isi - m) ** 2))
    return m, p


def _filter2_same(window, image):
    """MATLAB ``filter2(window, image, 'same')`` (correlation, MATLAB centring)."""
    full = signal.convolve2d(image, np.rot90(window, 2), mode="full")
    r0 = window.shape[0] // 2
    c0 = window.shape[1] // 2
    return full[r0:r0 + image.shape[0], c0:c0 + image.shape[1]]


def _gaussian_window(n, sigma=1.5):
    """MATLAB ``fspecial('gaussian', n, sigma)``."""
    half = (n - 1) / 2
    x, y = np.meshgrid(np.arange(-half, half + 1), np.arange(-half, half + 1))
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(float).eps * h.max()] = 0
    return h / h.sum()


def mssim(image_1, image_2, weights=None, window=None, window_type=0):
    """Mean structural similarity (Wang et al. 2004), as in ``mssim_v2.m``.

    Parameters
    ----------
    image_1, image_2 : 2-D arrays
        Reference and test images (e.g. scaled neurograms).
    weights : dict
        Exponents ``alpha`` (luminance), ``beta`` (contrast) and ``gamma``
        (structure). NSIM uses alpha=1, beta=0, gamma=1 (the default).
    window : 2-D array
        Patch window; default ``ones((3, 3))``.
    window_type : int
        0 uses the (normalised) given window; otherwise a Gaussian window
        (sigma 1.5) of the window's largest dimension.

    Returns
    -------
    mean_ssim, ssim_map
    """
    weights = {"alpha": 1.0, "beta": 0.0, "gamma": 1.0} if weights is None else weights
    window = np.ones((3, 3)) if window is None else np.asarray(window, dtype=float)
    image_1 = np.asarray(image_1, dtype=float)
    image_2 = np.asarray(image_2, dtype=float)

    if image_1.shape != image_2.shape:
        return np.nan, np.nan
    rows, columns = image_1.shape
    if rows < 5 or columns < 5:
        return np.nan, np.nan
    rw, cw = window.shape
    if rw * cw < 3 or rw > rows or cw > columns:
        return np.nan, np.nan

    maximum_value = 2 ** 8 - 1
    if window_type == 0:
        window = window / window.sum()
    else:
        window = _gaussian_window(max(window.shape), 1.5)

    C = (np.array([0.01, 0.05, 0.05]) * maximum_value) ** 2

    mu_1 = _filter2_same(window, image_1)
    mu_2 = _filter2_same(window, image_2)
    mu_1_sq = mu_1 ** 2
    mu_2_sq = mu_2 ** 2
    sigma_1_sq = _filter2_same(window, image_1 * image_1) - mu_1_sq
    sigma_2_sq = _filter2_same(window, image_2 * image_2) - mu_2_sq
    # abs(sqrt(.)) of a slightly negative variance is its magnitude in MATLAB
    sigma_1 = np.abs(np.sqrt(sigma_1_sq.astype(complex)))
    sigma_2 = np.abs(np.sqrt(sigma_2_sq.astype(complex)))
    sigma_12 = _filter2_same(window, image_1 * image_2) - mu_1 * mu_2

    luminance = ((2 * mu_1 * mu_2 + C[0]) / (mu_1_sq + mu_2_sq + C[0])) ** weights["alpha"]
    contrast = ((2 * sigma_1 * sigma_2 + C[1]) / (sigma_1_sq + sigma_2_sq + C[1])) ** weights["beta"]
    structure = ((sigma_12 + C[2]) / (sigma_1 * sigma_2 + C[2])) ** weights["gamma"]

    ssim_map = luminance * contrast * structure
    return float(np.mean(ssim_map)), ssim_map


def nsim(neurogram_ref, neurogram_test, t, scale=None, end_index=None):
    """Neurogram similarity index measure (Hines & Harte 2010, 2012).

    Uses the scaling of Wirtzfeld et al. (JARO 2017), ``1/50/t[1]``, unless
    ``scale`` is given, and a 3x3 window with alpha=1, beta=0, gamma=1.
    """
    if scale is None:
        scale = 1 / 50 / t[1]
    end = None if end_index is None else end_index + 1
    value, _ = mssim(scale * np.asarray(neurogram_ref)[:, :end], scale * np.asarray(neurogram_test)[:, :end])
    return value


def spl(p_pa, ref="air", window_size=None, fs=None):
    """Sound pressure level in dB (``spl.m``).

    Without ``window_size`` a scalar for the whole signal; otherwise a
    centred moving SPL (window in samples, or in seconds if ``fs`` is given).
    """
    p = np.asarray(p_pa, dtype=float).ravel()
    if p.size <= 1:
        raise ValueError("Input p_Pa should be a vector.")
    if isinstance(ref, str):
        r = ref.lower()
        if r in ("air", "gas"):
            p_ref = 20e-6
        elif r in ("water", "liquid", "saltwater"):
            p_ref = 1e-6
        else:
            raise ValueError(f"Unknown reference {ref!r}")
    else:
        p_ref = float(ref)

    def calc(x):
        return 20 * np.log10(np.sqrt(np.mean(x ** 2)) / p_ref)

    if window_size is None:
        return calc(p)
    if fs is not None:
        window_size = int(np.ceil(window_size * fs))
    if window_size != int(window_size):
        raise ValueError("windowSize must be an integer")
    window_size = int(window_size)
    if window_size >= p.size:
        raise ValueError("windowSize must be smaller than the length of p_Pa")
    # Central window as in slidefun: elements i+x0 .. i+x1, truncated at the edges
    x0 = -(window_size // 2)
    x1 = x0 + window_size - 1
    sq = np.concatenate([[0.0], np.cumsum(p ** 2)])
    idx = np.arange(p.size)
    lo = np.maximum(idx + x0, 0)
    hi = np.minimum(idx + x1, p.size - 1)
    ms = (sq[hi + 1] - sq[lo]) / (hi - lo + 1)
    return 20 * np.log10(np.sqrt(ms) / p_ref)


find_CF_Threshold_BEZ2018a = find_cf_threshold
compute_SIICC = compute_siicc
mssim_v2 = mssim
