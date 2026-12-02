"""IHC-AN synapse and spike generator of the BEZ2018a model.

Port of ``model_Synapse_BEZ2018a.c``. The MEX code calls back into MATLAB
for ``ffGn_2018a``, ``resample``, ``rand`` and ``sort``; those calls are
replaced by :func:`bez2018a.ffgn.ffgn`, a MATLAB-compatible ``resample`` and
numpy random numbers.
"""

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from .ffgn import ffgn
from .matlab_compat import resample
from .rng import as_rng, uniform

SAMP_FREQ = 10e3  # sampling frequency used in the synapse (Hz)
N_SITES = 4  # number of synaptic release sites
T_RD_REST = 14.0e-3  # resting value of the mean redocking time
T_RD_JUMP = 0.4e-3  # jump in mean redocking time when a redocking event occurs
TAU_RD = 60.0e-3  # time constant for short-term adaptation of the redocking time


class SynapseOutput(NamedTuple):
    """Outputs of :func:`model_synapse` (same order as the MEX function)."""

    psth: np.ndarray  # spike counts per time bin, summed over repetitions
    meanrate: np.ndarray  # analytical estimate of the mean firing rate (/s)
    varrate: np.ndarray  # analytical estimate of the variance in firing rate
    synout: np.ndarray  # synapse output rate (/s) before redocking effects
    trd_vector: np.ndarray  # mean redocking time (s) for each time bin
    trel_vector: np.ndarray  # mean relative refractory period (s) for each bin


def ihc_to_synapse_mapping(ihcout, cf, spont, expliketype):
    """Map the IHC potential to the input of the power-law adaptation."""
    p1sp, p2sp = 0.00172, 1165.0  # softplus, values based on Zhang et al. (2001)
    p1exp, p2exp = 0.001268, 747.9  # exponential, fit to Zhang et al. (2001) around zero
    p1bltz, p2bltz = 787.77, 749.69  # Boltzmann, fit to Zhang et al. (2001) around zero

    cfslope = spont ** 0.19 * 10.0 ** -0.87
    cfconst = 0.1 * math.log10(spont) ** 2 + 0.56 * math.log10(spont) - 0.84
    cfsat = 10.0 ** (cfslope * 8965.5 / 1e3 + cfconst)
    cf_factor = min(cfsat, 10.0 ** (cfslope * cf / 1e3 + cfconst)) * 2.0
    multFac = max(2.95 * max(1.0, 1.5 - spont / 100.0), 4.3 - 0.2 * cf / 1e3)

    x = ihcout
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if expliketype == 0:  # no exponential-like function
            explike = x
        elif expliketype == 1:  # shifted softplus
            explike = p1sp * (np.log(1.0 + np.exp(p2sp * x)) - math.log(2.0))
            bad = ~np.isfinite(explike)
            explike[bad] = p1sp * (p2sp * x[bad] - math.log(2.0))  # linear asymptote
        elif expliketype == 2:  # shifted exponential
            explike = p1exp * (np.exp(p2exp * x) - 1.0)
            explike = np.where(explike > 30, 30.0, explike)
        elif expliketype == 3:  # shifted Boltzmann
            explike = 1.0 / (1.0 + p1bltz * np.exp(-p2bltz * x)) - 1.0 / (1.0 + p1bltz)
        else:
            raise ValueError("expliketype value not known")
        mapping = 10.0 ** (0.9 * np.log10(np.abs(explike) * cf_factor) + multFac)
    mapping[x < 0] = -mapping[x < 0]
    return mapping


@njit(cache=True, error_model="numpy")
def _power_law_adaptation(sampIHC, randNums, n_out, implnt, binwidth):
    """Power-law adaptation at the low sampling rate (both implementations)."""
    alpha1 = 1.5e-6 * 100e3
    beta1 = 5e-4
    alpha2 = 1e-2 * 100e3
    beta2 = 1e-1
    I1 = 0.0
    I2 = 0.0
    sout1 = np.zeros(n_out)
    sout2 = np.zeros(n_out)
    synSampOut = np.zeros(n_out)
    m1 = np.zeros(n_out)
    m2 = np.zeros(n_out)
    m3 = np.zeros(n_out)
    m4 = np.zeros(n_out)
    m5 = np.zeros(n_out)
    n1 = np.zeros(n_out)
    n2 = np.zeros(n_out)
    n3 = np.zeros(n_out)

    for k in range(n_out):
        sout1[k] = max(0.0, sampIHC[k] + randNums[k] - alpha1 * I1)
        sout2[k] = max(0.0, sampIHC[k] - alpha2 * I2)

        if implnt == 1:  # actual implementation
            I1 = 0.0
            I2 = 0.0
            for j in range(k + 1):
                I1 += sout1[j] * binwidth / ((k - j) * binwidth + beta1)
                I2 += sout2[j] * binwidth / ((k - j) * binwidth + beta2)

        if implnt == 0:  # approximate implementation
            if k == 0:
                n1[k] = 1.0e-3 * sout2[k]
                n2[k] = n1[k]
                n3[0] = n2[k]
            elif k == 1:
                n1[k] = 1.992127932802320 * n1[k - 1] + 1.0e-3 * (sout2[k] - 0.994466986569624 * sout2[k - 1])
                n2[k] = 1.999195329360981 * n2[k - 1] + n1[k] - 1.997855276593802 * n1[k - 1]
                n3[k] = -0.798261718183851 * n3[k - 1] + n2[k] + 0.798261718184977 * n2[k - 1]
            else:
                n1[k] = (1.992127932802320 * n1[k - 1] - 0.992140616993846 * n1[k - 2]
                         + 1.0e-3 * (sout2[k] - 0.994466986569624 * sout2[k - 1] + 0.000000000002347 * sout2[k - 2]))
                n2[k] = (1.999195329360981 * n2[k - 1] - 0.999195402928777 * n2[k - 2]
                         + n1[k] - 1.997855276593802 * n1[k - 1] + 0.997855827934345 * n1[k - 2])
                n3[k] = (-0.798261718183851 * n3[k - 1] - 0.199131619873480 * n3[k - 2]
                         + n2[k] + 0.798261718184977 * n2[k - 1] + 0.199131619874064 * n2[k - 2])
            I2 = n3[k]

            if k == 0:
                m1[k] = 0.2 * sout1[k]
                m2[k] = m1[k]
                m3[k] = m2[k]
                m4[k] = m3[k]
                m5[k] = m4[k]
            elif k == 1:
                m1[k] = 0.491115852967412 * m1[k - 1] + 0.2 * (sout1[k] - 0.173492003319319 * sout1[k - 1])
                m2[k] = 1.084520302502860 * m2[k - 1] + m1[k] - 0.803462163297112 * m1[k - 1]
                m3[k] = 1.588427084535629 * m3[k - 1] + m2[k] - 1.416084732997016 * m2[k - 1]
                m4[k] = 1.886287488516458 * m4[k - 1] + m3[k] - 1.830362725074550 * m3[k - 1]
                m5[k] = 1.989549282714008 * m5[k - 1] + m4[k] - 1.983165053215032 * m4[k - 1]
            else:
                m1[k] = (0.491115852967412 * m1[k - 1] - 0.055050209956838 * m1[k - 2]
                         + 0.2 * (sout1[k] - 0.173492003319319 * sout1[k - 1] + 0.000000172983796 * sout1[k - 2]))
                m2[k] = (1.084520302502860 * m2[k - 1] - 0.288760329320566 * m2[k - 2]
                         + m1[k] - 0.803462163297112 * m1[k - 1] + 0.154962026341513 * m1[k - 2])
                m3[k] = (1.588427084535629 * m3[k - 1] - 0.628138993662508 * m3[k - 2]
                         + m2[k] - 1.416084732997016 * m2[k - 1] + 0.496615555008723 * m2[k - 2])
                m4[k] = (1.886287488516458 * m4[k - 1] - 0.888972875389923 * m4[k - 2]
                         + m3[k] - 1.830362725074550 * m3[k - 1] + 0.836399964176882 * m3[k - 2])
                m5[k] = (1.989549282714008 * m5[k - 1] - 0.989558985673023 * m5[k - 2]
                         + m4[k] - 1.983165053215032 * m4[k - 1] + 0.983193027347456 * m4[k - 2])
            I1 = m5[k]

        synSampOut[k] = sout1[k] + sout2[k]
    return synSampOut


@njit(cache=True, error_model="numpy")
def _upsample_linear(synSampOut, resamp, n_tmp, delaypoint, n_total):
    """Linear interpolation back to the model sampling rate, then remove the delay."""
    k = synSampOut.size
    TmpSyn = np.zeros(n_tmp)
    for z in range(k - 1):
        incr = (synSampOut[z + 1] - synSampOut[z]) / resamp
        for b in range(resamp):
            TmpSyn[z * resamp + b] = synSampOut[z] + b * incr
    synout = np.empty(n_total)
    for i in range(n_total):
        synout[i] = TmpSyn[i + delaypoint]
    return synout


def synapse(ihcout, tdres, cf, totalstim, nrep, spont, noise_type, implnt, expliketype,
            rng=None, noise=None):
    """Synapse model: IHC potential -> synaptic release rate (``synout``).

    ``noise`` replaces the ffGn output (used to test against MATLAB).
    """
    sampFreq = SAMP_FREQ
    resamp = int(math.ceil(1 / (tdres * sampFreq)))
    delaypoint = int(math.floor(7500 / (cf / 1e3)))
    n_total = totalstim * nrep
    n_low = (n_total + 2 * delaypoint) * tdres * sampFreq

    # Random sequence of fractional Gaussian noise
    if noise is None:
        noise = ffgn(math.ceil(n_low), 1 / sampFreq, 0.9, noise_type, spont, rng=rng)
    randNums = np.asarray(noise, dtype=float)

    # Mapping function from IHC output to the input of the power-law adaptation
    mappingOut = ihc_to_synapse_mapping(ihcout[:n_total], cf, spont, expliketype)
    powerLawIn = np.empty(n_total + 3 * delaypoint)
    powerLawIn[:delaypoint] = mappingOut[0] + 3.0 * spont
    powerLawIn[delaypoint:n_total + delaypoint] = mappingOut + 3.0 * spont
    for k in range(n_total + delaypoint, n_total + 3 * delaypoint):
        powerLawIn[k] = powerLawIn[k - 1] + 3.0 * spont

    # Downsample to the low synapse sampling rate
    sampIHC = resample(powerLawIn, 1, resamp)

    # Power-law adaptation
    n_out = int(math.floor(n_low))
    synSampOut = _power_law_adaptation(sampIHC, randNums, n_out, int(implnt), 1 / sampFreq)

    # Upsample to the original (high) sampling rate
    n_tmp = int(math.ceil(n_total + 2 * delaypoint))
    return _upsample_linear(synSampOut, resamp, n_tmp, delaypoint, n_total)


@njit(cache=True, error_model="numpy")
def _sequential_mean(x):
    """Mean summed in index order, as in the C code (sets the buffer sizes)."""
    total = 0.0
    for i in range(x.size):
        total = total + x[i] / x.size
    return total


@njit(cache=True, error_model="numpy")
def _spike_generator(synout, tdres, t_rd_rest, t_rd_init, tau, t_rd_jump, nSites, tabs, trel,
                     totalstim, nrep, MaxArraySizeSpikes, randNums, trd_vector):
    """Renewal-process spike generator with adaptive redocking (SpikeGenerator).

    Returns ``(sptime, nspikes)``; ``nspikes == -1`` means the spike array
    or random buffer was too short and the caller must rerun.
    """
    randBufLen = randNums.size
    n_total = totalstim * nrep
    sptime = np.zeros(MaxArraySizeSpikes)
    preRelease_initialGuessTimeBins = np.zeros(nSites)
    unitRateInterval = np.zeros(nSites, dtype=np.int64)
    elapsed_time = np.zeros(nSites)
    previous_release_times = np.zeros(nSites)
    current_release_times = np.zeros(nSites)
    oneSiteRedock = np.zeros(nSites)
    Xsum = np.zeros(nSites)

    randBufIndex = 0

    # Initial redocking time associated with each release site
    for i in range(nSites):
        oneSiteRedock[i] = -t_rd_init * math.log(randNums[randBufIndex])
        randBufIndex += 1

    # Initial preRelease_initialGuessTimeBins associated with each release site.
    # The C code wraps the random draw in the __max(a,b) macro, which
    # evaluates b twice: when b wins, a second random number is drawn and
    # used. That behaviour is kept so the spikes match the MEX file.
    scale = nSites / max(synout[0], 0.1) + t_rd_init
    for i in range(nSites):
        b = math.ceil(scale * math.log(randNums[randBufIndex]) / tdres)
        randBufIndex += 1
        if -n_total > b:
            preRelease_initialGuessTimeBins[i] = -n_total
        else:
            preRelease_initialGuessTimeBins[i] = math.ceil(scale * math.log(randNums[randBufIndex]) / tdres)
            randBufIndex += 1

    # Sort the initial pre-release times; the one farthest from zero is the
    # site that has also generated a spike
    preReleaseTimeBinsSorted = np.sort(preRelease_initialGuessTimeBins)

    for i in range(nSites):
        previous_release_times[i] = preReleaseTimeBinsSorted[i] * tdres

    # Position of the first spike, where the process starts (continued from the past)
    kInit = int(preReleaseTimeBinsSorted[0])

    # Current refractory time
    Tref = tabs - trel * math.log(randNums[randBufIndex])
    randBufIndex += 1

    current_refractory_period = kInit * tdres

    spCount = 0
    k = kInit

    previous_redocking_period = t_rd_init
    current_redocking_period = previous_redocking_period
    t_rd_decay = 1  # whether to decay current_redocking_period at the end of the time step
    rd_first = 0  # whether a first redocking event has occurred

    while k < n_total:
        for siteNo in range(nSites):
            if k > preReleaseTimeBinsSorted[siteNo]:
                # Redocking times do not necessarily fall on a time step:
                # compare the integer number of steps of each
                oneSiteRedock_rounded = int(math.floor(oneSiteRedock[siteNo] / tdres))
                elapsed_time_rounded = int(math.floor(elapsed_time[siteNo] / tdres))
                if oneSiteRedock_rounded == elapsed_time_rounded:
                    # Jump trd by t_rd_jump if a redocking event has occurred
                    current_redocking_period = previous_redocking_period + t_rd_jump
                    previous_redocking_period = current_redocking_period
                    t_rd_decay = 0
                    rd_first = 1
                elapsed_time[siteNo] = elapsed_time[siteNo] + tdres

            # Once redocking is finished the vesicle starts integrating the
            # input; each site senses 1/nSites of the whole rate
            if elapsed_time[siteNo] >= oneSiteRedock[siteNo]:
                Xsum[siteNo] = Xsum[siteNo] + synout[max(0, k)] / nSites

            if Xsum[siteNo] >= unitRateInterval[siteNo] and k >= preReleaseTimeBinsSorted[siteNo]:
                # A release event for this site
                oneSiteRedock[siteNo] = -current_redocking_period * math.log(randNums[randBufIndex])
                randBufIndex += 1
                current_release_times[siteNo] = previous_release_times[siteNo] + elapsed_time[siteNo]
                elapsed_time[siteNo] = 0.0

                if current_release_times[siteNo] >= current_refractory_period:
                    # A spike occurred for the current release; register only
                    # non-negative spike times
                    if current_release_times[siteNo] >= 0:
                        sptime[spCount] = current_release_times[siteNo]
                        spCount = spCount + 1

                    trel_k = min(trel * 100 / synout[max(0, k)], trel)
                    Tref = tabs - trel_k * math.log(randNums[randBufIndex])  # refractory period
                    randBufIndex += 1
                    current_refractory_period = current_release_times[siteNo] + Tref

                previous_release_times[siteNo] = current_release_times[siteNo]
                Xsum[siteNo] = 0.0
                unitRateInterval[siteNo] = int(-math.log(randNums[randBufIndex]) / tdres)
                randBufIndex += 1

            # Error catching: spike array or random buffer too short
            if (spCount + 1) > MaxArraySizeSpikes or (randBufIndex + 1) > randBufLen:
                return sptime, -1

        # Decay the adaptive mean redocking time towards its resting value
        # if no redocking events occurred in this time step
        if t_rd_decay == 1 and rd_first == 1:
            current_redocking_period = previous_redocking_period - (tdres / tau) * (previous_redocking_period - t_rd_rest)
            previous_redocking_period = current_redocking_period
        else:
            t_rd_decay = 1

        # Store the mean redocking time if within the output period
        if k >= 0 and k < n_total:
            trd_vector[k] = current_redocking_period

        k = k + 1

    return sptime, spCount


@njit(cache=True, error_model="numpy")
def _rates_and_psth(synout, trd_vector, sptime, nspikes, tdres, totalstim, nrep, tabs, trel, nSites):
    """Analytical mean/variance of the rate and the PSTH, wrapped over repetitions."""
    n_total = totalstim * nrep
    meanrate = np.zeros(totalstim)
    varrate = np.zeros(totalstim)
    psth = np.zeros(totalstim)
    trel_vector = np.zeros(n_total)
    for i in range(n_total):
        ipst = i % totalstim
        s = synout[i]
        if s > 0:
            trel_i = min(trel * 100 / s, trel)
            trel_vector[i] = trel_i
            trd = trd_vector[i]
            meanrate[ipst] = meanrate[ipst] + s / (s * (tabs + trd / nSites + trel_i) + 1) / nrep
            varrate[ipst] = varrate[ipst] + (
                (11 * s ** 7 * trd ** 7) / 2 + (3 * s ** 8 * trd ** 8) / 16 + 12288 * s ** 2 * trel_i ** 2
                + trd * (22528 * s ** 3 * trel_i ** 2 + 22528 * s)
                + trd ** 6 * (3 * s ** 8 * trel_i ** 2 + 82 * s ** 6)
                + trd ** 5 * (88 * s ** 7 * trel_i ** 2 + 664 * s ** 5)
                + trd ** 4 * (976 * s ** 6 * trel_i ** 2 + 3392 * s ** 4)
                + trd ** 3 * (5376 * s ** 5 * trel_i ** 2 + 10624 * s ** 3)
                + trd ** 2 * (15616 * s ** 4 * trel_i ** 2 + 20992 * s ** 2) + 12288
            ) / (s ** 2 * (s * trd + 4) ** 4 * (3 * s ** 2 * trd ** 2 + 40 * s * trd + 48)
                 * (trd / 4 + tabs + trel_i + 1 / s) ** 3) / nrep
        else:
            trel_vector[i] = trel
    for i in range(nspikes):
        ipst = int(np.fmod(sptime[i], tdres * totalstim) / tdres)
        psth[ipst] = psth[ipst] + 1
    return meanrate, varrate, psth, trel_vector


def model_synapse(vihc, cf, nrep=1, tdres=1e-5, noise_type=1, implnt=0, spont=50.0,
                  tabs=0.6e-3, trel=0.6e-3, expliketype=1, rng=None, *, noise=None):
    """Run the synapse and spike generator: IHC potential -> spikes.

    Python equivalent of
    ``[psth,meanrate,varrate,synout,trd_vector,trel_vector] =
    model_Synapse_BEZ2018a(vihc,CF,nrep,dt,noiseType,implnt,spont,tabs,trel,expliketype)``.

    Parameters
    ----------
    vihc : array_like
        IHC relative transmembrane potential (V) from :func:`model_ihc`.
    cf : float
        Characteristic frequency of the fiber in Hz.
    nrep : int
        Number of repetitions contained in ``vihc``.
    tdres : float
        Sampling period in s.
    noise_type : int
        1 for variable fGn, 0 for fixed (frozen) fGn.
    implnt : int
        0 for the approximate, 1 for the actual (slow) power-law implementation.
    spont : float
        Spontaneous rate of the fiber (/s), in [1e-4, 180].
    tabs, trel : float
        Absolute and baseline mean relative refractory periods (s), in [0, 20e-3].
    expliketype : int
        IHC -> synapse mapping: 1 shifted softplus (preferred), 0 none,
        2 shifted exponential, 3 shifted Boltzmann.
    rng : seed, Generator or RandomState, optional
        Random source for the fGn (if variable) and the spike generator.
    noise : array_like, optional
        Use this fGn sequence instead of generating one (for testing).

    Returns
    -------
    SynapseOutput
        ``(psth, meanrate, varrate, synout, trd_vector, trel_vector)``.
    """
    rng = as_rng(rng)
    px_in = np.ascontiguousarray(vihc, dtype=np.float64).ravel()
    pxbins = px_in.size

    if spont < 1e-4 or spont > 180:
        raise ValueError("spont must in the range [1e-4,180]")
    if pxbins <= 1:
        raise ValueError("vihc must be a vector")
    if int(nrep) != nrep:
        raise ValueError("nrep must an integer.")
    nrep = int(nrep)
    if nrep < 1:
        raise ValueError("nrep must be greater that 0.")
    if tabs < 0 or tabs > 20e-3:
        raise ValueError("tabs must in the range [0,20e-3]")
    if trel < 0 or trel > 20e-3:
        raise ValueError("trel must in the range [0,20e-3]")
    expliketype = int(expliketype)
    if expliketype not in (0, 1, 2, 3):
        raise ValueError("expliketype value not known")

    totalstim = pxbins // nrep
    px = px_in[:totalstim * nrep].copy()
    tdres = float(tdres)
    cf = float(cf)

    # Synapse model
    synout = synapse(px, tdres, cf, totalstim, nrep, spont, int(noise_type), int(implnt),
                     expliketype, rng=rng, noise=noise)
    n_total = totalstim * nrep
    total_mean_rate = np.float64(_sequential_mean(synout))

    # Synaptic release / spike generation parameters
    nSites = N_SITES
    t_rd_rest = T_RD_REST
    t_rd_jump = T_RD_JUMP
    t_rd_init = t_rd_rest + 0.02e-3 * spont - t_rd_jump  # initial mean redocking time
    tau = TAU_RD

    # Array size that holds all spikes after time zero in > 99.7% of cases:
    # mean number of spikes + 3 standard deviations
    with np.errstate(divide="ignore"):
        MeanISI = (1 / total_mean_rate) + t_rd_init / nSites + tabs + trel
        SignalLength = n_total * tdres
        MaxArraySizeSpikes = int(SignalLength / MeanISI + 3 * math.sqrt(SignalLength / MeanISI))
        MeanInterEvents = (1 / total_mean_rate) + t_rd_init / nSites
        MaxArraySizeEvents = int(n_total * tdres / MeanInterEvents
                                 + 3 * math.sqrt(n_total * tdres / MeanInterEvents)) + nSites

    trd_vector = np.zeros(n_total)
    while True:
        # Random buffer: nSites + nSites + 1 initial values, then refractory
        # periods, redocking times and rate intervals, plus margin for
        # events before time zero
        randBufLen = int(math.ceil(2 * nSites + 1 + MaxArraySizeSpikes + 2 * MaxArraySizeEvents
                                   + MaxArraySizeSpikes + 3 * nSites))
        randNums = uniform(rng, randBufLen)
        sptime, nspikes = _spike_generator(synout, tdres, t_rd_rest, t_rd_init, tau, t_rd_jump, nSites,
                                           tabs, trel, totalstim, nrep, MaxArraySizeSpikes, randNums,
                                           trd_vector)
        if nspikes >= 0:
            break
        MaxArraySizeSpikes += 100  # spike array was too short: enlarge it and rerun

    meanrate, varrate, psth, trel_vector = _rates_and_psth(
        synout, trd_vector, sptime, nspikes, tdres, totalstim, nrep, tabs, trel, nSites)
    return SynapseOutput(psth, meanrate, varrate, synout, trd_vector, trel_vector)


model_Synapse_BEZ2018a = model_synapse
