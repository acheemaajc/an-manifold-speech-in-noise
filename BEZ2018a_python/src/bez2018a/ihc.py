"""Cochlear front end of the BEZ2018a model: sound pressure -> IHC potential.

Line-by-line port of ``model_IHC_BEZ2018a.c`` (Carney, Bruce & Zilany labs).
The C code keeps filter state in ``static`` variables that are reset when
``n == 0``; here that state lives in arrays owned by the main loop.
"""

import math

import numpy as np
from numba import njit

TWOPI = 6.28318530717959  # same truncated constant as the C code

SPECIES_CAT = 1
SPECIES_HUMAN_SHERA = 2
SPECIES_HUMAN_GLASBERG_MOORE = 3


@njit(cache=True, error_model="numpy")
def _cochlear_gain(cf):
    gain = 52.0 / 2.0 * (math.tanh(2.2 * math.log10(cf / 0.6e3) + 0.15) + 1.0)
    if gain > 60.0:
        gain = 60.0
    if gain < 15.0:
        gain = 15.0
    return gain


@njit(cache=True, error_model="numpy")
def _get_tauwb(cf, species, order):
    """TauMax and TauMin of the tuning filter (Get_tauwb)."""
    gain = _cochlear_gain(cf)
    ratio = 10.0 ** (-gain / (20.0 * order))  # ratio of TauMin/TauMax
    if species == 1:  # cat Q10 values
        q10 = 10.0 ** (0.4708 * math.log10(cf / 1e3) + 0.4664)
    elif species == 2:  # human Q10 values from Shera et al. (PNAS 2002)
        q10 = (cf / 1000.0) ** 0.3 * 12.7 * 0.505 + 0.2085
    else:  # human Q10 values from Glasberg & Moore (Hear. Res. 1990)
        q10 = cf / 24.7 / (4.37 * (cf / 1000.0) + 1.0) * 0.505 + 0.2085
    bw = cf / q10
    taumax = 2.0 / (TWOPI * bw)
    taumin = taumax * ratio
    return taumax, taumin


@njit(cache=True, error_model="numpy")
def _get_taubm(cf, taumax):
    """Time constants of the signal-path C1 filter (Get_taubm)."""
    gain = _cochlear_gain(cf)
    bwfactor = 0.7
    factor = 2.5
    ratio = 10.0 ** (-gain / (20.0 * factor))
    bm_taumax = taumax / bwfactor
    bm_taumin = bm_taumax * ratio
    return bm_taumax, bm_taumin, ratio


@njit(cache=True, error_model="numpy")
def _set_poles(sigma, ipw, ipb, rpa, px, py):
    """Pole layout shared by the C1 and C2 chirp filters (indices 1..10)."""
    px[1] = sigma
    py[1] = ipw
    px[5] = px[1] - rpa
    py[5] = py[1] - ipb
    px[3] = (px[1] + px[5]) * 0.5
    py[3] = (py[1] + py[5]) * 0.5
    px[2] = px[1]
    py[2] = -py[1]
    px[4] = px[3]
    py[4] = -py[3]
    px[6] = px[5]
    py[6] = -py[5]
    px[7] = px[1]
    py[7] = py[1]
    px[8] = px[2]
    py[8] = py[2]
    px[9] = px[5]
    py[9] = py[5]
    px[10] = px[6]
    py[10] = py[6]


@njit(cache=True, error_model="numpy")
def _chirp_constants(cf, tdres, taumax):
    sigma0 = 1.0 / taumax
    ipw = 1.01 * cf * TWOPI - 50.0
    ipb = 0.2343 * TWOPI * cf - 1104.0
    rpa = 10.0 ** (math.log10(cf) * 0.9 + 0.55) + 2000.0
    pzero = 10.0 ** (math.log10(cf) * 0.7 + 1.6) + 500.0
    fs_bilinear = TWOPI * cf / math.tan(TWOPI * cf * tdres / 2.0)
    return sigma0, ipw, ipb, rpa, pzero, fs_bilinear


@njit(cache=True, error_model="numpy")
def _chirp_init(cf, tdres, taumax, px, py, inp, out):
    """The ``n == 0`` branch of C1ChirpFilt/C2ChirpFilt.

    Returns (initphase, norm_gain). ``norm_gain`` uses the initial zero
    location and stays fixed for the whole stimulus, as in the C code.
    """
    sigma0, ipw, ipb, rpa, pzero, fs_bilinear = _chirp_constants(cf, tdres, taumax)
    order_of_pole = 10
    half_order_pole = 5
    order_of_zero = half_order_pole
    rzero = -pzero
    CF = TWOPI * cf

    _set_poles(-sigma0, ipw, ipb, rpa, px, py)

    initphase = 0.0
    for i in range(1, half_order_pole + 1):
        preal = px[i * 2 - 1]
        pimg = py[i * 2 - 1]
        initphase = (initphase + math.atan(CF / (-rzero))
                     - math.atan((CF - pimg) / (-preal))
                     - math.atan((CF + pimg) / (-preal)))

    inp[:, :] = 0.0
    out[:, :] = 0.0

    gain_norm = 1.0
    for r in range(1, order_of_pole + 1):
        gain_norm = gain_norm * ((CF - py[r]) ** 2 + px[r] * px[r])

    norm_gain = math.sqrt(gain_norm) / math.sqrt(CF * CF + rzero * rzero) ** order_of_zero
    return initphase, norm_gain


@njit(cache=True, error_model="numpy")
def _chirp_step(x, cf, tdres, taumax, sigma, initphase, norm_gain, px, py, inp, out):
    """One sample of the tenth-order chirping filter (C1ChirpFilt/C2ChirpFilt).

    ``sigma`` is the real part of the first pole: ``-sigma0 - rsigma`` for C1
    and ``-sigma0 * fcohc`` for C2.
    """
    sigma0, ipw, ipb, rpa, pzero, fs_bilinear = _chirp_constants(cf, tdres, taumax)
    half_order_pole = 5
    order_of_zero = half_order_pole
    CF = TWOPI * cf

    if sigma > 0.0:
        raise ValueError("The system becomes unstable.")

    _set_poles(sigma, ipw, ipb, rpa, px, py)

    phase = 0.0
    for i in range(1, half_order_pole + 1):
        preal = px[i * 2 - 1]
        pimg = py[i * 2 - 1]
        phase = phase - math.atan((CF - pimg) / (-preal)) - math.atan((CF + pimg) / (-preal))

    rzero = -CF / math.tan((initphase - phase) / order_of_zero)
    if rzero > 0.0:
        raise ValueError("The zeros are in the right-half plane.")

    inp[1, 3] = inp[1, 2]
    inp[1, 2] = inp[1, 1]
    inp[1, 1] = x

    for i in range(1, half_order_pole + 1):
        preal = px[i * 2 - 1]
        pimg = py[i * 2 - 1]
        temp = (fs_bilinear - preal) ** 2 + pimg ** 2
        dy = (inp[i, 1] * (fs_bilinear - rzero) - 2.0 * rzero * inp[i, 2]
              - (fs_bilinear + rzero) * inp[i, 3]
              + 2.0 * out[i, 1] * (fs_bilinear * fs_bilinear - preal * preal - pimg * pimg)
              - out[i, 2] * ((fs_bilinear + preal) * (fs_bilinear + preal) + pimg * pimg))
        dy = dy / temp
        inp[i + 1, 3] = out[i, 2]
        inp[i + 1, 2] = out[i, 1]
        inp[i + 1, 1] = dy
        out[i, 2] = out[i, 1]
        out[i, 1] = dy

    dy = out[half_order_pole, 1] * norm_gain  # don't forget the gain term
    return dy / 4.0  # output divided by 4 to give the correct C1 filter gain


@njit(cache=True, error_model="numpy")
def _wb_gammatone(x, tdres, centerfreq, tau, gain, order, phase_state, re, im, re_l, im_l):
    """Third-order control-path gammatone filter (WbGammaTone).

    ``phase_state[0]`` holds the running phase; ``re/im`` hold ``wbgtf`` and
    ``re_l/im_l`` hold ``wbgtfl``.
    """
    delta_phase = -TWOPI * centerfreq * tdres
    phase_state[0] += delta_phase
    wbphase = phase_state[0]

    dtmp = tau * 2.0 / tdres
    c1LP = (dtmp - 1.0) / (dtmp + 1.0)
    c2LP = 1.0 / (dtmp + 1.0)
    cosp = math.cos(wbphase)
    sinp = math.sin(wbphase)
    re[0] = x * cosp  # frequency shift
    im[0] = x * sinp
    for j in range(1, order + 1):  # IIR bilinear-transformation LPF
        sr = re[j - 1] + re_l[j - 1]
        si = im[j - 1] + im_l[j - 1]
        re[j] = c2LP * gain * sr + c1LP * re_l[j]
        im[j] = c2LP * gain * si + c1LP * im_l[j]
    # frequency shift back up: Re(exp(-i*wbphase) * wbgtf[order])
    cneg = math.cos(-wbphase)
    sneg = math.sin(-wbphase)
    out = cneg * re[order] - sneg * im[order]
    for i in range(order + 1):
        re_l[i] = re[i]
        im_l[i] = im[i]
    return out


@njit(cache=True, error_model="numpy")
def _gain_groupdelay(tdres, centerfreq, cf, tau):
    """Gain and group delay of the control-path filter (gain_groupdelay)."""
    tmpcos = math.cos(TWOPI * (centerfreq - cf) * tdres)
    dtmp2 = tau * 2.0 / tdres
    c1LP = (dtmp2 - 1.0) / (dtmp2 + 1.0)
    c2LP = 1.0 / (dtmp2 + 1.0)
    tmp1 = 1.0 + c1LP * c1LP - 2.0 * c1LP * tmpcos
    tmp2 = 2.0 * c2LP * c2LP * (1.0 + tmpcos)
    wb_gain = (tmp1 / tmp2) ** 0.5
    grdelay = int(math.floor(0.5 - (c1LP * c1LP - c1LP * tmpcos) / (1.0 + c1LP * c1LP - 2.0 * c1LP * tmpcos)))
    return wb_gain, grdelay


@njit(cache=True, error_model="numpy")
def delay_cat(cf):
    """Total path delay (basilar membrane, synapse, etc.) for the cat."""
    A0 = 3.0
    A1 = 12.5
    x = 11.9 * math.log10(0.80 + cf / 456.0)  # cat mapping
    return A0 * math.exp(-x / A1) * 1e-3


@njit(cache=True, error_model="numpy")
def delay_human(cf):
    """Human delay from Harte et al. (JASA 2009). Unused since version 5.2."""
    A = -0.37
    B = 11.09 / 2.0
    return B * (cf * 1e-3) ** A * 1e-3


@njit(cache=True, error_model="numpy")
def _boltzman(x, asym, s0, s1, x1):
    """OHC nonlinearity, normalised to a maximum of 1."""
    shift = 1.0 / (1.0 + asym)  # asym is the ratio of positive max to negative max
    x0 = s0 * math.log((1.0 / shift - 1.0) / (1.0 + math.exp(x1 / s1)))
    out1 = 1.0 / (1.0 + math.exp(-(x - x0) / s0) * (1.0 + math.exp(-(x - x1) / s1))) - shift
    return out1 / (1.0 - shift)


@njit(cache=True, error_model="numpy")
def _lowpass(x, tdres, fc, gain, order, state, state_l):
    """Cascade of first-order bilinear low-pass filters (OhcLowPass/IhcLowPass)."""
    c = 2.0 / tdres
    c1LP = (c - TWOPI * fc) / (c + TWOPI * fc)
    c2LP = TWOPI * fc / (TWOPI * fc + c)
    state[0] = x * gain
    for i in range(order):
        state[i + 1] = c1LP * state_l[i + 1] + c2LP * (state[i] + state_l[i])
    for j in range(order + 1):
        state_l[j] = state[j]
    return state[order]


@njit(cache=True, error_model="numpy")
def _nl_after_ohc(x, taumin, taumax, asym):
    """Control-path nonlinearity after the OHC low-pass filter (NLafterohc)."""
    minR = 0.05
    R = taumin / taumax
    if R < minR:
        minR = 0.5 * R
    dc = (asym - 1.0) / (asym + 1.0) / 2.0 - minR
    R1 = R - minR
    s0 = -dc / math.log(R1 / (1.0 - minR))
    x1 = abs(x)
    out = taumax * (minR + (1.0 - minR) * math.exp(-x1 / s0))
    if out < taumin:
        out = taumin
    if out > taumax:
        out = taumax
    return out


@njit(cache=True, error_model="numpy")
def _nlogarithm(x, slope, asym, cf):
    """IHC logarithmic transduction function (NLogarithm)."""
    corner = 80.0
    strength = 20.0e6 / 10.0 ** (corner / 20.0)
    xx = math.log(1.0 + strength * abs(x)) * slope
    if x < 0:
        splx = 20.0 * math.log10(-x / 20e-6)
        asym_t = asym - (asym - 1.0) / (1.0 + math.exp(splx / 5.0))
        xx = -1.0 / asym_t * xx
    return xx


@njit(cache=True, error_model="numpy")
def _ihcan(px, cf, nrep, tdres, totalstim, cohc, cihc, species):
    """Main loop of the IHC model (IHCAN in the C code)."""
    ihcout = np.zeros(totalstim * nrep)
    ihcouttmp = np.zeros(totalstim * nrep)
    mey1 = np.zeros(totalstim)
    mey2 = np.zeros(totalstim)
    mey3 = np.zeros(totalstim)
    tmpgain = np.zeros(totalstim)

    # Centre frequency of the control-path wideband filter from the BM
    # place, based on Greenwood (JASA 1990): a shift of 1.2 mm.
    if species == 1:  # cat
        bmplace = 11.9 * math.log10(0.80 + cf / 456.0)
        centerfreq = 456.0 * (10.0 ** ((bmplace + 1.2) / 11.9) - 0.80)
    else:  # human
        bmplace = (35.0 / 2.1) * math.log10(1.0 + cf / 165.4)
        centerfreq = 165.4 * (10.0 ** ((bmplace + 1.2) / (35.0 / 2.1)) - 1.0)

    # Parameters for the control-path wideband filter
    bmorder = 3
    taumax, taumin = _get_tauwb(cf, species, bmorder)
    # Parameters for the signal-path C1 filter
    bm_taumax, bm_taumin, ratiobm = _get_taubm(cf, taumax)
    bm_taubm = cohc * (bm_taumax - bm_taumin) + bm_taumin
    wborder = 3
    tau_wb_max = taumin + 0.2 * (taumax - taumin)
    tau_wb_min = tau_wb_max / taumax * taumin
    tauwb = tau_wb_max + (bm_taubm - bm_taumax) * (tau_wb_max - tau_wb_min) / (bm_taumax - bm_taumin)

    wbgain, grd = _gain_groupdelay(tdres, centerfreq, cf, tauwb)
    tmpgain[0] = wbgain
    lasttmpgain = wbgain

    # Nonlinear asymmetry of the OHC function and the IHC C1 transduction function
    ohcasym = 7.0
    ihcasym = 3.0

    # Prewarping and related constants for the middle ear
    fp = 1e3  # prewarping frequency 1 kHz
    C = TWOPI * fp / math.tan(TWOPI / 2.0 * fp * tdres)
    if species == 1:
        # Cat middle-ear filter - simplified version from Bruce et al. (JASA 2003)
        m11 = C / (C + 693.48)
        m12 = (693.48 - C) / C
        m13 = 0.0
        m14 = 1.0
        m15 = -1.0
        m16 = 0.0
        m21 = 1.0 / (C ** 2 + 11053.0 * C + 1.163e8)
        m22 = -2.0 * C ** 2 + 2.326e8
        m23 = C ** 2 - 11053.0 * C + 1.163e8
        m24 = C ** 2 + 1356.3 * C + 7.4417e8
        m25 = -2.0 * C ** 2 + 14.8834e8
        m26 = C ** 2 - 1356.3 * C + 7.4417e8
        m31 = 1.0 / (C ** 2 + 4620.0 * C + 909059944.0)
        m32 = -2.0 * C ** 2 + 2.0 * 909059944.0
        m33 = C ** 2 - 4620.0 * C + 909059944.0
        m34 = 5.7585e5 * C + 7.1665e7
        m35 = 14.333e7
        m36 = 7.1665e7 - 5.7585e5 * C
        megainmax = 41.1405
    else:
        # Human middle-ear filter - based on Pascal et al. (JASA 1998)
        m11 = 1.0 / (C ** 2 + 5.9761e+003 * C + 2.5255e+007)
        m12 = -2.0 * C ** 2 + 2.0 * 2.5255e+007
        m13 = C ** 2 - 5.9761e+003 * C + 2.5255e+007
        m14 = C ** 2 + 5.6665e+003 * C
        m15 = -2.0 * C ** 2
        m16 = C ** 2 - 5.6665e+003 * C
        m21 = 1.0 / (C ** 2 + 6.4255e+003 * C + 1.3975e+008)
        m22 = -2.0 * C ** 2 + 2.0 * 1.3975e+008
        m23 = C ** 2 - 6.4255e+003 * C + 1.3975e+008
        m24 = C ** 2 + 5.8934e+003 * C + 1.7926e+008
        m25 = -2.0 * C ** 2 + 2.0 * 1.7926e+008
        m26 = C ** 2 - 5.8934e+003 * C + 1.7926e+008
        m31 = 1.0 / (C ** 2 + 2.4891e+004 * C + 1.2700e+009)
        m32 = -2.0 * C ** 2 + 2.0 * 1.2700e+009
        m33 = C ** 2 - 2.4891e+004 * C + 1.2700e+009
        m34 = 3.1137e+003 * C + 6.9768e+008
        m35 = 2.0 * 6.9768e+008
        m36 = -3.1137e+003 * C + 6.9768e+008
        megainmax = 2.0

    # Filter state (replaces the static variables of the C code)
    c1_px = np.zeros(11)
    c1_py = np.zeros(11)
    c1_in = np.zeros((12, 4))
    c1_out = np.zeros((12, 4))
    c2_px = np.zeros(11)
    c2_py = np.zeros(11)
    c2_in = np.zeros((12, 4))
    c2_out = np.zeros((12, 4))
    c1_initphase, c1_norm_gain = _chirp_init(cf, tdres, bm_taumax, c1_px, c1_py, c1_in, c1_out)
    c2_initphase, c2_norm_gain = _chirp_init(cf, tdres, bm_taumax, c2_px, c2_py, c2_in, c2_out)
    wb_phase = np.zeros(1)
    wb_re = np.zeros(wborder + 1)
    wb_im = np.zeros(wborder + 1)
    wb_re_l = np.zeros(wborder + 1)
    wb_im_l = np.zeros(wborder + 1)
    ohc = np.zeros(4)
    ohcl = np.zeros(4)
    ihc = np.zeros(8)
    ihcl = np.zeros(8)

    for n in range(totalstim):
        # Middle-ear filter
        if n == 0:
            mey1[0] = m11 * px[0]
            if species > 1:
                mey1[0] = m11 * m14 * px[0]
            mey2[0] = mey1[0] * m24 * m21
            mey3[0] = mey2[0] * m34 * m31
            meout = mey3[0] / megainmax
        elif n == 1:
            mey1[1] = m11 * (-m12 * mey1[0] + px[1] - px[0])
            if species > 1:
                mey1[1] = m11 * (-m12 * mey1[0] + m14 * px[1] + m15 * px[0])
            mey2[1] = m21 * (-m22 * mey2[0] + m24 * mey1[1] + m25 * mey1[0])
            mey3[1] = m31 * (-m32 * mey3[0] + m34 * mey2[1] + m35 * mey2[0])
            meout = mey3[1] / megainmax
        else:
            mey1[n] = m11 * (-m12 * mey1[n - 1] + px[n] - px[n - 1])
            if species > 1:
                mey1[n] = m11 * (-m12 * mey1[n - 1] - m13 * mey1[n - 2] + m14 * px[n]
                                 + m15 * px[n - 1] + m16 * px[n - 2])
            mey2[n] = m21 * (-m22 * mey2[n - 1] - m23 * mey2[n - 2] + m24 * mey1[n]
                             + m25 * mey1[n - 1] + m26 * mey1[n - 2])
            mey3[n] = m31 * (-m32 * mey3[n - 1] - m33 * mey3[n - 2] + m34 * mey2[n]
                             + m35 * mey2[n - 1] + m36 * mey2[n - 2])
            meout = mey3[n] / megainmax

        # Control-path filter
        wbout1 = _wb_gammatone(meout, tdres, centerfreq, tauwb, wbgain, wborder,
                               wb_phase, wb_re, wb_im, wb_re_l, wb_im_l)
        wbout = (tauwb / tau_wb_max) ** wborder * wbout1 * 10e3 * max(1.0, cf / 5e3)

        ohcnonlinout = _boltzman(wbout, ohcasym, 12.0, 5.0, 5.0)  # OHC nonlinear function
        ohcout = _lowpass(ohcnonlinout, tdres, 600.0, 1.0, 2, ohc, ohcl)  # low-pass after the OHC

        tmptauc1 = _nl_after_ohc(ohcout, bm_taumin, bm_taumax, ohcasym)
        tauc1 = cohc * (tmptauc1 - bm_taumin) + bm_taumin  # time constant for the C1 filter
        rsigma = 1.0 / tauc1 - 1.0 / bm_taumax  # shift of the C1 poles from their initial positions

        if 1.0 / tauc1 < 0.0:
            raise ValueError("The poles are in the right-half plane; system is unstable.")

        tauwb = tau_wb_max + (tauc1 - bm_taumax) * (tau_wb_max - tau_wb_min) / (bm_taumax - bm_taumin)

        wb_gain, grd = _gain_groupdelay(tdres, centerfreq, cf, tauwb)
        if grd + n < totalstim and grd + n >= 0:
            tmpgain[grd + n] = wb_gain
        if tmpgain[n] == 0:
            tmpgain[n] = lasttmpgain
        wbgain = tmpgain[n]
        lasttmpgain = wbgain

        # Signal-path C1 filter
        c1filterouttmp = _chirp_step(meout, cf, tdres, bm_taumax, -1.0 / bm_taumax - rsigma,
                                     c1_initphase, c1_norm_gain, c1_px, c1_py, c1_in, c1_out)
        # Parallel-path C2 filter (C1 with the OHCs completely impaired)
        c2filterouttmp = _chirp_step(meout, cf, tdres, bm_taumax, -1.0 / bm_taumax * (1.0 / ratiobm),
                                     c2_initphase, c2_norm_gain, c2_px, c2_py, c2_in, c2_out)

        # IHC: nonlinear transduction then low-pass filtering
        c1vihctmp = _nlogarithm(cihc * c1filterouttmp, 0.1, ihcasym, cf)
        c2vihctmp = -_nlogarithm(c2filterouttmp * abs(c2filterouttmp) * cf / 10.0 * cf / 2e3, 0.2, 1.0, cf)
        ihcouttmp[n] = _lowpass(c1vihctmp + c2vihctmp, tdres, 3000.0, 1.0, 7, ihc, ihcl)

    # Repeat the IHC output for each of the nrep repetitions
    for i in range(totalstim * nrep):
        ihcouttmp[i] = ihcouttmp[i % totalstim]

    # Total path delay; the cat delay function is also used for humans (version 5.2)
    delay = delay_cat(cf)
    delaypoint = max(0, int(math.ceil(delay / tdres)))
    for i in range(delaypoint, totalstim * nrep):
        ihcout[i] = ihcouttmp[i - delaypoint]
    return ihcout


def model_ihc(pin, cf, nrep=1, tdres=1e-5, reptime=None, cohc=1.0, cihc=1.0, species=2):
    """Run the cochlear front end: sound pressure (Pa) -> IHC potential (V).

    Python equivalent of ``model_IHC_BEZ2018a(pin,CF,nrep,dt,reptime,cohc,cihc,species)``.

    Parameters
    ----------
    pin : array_like
        Input sound wave in Pa, sampled at ``1/tdres`` (100, 200 or 500 kHz).
    cf : float
        Characteristic frequency of the fiber in Hz.
    nrep : int
        Number of repetitions of the stimulus.
    tdres : float
        Sampling period in s (1/100e3 is recommended for CFs up to 20 kHz).
    reptime : float, optional
        Time between stimulus repetitions in s. Must be at least the
        stimulus duration. Defaults to the stimulus duration.
    cohc, cihc : float
        OHC and IHC function scaling factors in [0, 1] (1 = normal).
    species : int
        1 = cat, 2 = human (Shera et al. 2002 tuning),
        3 = human (Glasberg & Moore 1990 tuning).

    Returns
    -------
    numpy.ndarray
        IHC relative transmembrane potential (V), length
        ``round(reptime/tdres) * nrep``.
    """
    px_in = np.ascontiguousarray(pin, dtype=np.float64).ravel()
    pxbins = px_in.size
    if pxbins <= 1:
        raise ValueError("pin must be a vector")
    if int(species) != species:
        raise ValueError("species must an integer.")
    species = int(species)
    if species < 1 or species > 3:
        raise ValueError("Species must be 1 for cat, or 2 or 3 for human.")
    if species == 1 and (cf < 124.9 or cf > 40.1e3):
        raise ValueError(f"cf (= {cf:.1f} Hz) must be between 125 Hz and 40 kHz for cat model")
    if species > 1 and (cf < 124.9 or cf > 20.1e3):
        raise ValueError(f"cf (= {cf:.1f} Hz) must be between 125 Hz and 20 kHz for human model")
    if int(nrep) != nrep:
        raise ValueError("nrep must an integer.")
    nrep = int(nrep)
    if nrep < 1:
        raise ValueError("nrep must be greater that 0.")
    if reptime is None:
        reptime = pxbins * tdres
    if reptime < pxbins * tdres:
        raise ValueError("reptime should be equal to or longer than the stimulus duration.")
    if cohc < 0 or cohc > 1:
        raise ValueError(f"cohc (= {cohc:.1f}) must be between 0 and 1")
    if cihc < 0 or cihc > 1:
        raise ValueError(f"cihc (= {cihc:.1f}) must be between 0 and 1")

    totalstim = int(math.floor(reptime / tdres + 0.5))
    px = np.zeros(totalstim)
    n = min(pxbins, totalstim)
    px[:n] = px_in[:n]
    return _ihcan(px, float(cf), nrep, float(tdres), totalstim, float(cohc), float(cihc), species)


model_IHC_BEZ2018a = model_ihc
