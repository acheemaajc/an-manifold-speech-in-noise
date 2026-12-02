import numpy as np

from bez2018a import compute_siicc, mssim, spl, tone
from bez2018a.analysis import _filter2_same
from bez2018a.stimuli import lpc, name_seed, pad_stimulus, spl_from_name


def test_tone_matches_matlab_construction():
    fs = 100e3
    pin = tone(1e3, 60, 50e-3, fs)
    assert pin.size == 5000
    assert pin[0] == 0 and pin[-1] == 0
    np.testing.assert_allclose(spl(pin[500:4500]), 60, atol=0.01)


def test_spl_moving_window():
    x = np.sqrt(2) * 20e-6 * 10 ** (70 / 20) * np.sin(2 * np.pi * 1e3 * np.arange(10000) / 1e5)
    s = spl(x, "air", 0.01, 1e5)
    assert s.shape == x.shape
    np.testing.assert_allclose(s[1000:-1000], 70, atol=0.01)


def test_mssim_identical_and_different():
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 255, size=(30, 40))
    value, _ = mssim(img, img)
    assert abs(value - 1) < 1e-12
    other, _ = mssim(img, rng.uniform(0, 255, size=(30, 40)))
    assert other < 0.5


def test_filter2_even_window_centring():
    # MATLAB: filter2(ones(2), magic(4), 'same')
    magic4 = np.array([[16, 2, 3, 13], [5, 11, 10, 8], [9, 7, 6, 12], [4, 14, 15, 1]], float)
    expected = np.array([[34, 26, 34, 21], [32, 34, 36, 20], [34, 42, 34, 13], [18, 29, 16, 1]], float)
    np.testing.assert_array_equal(_filter2_same(np.ones((2, 2)), magic4), expected)


def test_siicc_uncorrelated():
    rng = np.random.default_rng(1)
    isi = rng.exponential(0.01, 20000)
    m, p = compute_siicc(isi, isi.size)
    assert abs(m - 0.01) < 5e-4 and abs(p) < 0.03


def test_name_seed_and_spl_from_name():
    # mod(sum(double('ab').*(1:2)), 2^31-1) = 97 + 2*98
    assert name_seed("ab") == 293
    assert spl_from_name("VCV_aba_1_18SNR_65.07SPL") == 65.07


def test_lpc_recovers_ar_process():
    rng = np.random.default_rng(2)
    from scipy.signal import lfilter
    a_true = np.array([1.0, -0.9, 0.4])
    x = lfilter([1.0], a_true, rng.standard_normal(200000))
    np.testing.assert_allclose(lpc(x, 2), a_true, atol=0.01)


def test_pad_stimulus():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(5000) * 0.01
    for mode in ("zeros", "noise"):
        y, pre, post = pad_stimulus(x, 8000, mode, seed=5)
        assert y.size == 8000 and pre + post == 3000
        y2, pre2, _ = pad_stimulus(x, 8000, mode, seed=5)
        np.testing.assert_array_equal(y, y2)
    y, pre, post = pad_stimulus(x, 8000, "zeros", seed=5)
    np.testing.assert_array_equal(y[pre:pre + 5000], x)
