import numpy as np

from bez2018a import generate_condition_neurograms, generate_count_neurograms, generate_an_population, tone
from bez2018a.wu2019 import (CONDITIONS, LS_MS_SHARE, condition_counts, condition_losses, healthy_counts,
                             ihcs_per_channel, loss_fraction, one_ihc_counts, red_curve, wu_cfs)


def test_healthy_counts():
    h = healthy_counts()
    assert h.shape == (128, 3)
    assert abs(h.sum() - 30000) <= 5
    np.testing.assert_array_equal(h[:, 0], h[:, 1])
    assert abs(h[:, :2].sum() / h.sum() - 0.48) < 0.005
    # Inverted U: peak in the mid frequencies, few fibers at both ends
    cfs = wu_cfs()
    peak = cfs[np.argmax(h.sum(axis=1))]
    assert 1000 < peak < 2500
    assert h[0].sum() < 20 and h[-1].sum() < 60
    # Linear extrapolation below 180 Hz, data points reproduced
    np.testing.assert_allclose(red_curve([250.0, 1000.0, 8000.0]), [6.8, 10.1, 5.6])
    assert red_curve([150.0])[0] < 3.5


def test_loss_fraction_regions():
    cfs = np.array([200.0, 1000.0, 1200.0, 1400.0, 8000.0])
    L = loss_fraction(cfs, 60)
    np.testing.assert_allclose(L[[0, 1]], 0.0067 * 60)
    np.testing.assert_allclose(L[[3, 4]], 0.0083 * 60)
    assert L[1] < L[2] < L[3]
    assert np.all(loss_fraction(cfs, 0) == 0)


def test_condition_losses_keep_total():
    loss = np.linspace(0, 0.9, 50)
    share = np.array([LS_MS_SHARE, 1 - LS_MS_SHARE])
    out = condition_losses(loss)
    for c in ("CND_all", "Pref_A", "Pref_B"):
        lsms, hs = out[c]
        np.testing.assert_allclose(share[0] * lsms + share[1] * hs, loss)
        assert np.all((lsms >= 0) & (lsms <= 1) & (hs >= 0) & (hs <= 1))
    lsms, hs = out["Pref_A"]
    assert np.all(hs[loss <= LS_MS_SHARE] == 0) and np.all(lsms[loss >= LS_MS_SHARE] == 1)
    lsms, hs = out["Pref_B"]
    below = 2 * loss / 1.48 <= 1
    np.testing.assert_allclose(lsms[below], 2 * hs[below])
    assert np.all(lsms[~below] == 1)
    np.testing.assert_array_equal(out["CND_LS_MS"][1], 0)


def test_condition_counts_are_subsets():
    h = healthy_counts()
    counts = condition_counts(h, loss_fraction(wu_cfs(), 83))
    assert set(counts) == set(CONDITIONS)
    np.testing.assert_array_equal(counts["NO_CND"], h)
    for c in CONDITIONS:
        assert np.all((counts[c] >= 0) & (counts[c] <= h))
    np.testing.assert_array_equal(counts["CND_LS_MS"][:, 2], h[:, 2])
    # At 83 basal loss (69%) exceeds the LS/MS share: Pref_A has no LS/MS left there
    assert np.all(counts["Pref_A"][-1, :2] == 0) and counts["Pref_A"][-1, 2] < h[-1, 2]


def test_per_cf_counts_match_uniform_counts():
    """Per-CF counts give the same neurograms as the uniform-count code path."""
    stim = tone(1e3, 65, 0.05, 44000)
    cfs = np.array([500.0, 2000.0])
    pop = generate_an_population(2, (4, 4, 6), rng=3)
    conds = {"full": (1, 1, 1), "half": (0.5, 0.5, 1.0)}
    ref = generate_condition_neurograms(stim, 44000, 2, [250, 8000], [10, 40], conds, reps=[None],
                                        seed=9, numsponts_healthy=(4, 4, 6), population=pop,
                                        CFs=cfs, noise_type=0)
    counts = {"full": np.array([[4, 4, 6], [4, 4, 6]]), "half": np.array([[2, 2, 6], [2, 2, 6]]),
              "mixed": np.array([[4, 4, 6], [2, 2, 6]])}
    got = generate_count_neurograms(stim, 44000, 2, [250, 8000], [10, 40], counts, seed=9,
                                    population=pop, CFs=cfs, noise_type=0)
    for name in ("full", "half"):
        for t in ("LS", "MS", "HS"):
            np.testing.assert_array_equal(got[name][0].ft[t], ref[name][0].ft[t])
            np.testing.assert_array_equal(got[name][0].mr[t], ref[name][0].mr[t])
    # Each CF row comes from its own count
    for t in ("LS", "MS", "HS"):
        np.testing.assert_array_equal(got["mixed"][0].ft[t][0], got["full"][0].ft[t][0])
        np.testing.assert_array_equal(got["mixed"][0].ft[t][1], got["half"][0].ft[t][1])


def test_diffuse_counts_3000_cfs():
    """3,000 CFs: same IHCs and fibers as 128, diffusion rounding keeps totals and subsets."""
    cfs = wu_cfs(3000)
    h = healthy_counts(cfs, rounding="diffuse")
    assert h.shape == (3000, 3)
    np.testing.assert_array_equal(h.sum(axis=0), [7200, 7200, 15600])
    np.testing.assert_array_equal(h[:, 0], h[:, 1])
    # equal up to the half-channel overhang beyond 125 Hz and 16 kHz
    np.testing.assert_allclose(ihcs_per_channel(cfs).sum(), ihcs_per_channel(wu_cfs()).sum(), rtol=0.01)
    loss = loss_fraction(cfs, 83)
    for c, n in condition_counts(h, loss, rounding="diffuse").items():
        assert np.all((n >= 0) & (n <= h))
        lsms, hs = condition_losses(loss)[c]
        exact = ((1 - lsms)[:, None] * h[:, :2]).sum() + ((1 - hs) * h[:, 2]).sum()
        assert abs(n.sum() - exact) <= 3, c


def test_one_ihc_counts_keep_128_total():
    """3,000 CFs, one IHC each: whole fibers per CF following red(CF), 128-CF total."""
    cfs = wu_cfs(3000)
    total = int(healthy_counts().sum())
    h = one_ihc_counts(cfs, total)
    assert h.sum() == total == 29998
    np.testing.assert_array_equal(h[:, 0], h[:, 1])
    n = h.sum(axis=1)
    np.testing.assert_allclose(n, red_curve(cfs) * total / red_curve(cfs).sum(), atol=0.6)
    assert n.min() >= 1
