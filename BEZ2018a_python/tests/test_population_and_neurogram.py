import numpy as np

from bez2018a import generate_an_population, generate_neurogram, load_an_population, tone
from bez2018a.neurogram import fibers_per_cf


def test_bundled_populations():
    p = load_an_population("5_5_12")
    assert p.numcfs == 50 and p.size() == (5, 5, 12)
    assert load_an_population("23_23_55").size() == (23, 23, 55)
    assert np.all(p.sponts["HS"] >= 18) and np.all(p.sponts["LS"] <= 0.2)


def test_generate_population_ranges(tmp_path):
    p = generate_an_population(10, (4, 4, 8), rng=0, save_path=tmp_path / "pop.mat")
    assert p.sponts["LS"].shape == (10, 4)
    assert p.sponts["LS"].min() >= 1e-3 and p.sponts["LS"].max() <= 0.2
    assert p.sponts["MS"].min() >= 0.2 and p.sponts["MS"].max() <= 18
    assert p.sponts["HS"].min() >= 18 and p.sponts["HS"].max() <= 180
    assert np.all((p.tabss["HS"] >= 1.5 * 139e-6) & (p.tabss["HS"] <= 1.5 * 461e-6))
    q = load_an_population(tmp_path / "pop.mat")
    for t in ("LS", "MS", "HS"):
        np.testing.assert_array_equal(q.sponts[t], p.sponts[t])
        np.testing.assert_array_equal(q.trels[t], p.trels[t])


def test_fibers_per_cf_uses_matlab_rounding():
    # MATLAB round(2.5) = 3, Python round(2.5) = 2
    assert fibers_per_cf([0.5, 0.5, 1.0], (5, 5, 12)) == (3, 3, 12)
    assert fibers_per_cf([0.468, 0.468, 1.0], (5, 5, 12)) == (2, 2, 12)


def _small_neurogram(n_jobs, **kw):
    stim = tone(1e3, 65, 0.05, 44000)
    cfs = np.array([500.0, 1000.0, 4000.0])
    return generate_neurogram(stim, 44000, 2, [250, 8000], [10, 40], CFs=cfs, seed=7, n_jobs=n_jobs, **kw)


def test_neurogram_shapes_and_reproducibility():
    a = _small_neurogram(1)
    assert a.ft["HS"].shape[0] == 3 and a.mr["LS"].shape[0] == 3
    assert a.t_ft.size == a.ft["HS"].shape[1] and a.t_mr.size == a.mr["HS"].shape[1]
    assert a.mr_total.sum() > 0
    b = _small_neurogram(2)
    for t in ("LS", "MS", "HS"):
        np.testing.assert_array_equal(a.ft[t], b.ft[t])
        np.testing.assert_array_equal(a.mr[t], b.mr[t])


def test_synaptopathy_is_a_subset():
    """Fewer surviving fibers give exactly the surviving fibers' output."""
    full = _small_neurogram(1)
    reduced = _small_neurogram(1, ls_survival=0.0, ms_survival=0.0)
    np.testing.assert_array_equal(full.ft["HS"], reduced.ft["HS"])
    assert reduced.ft["LS"].sum() == 0 and reduced.ft["MS"].sum() == 0


def test_repeats_equal_single_runs():
    from bez2018a import generate_neurogram_repeats

    stim = tone(1e3, 65, 0.05, 44000)
    cfs = np.array([500.0, 2000.0])
    reps = generate_neurogram_repeats(stim, 44000, 2, [250, 8000], [10, 40], 0.5, 0.5, 1.0,
                                      reps=[1, 2], seed=11, CFs=cfs, noise_type=1)
    for r, res in zip([1, 2], reps):
        single = generate_neurogram(stim, 44000, 2, [250, 8000], [10, 40], 0.5, 0.5, 1.0,
                                    CFs=cfs, seed=11, rep=r, noise_type=1)
        for t in ("LS", "MS", "HS"):
            np.testing.assert_array_equal(res.ft[t], single.ft[t])
            np.testing.assert_array_equal(res.mr[t], single.mr[t])
    assert not np.array_equal(reps[0].ft["HS"], reps[1].ft["HS"])


def test_conditions_share_fibers():
    from bez2018a import generate_condition_neurograms, generate_neurogram_repeats

    stim = tone(2e3, 65, 0.05, 44000)
    cfs = np.array([1000.0, 3000.0])
    conds = {"NO_CND": (1, 1, 1), "LS_MS": (0.5, 0.5, 1), "all": (0.5, 0.5, 0.5)}
    joint = generate_condition_neurograms(stim, 44000, 2, [250, 8000], [10, 40], conds,
                                          reps=[1, 2], seed=5, CFs=cfs)
    for name, surv in conds.items():
        alone = generate_neurogram_repeats(stim, 44000, 2, [250, 8000], [10, 40], *surv,
                                           reps=[1, 2], seed=5, CFs=cfs)
        for a, b in zip(joint[name], alone):
            assert a.numsponts == b.numsponts
            for t in ("LS", "MS", "HS"):
                np.testing.assert_array_equal(a.ft[t], b.ft[t])
                np.testing.assert_array_equal(a.mr[t], b.mr[t])
