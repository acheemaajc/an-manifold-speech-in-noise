"""Behaviour of the model beyond the MATLAB reference cases."""

import numpy as np
import pytest

from bez2018a import model_ihc, model_synapse, tone
from bez2018a.analysis import psth_rate

FS = 100e3


def test_ihc_input_checks():
    pin = np.zeros(100)
    with pytest.raises(ValueError):
        model_ihc(pin, 25e3, 1, 1 / FS, 0.01, 1, 1, 2)  # above 20 kHz for human
    with pytest.raises(ValueError):
        model_ihc(pin, 1e3, 1, 1 / FS, 0.0001, 1, 1, 2)  # reptime shorter than stimulus
    with pytest.raises(ValueError):
        model_ihc(pin, 1e3, 1, 1 / FS, 0.01, 1.5, 1, 2)
    with pytest.raises(ValueError):
        model_ihc(pin, 1e3, 1, 1 / FS, 0.01, 1, 1, 4)


def test_synapse_input_checks():
    v = np.zeros(1000)
    with pytest.raises(ValueError):
        model_synapse(v, 1e3, 1, 1 / FS, 1, 0, 200, 6e-4, 6e-4, 1)
    with pytest.raises(ValueError):
        model_synapse(v, 1e3, 1, 1 / FS, 1, 0, 50, 30e-3, 6e-4, 1)
    with pytest.raises(ValueError):
        model_synapse(v, 1e3, 1, 1 / FS, 1, 0, 50, 6e-4, 6e-4, 5)


def test_ihc_repetitions_and_delay():
    pin = tone(1e3, 60, 0.02, FS)
    one = model_ihc(pin, 1e3, 1, 1 / FS, 0.04, 1, 1, 2)
    three = model_ihc(pin, 1e3, 3, 1 / FS, 0.04, 1, 1, 2)
    assert one.size == 4000 and three.size == 12000
    np.testing.assert_array_equal(three[:4000], one)
    # Output is delayed: the first samples are exactly zero
    assert np.all(one[:10] == 0)


def test_seed_reproducible():
    pin = tone(2e3, 50, 0.05, FS)
    v = model_ihc(pin, 2e3, 5, 1 / FS, 0.1, 1, 1, 2)
    a = model_synapse(v, 2e3, 5, 1 / FS, 1, 0, 60, 6e-4, 6e-4, 1, rng=3).psth
    b = model_synapse(v, 2e3, 5, 1 / FS, 1, 0, 60, 6e-4, 6e-4, 1, rng=3).psth
    c = model_synapse(v, 2e3, 5, 1 / FS, 1, 0, 60, 6e-4, 6e-4, 1, rng=4).psth
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.slow
def test_spontaneous_rate():
    """Spont activity of a high-spont fiber is close to its nominal rate."""
    v = np.zeros(int(5 * FS))
    psth = model_synapse(v, 1e3, 1, 1 / FS, 1, 0, 70, 6e-4, 6e-4, 1, rng=0).psth
    rate = psth.sum() / 5
    assert 45 < rate < 90


@pytest.mark.slow
def test_rate_level_function():
    """Driven rate grows with level and saturates for a high-spont fiber."""
    rng = np.random.default_rng(1)
    rates = []
    for db in (-10, 20, 50, 80):
        pin = tone(4e3, db, 0.05, FS)
        v = model_ihc(pin, 4e3, 50, 1 / FS, 0.1, 1, 1, 1)
        psth = model_synapse(v, 4e3, 50, 1 / FS, 1, 0, 70, 6e-4, 6e-4, 1, rng=rng).psth
        r = psth_rate(psth, FS, 0.5e-3, 50)
        rates.append(r[4:105].mean())
    assert rates[0] < rates[1] < rates[2]
    assert rates[3] > 150
    assert abs(rates[3] - rates[2]) < 0.35 * rates[3]


def test_ohc_loss_raises_threshold():
    pin = tone(2e3, 30, 0.05, FS)
    normal = model_ihc(pin, 2e3, 1, 1 / FS, 0.06, 1.0, 1, 2)
    impaired = model_ihc(pin, 2e3, 1, 1 / FS, 0.06, 0.0, 1, 2)
    assert np.ptp(impaired) < 0.5 * np.ptp(normal)
