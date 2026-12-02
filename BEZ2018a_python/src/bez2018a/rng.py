"""Random-number handling.

The model accepts any of: ``None`` (fresh entropy), an ``int`` seed, a
:class:`numpy.random.Generator` or a :class:`numpy.random.RandomState`.

A ``RandomState`` seeded with ``s`` produces the same uniform numbers as
MATLAB after ``rng(s, 'twister')``, so it reproduces the MEX spike generator
exactly when the fGn is also matched (see ``tests/``).
"""

import numpy as np


def as_rng(rng):
    """Return a Generator or RandomState for ``rng``."""
    if rng is None or isinstance(rng, (int, np.integer, np.random.SeedSequence)):
        return np.random.default_rng(rng)
    if isinstance(rng, (np.random.Generator, np.random.RandomState)):
        return rng
    raise TypeError(f"Unsupported random generator: {type(rng)!r}")


def uniform(rng, n):
    """``n`` uniform numbers in [0, 1) (MATLAB ``rand(1, n)``)."""
    if isinstance(rng, np.random.RandomState):
        return rng.random_sample(int(n))
    return rng.random(int(n))


def standard_normal(rng, n):
    """``n`` standard normal numbers (MATLAB ``randn(1, n)``)."""
    return rng.standard_normal(int(n))


def fiber_seed(seed, *key):
    """Independent, reproducible stream for one fiber.

    ``key`` is e.g. ``(cf_index, fiber_type, fiber_index)``. The stream does
    not depend on how many other fibers are simulated, so a smaller
    population is an exact subset of a larger one.
    """
    if seed is None:
        return None
    if isinstance(seed, np.random.SeedSequence):
        entropy = seed.entropy
        prefix = tuple(seed.spawn_key)
    else:
        entropy = int(seed)
        prefix = ()
    return np.random.SeedSequence(entropy, spawn_key=prefix + tuple(int(k) for k in key))
