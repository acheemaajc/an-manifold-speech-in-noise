"""Populations of AN fibers (spont rates and refractory periods).

Port of ``generateANpopulation.m`` plus loading/saving of the MATLAB
``ANpopulation.mat`` files (``sponts``, ``tabss`` and ``trels`` structs
with ``LS``, ``MS`` and ``HS`` fields of size ``numcfs x numsponts``).
"""

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
import scipy.io as sio

from .rng import as_rng, standard_normal, uniform

FIBER_TYPES = ("LS", "MS", "HS")

# Absolute and relative refractory period ranges
TABS_MAX = 1.5 * 461e-6
TABS_MIN = 1.5 * 139e-6
TREL_MAX = 894e-6
TREL_MIN = 131e-6

# (mean, sd, min, max) of the spont-rate distribution for each fiber type
SPONT_DISTRIBUTIONS = {
    "LS": (0.1, 0.1, 1e-3, 0.2),
    "MS": (4.0, 4.0, 0.2, 18.0),
    "HS": (70.0, 30.0, 18.0, 180.0),
}

BUNDLED_POPULATIONS = {
    # 5 LS, 5 MS and 12 HS fibers per CF (50 CFs): the 22-fiber population
    "5_5_12": "ANpopulation_5_5_12.mat",
    # 23 LS, 23 MS and 55 HS fibers per CF (50 CFs)
    "23_23_55": "ANpopulation.mat",
}


@dataclass
class ANPopulation:
    """Spont rates (/s), absolute and relative refractory periods (s)."""

    sponts: dict
    tabss: dict
    trels: dict

    @property
    def numcfs(self):
        return self.sponts["HS"].shape[0]

    def size(self):
        """Number of LS, MS and HS fibers per CF."""
        return tuple(self.sponts[t].shape[1] for t in FIBER_TYPES)

    def is_large_enough(self, numcfs, numsponts):
        return self.numcfs >= numcfs and all(
            self.sponts[t].shape[1] >= n for t, n in zip(FIBER_TYPES, numsponts))

    def fiber(self, cf_index, fiber_type, index):
        """(spont, tabs, trel) of one fiber."""
        return (float(self.sponts[fiber_type][cf_index, index]),
                float(self.tabss[fiber_type][cf_index, index]),
                float(self.trels[fiber_type][cf_index, index]))

    def concat(self, cf_index, numsponts):
        """Concatenated LS, MS, HS fiber parameters at one CF (as in the MATLAB tests)."""
        cols = []
        for arr in (self.sponts, self.tabss, self.trels):
            cols.append(np.concatenate([arr[t][cf_index, :n] for t, n in zip(FIBER_TYPES, numsponts)]))
        return tuple(cols)

    def save(self, path):
        """Save as a MATLAB-compatible ``.mat`` file."""
        sio.savemat(str(path), {
            "sponts": {t: self.sponts[t] for t in FIBER_TYPES},
            "tabss": {t: self.tabss[t] for t in FIBER_TYPES},
            "trels": {t: self.trels[t] for t in FIBER_TYPES},
        })


def generate_an_population(numcfs, numsponts, rng=None, save_path=None):
    """Generate a population of AN fibers (``generateANpopulation.m``).

    Parameters
    ----------
    numcfs : int
        Number of CFs.
    numsponts : sequence of 3 ints
        Number of LS, MS and HS fibers per CF.
    rng : seed, Generator or RandomState, optional
    save_path : path, optional
        If given, the population is saved there as a ``.mat`` file. (The
        MATLAB function always overwrote ``ANpopulation.mat``.)
    """
    rng = as_rng(rng)
    sponts, tabss, trels = {}, {}, {}
    for t, n in zip(FIBER_TYPES, numsponts):
        mean, sd, lo, hi = SPONT_DISTRIBUTIONS[t]
        shape = (numcfs, int(n))
        # MATLAB fills arrays column by column: draw in Fortran order
        z = standard_normal(rng, numcfs * int(n)).reshape(shape, order="F")
        sponts[t] = np.minimum(np.maximum(mean + sd * z, lo), hi)
        refrand = uniform(rng, numcfs * int(n)).reshape(shape, order="F")
        tabss[t] = (TABS_MAX - TABS_MIN) * refrand + TABS_MIN
        trels[t] = (TREL_MAX - TREL_MIN) * refrand + TREL_MIN
    pop = ANPopulation(sponts, tabss, trels)
    if save_path is not None:
        pop.save(save_path)
    return pop


def nested_population(base, numsponts, rng=None):
    """A population whose first fibers of each type are those of ``base``.

    Extra fibers are drawn from the same distributions as
    :func:`generate_an_population`; if ``numsponts`` is smaller than
    ``base``, its first fibers are kept. Build the largest population from
    the base first, then smaller ones by truncating it, to get e.g.
    22 within 100 within 600 fibers per CF.
    """
    rng = as_rng(rng)
    sponts, tabss, trels = {}, {}, {}
    numcfs = base.numcfs
    for t, n in zip(FIBER_TYPES, numsponts):
        n = int(n)
        n_base = base.sponts[t].shape[1]
        if n <= n_base:
            sponts[t] = base.sponts[t][:, :n].copy()
            tabss[t] = base.tabss[t][:, :n].copy()
            trels[t] = base.trels[t][:, :n].copy()
            continue
        extra = generate_an_population(numcfs, {"LS": (n - n_base, 0, 0), "MS": (0, n - n_base, 0),
                                                "HS": (0, 0, n - n_base)}[t], rng=rng)
        sponts[t] = np.hstack([base.sponts[t], extra.sponts[t]])
        tabss[t] = np.hstack([base.tabss[t], extra.tabss[t]])
        trels[t] = np.hstack([base.trels[t], extra.trels[t]])
    return ANPopulation(sponts, tabss, trels)


def load_an_population(path="5_5_12"):
    """Load a population from a ``.mat`` file or a bundled name.

    ``"5_5_12"`` (the default) and ``"23_23_55"`` are the populations
    shipped with the MATLAB project.
    """
    if str(path) in BUNDLED_POPULATIONS:
        ref = resources.files("bez2018a") / "data" / "populations" / BUNDLED_POPULATIONS[str(path)]
        with resources.as_file(ref) as p:
            return _load_mat(p)
    return _load_mat(Path(path))


def _load_mat(path):
    d = sio.loadmat(str(path), squeeze_me=False, struct_as_record=True)
    if "tabss" not in d:
        raise ValueError(f"{path} has no tabss variable; regenerate the population")

    def unpack(s):
        return {t: np.atleast_2d(np.asarray(s[t][0, 0], dtype=float)) for t in FIBER_TYPES}

    return ANPopulation(unpack(d["sponts"]), unpack(d["tabss"]), unpack(d["trels"]))


def get_an_population(numcfs, numsponts, path="5_5_12", rng=None):
    """Load a population, or generate a new one if it is too small.

    Mirrors the logic at the top of the MATLAB neurogram/test scripts.
    """
    if isinstance(path, ANPopulation):
        pop = path
    else:
        try:
            pop = load_an_population(path)
        except FileNotFoundError:
            pop = None
    if pop is None or not pop.is_large_enough(numcfs, numsponts):
        print("Saved population of AN fibers is too small or missing - generating a new population")
        pop = generate_an_population(numcfs, numsponts, rng=rng)
    return pop


generateANpopulation = generate_an_population
