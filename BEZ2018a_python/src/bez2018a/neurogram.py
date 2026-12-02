"""Neurograms for a population of AN fibers with hearing loss and synaptopathy.

Port of ``generate_neurogram_BEZ2018a.m`` / ``..._parallelized.m``: 50 CFs
log-spaced from 125 Hz to 16 kHz, Cohc/Cihc fitted to an audiogram, and
separate fine-timing (FT) and mean-rate (MR) neurograms for low-, medium-
and high-spont-rate fibers.
"""

import math
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from .audiogram import fit_audiogram
from .ihc import model_ihc
from .matlab_compat import interp1_linear_extrap, matlab_round, resample
from .population import FIBER_TYPES, ANPopulation, generate_an_population, load_an_population
from .rng import fiber_seed
from .synapse import model_synapse

FS_MODEL = 100e3  # model sampling rate (Hz)
PSTH_BINWIDTH_MR = 100e-6  # mean-rate bin width (s)
WINDUR_FT = 64  # Hamming smoothing window for FT neurograms (samples at 100 kHz)
WINDUR_MR = 128  # Hamming smoothing window for MR neurograms (MR bins)


@dataclass
class NeurogramResult:
    """Neurograms (``numcfs x time``) for each fiber type."""

    ft: dict  # fine-timing neurograms, keys 'LS', 'MS', 'HS'
    mr: dict  # mean-rate neurograms, keys 'LS', 'MS', 'HS'
    t_ft: np.ndarray
    t_mr: np.ndarray
    CFs: np.ndarray
    cohcs: np.ndarray = field(default=None)
    cihcs: np.ndarray = field(default=None)
    numsponts: tuple = field(default=None)

    @property
    def ft_total(self):
        return sum(self.ft[t] for t in FIBER_TYPES)

    @property
    def mr_total(self):
        return sum(self.mr[t] for t in FIBER_TYPES)

    def to_mat_dict(self):
        """Variables named as in the MATLAB ``*_neurogram_data.mat`` files."""
        out = {}
        for t in FIBER_TYPES:
            out[f"neurogram_ft_{t}"] = self.ft[t]
            out[f"neurogram_mr_{t}"] = self.mr[t]
        out["t_ft"] = self.t_ft
        out["t_mr"] = self.t_mr
        out["CFs"] = self.CFs
        return out


def default_cfs(numcfs=50, cf_min=125.0, cf_max=16e3):
    """``logspace(log10(cf_min), log10(cf_max), numcfs)``."""
    return np.logspace(np.log10(cf_min), np.log10(cf_max), numcfs)


def fibers_per_cf(survival, numsponts_healthy):
    """Number of LS, MS, HS fibers left after synaptopathy (MATLAB ``round``)."""
    survival = np.asarray(survival, dtype=float)
    healthy = np.asarray(numsponts_healthy, dtype=float)
    return tuple(int(n) for n in matlab_round(survival * healthy))


def _simulate_cf(cf_index, cf, cohc, cihc, pin, simdur, species, fibers, noise_type, implnt,
                 expliketype, fs, seed, reps, numsponts_list):
    """All fibers at one CF, for each repeat in ``reps``.

    ``fibers`` maps fiber type to a list of ``(index, spont, tabs, trel)``
    covering the largest fiber count in ``numsponts_list``. Each entry of
    ``numsponts_list`` (LS, MS, HS counts) gives one neurogram, summed over
    the first fibers of each type; because every fiber has its own seed,
    smaller counts are exact subsets of larger ones. The IHC output is
    computed once and shared. Returns ``(cf_index, out)`` with
    ``out[rep][k] = (ft_rows, mr_rows)`` for ``numsponts_list[k]``, already
    decimated.
    """
    tdres = 1 / fs
    vihc = model_ihc(pin, cf, 1, tdres, simdur, cohc, cihc, species)
    psthbins = int(round(PSTH_BINWIDTH_MR * fs))  # FT bins per MR bin
    if vihc.size % psthbins:
        raise ValueError("PSTH length is not a whole number of mean-rate bins")
    smw_ft = signal.windows.hamming(WINDUR_FT, sym=True)
    smw_mr = signal.windows.hamming(WINDUR_MR, sym=True)
    step_ft = math.ceil(WINDUR_FT / 2)
    step_mr = math.ceil(WINDUR_MR / 2)

    out = []
    for rep in reps:
        rep_key = () if rep is None else (rep,)
        rows = [({}, {}) for _ in numsponts_list]
        for type_index, fiber_type in enumerate(FIBER_TYPES):
            # Partial PSTH sums after the first n fibers, for each n needed
            wanted = {ns[type_index] for ns in numsponts_list}
            partial = {0: np.zeros(vihc.size)} if 0 in wanted else {}
            psth_sum = np.zeros(vihc.size)
            for idx, spont, tabs, trel in fibers[fiber_type]:
                rng = None if seed is None else fiber_seed(seed, *rep_key, cf_index, type_index, idx)
                res = model_synapse(vihc, cf, 1, tdres, noise_type, implnt, spont, tabs, trel,
                                    expliketype, rng=rng)
                psth_sum += res.psth
                if idx + 1 in wanted:
                    partial[idx + 1] = psth_sum.copy()
            for k, ns in enumerate(numsponts_list):
                p = partial[ns[type_index]]
                psth_mr = p.reshape(-1, psthbins).sum(axis=1)
                # Smoothing is linear, so filtering the summed PSTH equals summing
                # the per-fiber filtered PSTHs of the MATLAB code
                # Copy the decimated samples: a slice would keep the whole
                # full-rate array alive (about 1 MB per row and repeat)
                rows[k][0][fiber_type] = signal.lfilter(smw_ft, 1.0, p)[::step_ft].copy()
                rows[k][1][fiber_type] = signal.lfilter(smw_mr, 1.0, psth_mr)[::step_mr].copy()
        out.append(rows)
    return cf_index, out


def generate_neurogram(stim, fs_stim, species, ag_fs, ag_dbloss,
                       ls_survival=1.0, ms_survival=1.0, hs_survival=1.0, *,
                       numsponts_healthy=(5, 5, 12), population="5_5_12", CFs=None,
                       noise_type=0, implnt=0, expliketype=1, fs=FS_MODEL,
                       seed=None, rep=None, n_jobs=1, executor=None, verbose=False):
    """Fine-timing and mean-rate neurograms for one stimulus and one listener.

    Equivalent to ``generate_neurogram_BEZ2018a(stim,Fs_stim,species,ag_fs,
    ag_dbloss,LS_loss,MS_loss,HS_loss)``.

    Parameters
    ----------
    stim : array_like
        Stimulus in Pa.
    fs_stim : float
        Stimulus sampling rate (Hz).
    species : int
        1 cat, 2 human (Shera), 3 human (Glasberg & Moore).
    ag_fs, ag_dbloss : array_like
        Audiogram frequencies (Hz) and hearing loss (dB).
    ls_survival, ms_survival, hs_survival : float
        Fraction of LS, MS and HS fibers that survive (the MATLAB code calls
        these ``LS_loss`` etc.; 1 means no synaptopathy).
    numsponts_healthy : tuple of 3 ints
        LS, MS and HS fibers per CF in a healthy ear. (5, 5, 12) is used by
        the serial MATLAB generator; the parallel one was last set to
        (23, 23, 55).
    population : str, path or ANPopulation
        Fiber parameters. ``"5_5_12"`` and ``"23_23_55"`` are the bundled
        MATLAB populations. If too small, a new one is generated.
    CFs : array_like, optional
        Characteristic frequencies; default 50 log-spaced from 125 Hz to 16 kHz.
    noise_type, implnt, expliketype : int
        Synapse options (defaults: frozen fGn, approximate power law, softplus).
    fs : float
        Model sampling rate (100 kHz).
    seed : int, optional
        Seed for the spike generators. Each fiber gets its own stream keyed
        by (rep, CF index, fiber type, fiber index), so results do not
        depend on ``n_jobs``, and fewer surviving fibers are an exact subset
        of more. ``None`` uses fresh entropy (like MATLAB's global stream).
    rep : int, optional
        Repetition number, added to the seed key for repeated simulations.
    n_jobs : int
        Number of worker processes over CFs (ignored if ``executor`` is given).
    executor : concurrent.futures.Executor, optional
        Reuse an existing pool across many neurograms.
    """
    CFs = default_cfs() if CFs is None else np.asarray(CFs, dtype=float)
    numcfs = CFs.size

    dbloss = interp1_linear_extrap(ag_fs, ag_dbloss, CFs)
    cohcs, cihcs, _ = fit_audiogram(CFs, dbloss, species)

    if not isinstance(population, ANPopulation):
        population = load_an_population(population)
    if not population.is_large_enough(numcfs, numsponts_healthy):
        if verbose:
            print("Population of AN fibers is too small - generating a new population")
        population = generate_an_population(numcfs, numsponts_healthy, rng=seed)

    numsponts = fibers_per_cf([ls_survival, ms_survival, hs_survival], numsponts_healthy)

    stim100k = resample(np.asarray(stim, dtype=float).ravel(), fs, fs_stim)
    T = stim100k.size / fs
    simdur = math.ceil(T * 1.2 / PSTH_BINWIDTH_MR) * PSTH_BINWIDTH_MR

    return _run_cfs(stim100k, simdur, species, CFs, cohcs, cihcs, population, [numsponts],
                    noise_type, implnt, expliketype, fs, seed, [rep], n_jobs, executor, verbose)[0][0]


def generate_neurogram_repeats(stim, fs_stim, species, ag_fs, ag_dbloss,
                               ls_survival=1.0, ms_survival=1.0, hs_survival=1.0, *,
                               reps=range(1, 11), seed, numsponts_healthy=(5, 5, 12),
                               population="5_5_12", CFs=None, noise_type=1, implnt=0,
                               expliketype=1, fs=FS_MODEL, n_jobs=1, executor=None, verbose=False):
    """Several seeded repeats of the neurograms for one stimulus and listener.

    Repeat ``r`` equals ``generate_neurogram(..., seed=seed, rep=r)``, but the
    IHC stage is computed once per CF and shared by all repeats. Note the
    default ``noise_type=1`` (independent synapse noise per fiber and repeat);
    use 0 for the paper's frozen noise.

    Returns a list of :class:`NeurogramResult`, one per repeat.
    """
    out = generate_condition_neurograms(
        stim, fs_stim, species, ag_fs, ag_dbloss, {"x": (ls_survival, ms_survival, hs_survival)},
        reps=reps, seed=seed, numsponts_healthy=numsponts_healthy, population=population, CFs=CFs,
        noise_type=noise_type, implnt=implnt, expliketype=expliketype, fs=fs, n_jobs=n_jobs,
        executor=executor, verbose=verbose)
    return out["x"]


def generate_condition_neurograms(stim, fs_stim, species, ag_fs, ag_dbloss, survivals, *,
                                  reps=range(1, 11), seed, numsponts_healthy=(5, 5, 12),
                                  population="5_5_12", CFs=None, noise_type=1, implnt=0,
                                  expliketype=1, fs=FS_MODEL, n_jobs=1, executor=None,
                                  verbose=False):
    """Seeded repeats of the neurograms for several synaptopathy conditions at once.

    ``survivals`` maps a condition name to its (LS, MS, HS) surviving
    fractions. Every fiber's random stream depends only on (seed, rep, CF,
    fiber type, fiber index), so a condition with fewer fibers is the sum of
    a subset of the fibers of one with more. The fibers are therefore
    simulated once, for the largest condition, and each condition's
    neurogram is the sum over its first ``round(survival x n)`` fibers of
    each type. The result is identical to simulating each condition
    separately with :func:`generate_neurogram_repeats`.

    Returns ``{condition: [NeurogramResult per repeat]}``.
    """
    names = list(survivals)
    counts = {c: fibers_per_cf(survivals[c], numsponts_healthy) for c in names}
    if not isinstance(population, ANPopulation):
        population = load_an_population(population)
    ncf = default_cfs().size if CFs is None else np.size(CFs)
    if not population.is_large_enough(ncf, numsponts_healthy):
        raise ValueError(f"Population {population.size()} is smaller than {tuple(numsponts_healthy)}")
    return generate_count_neurograms(
        stim, fs_stim, species, ag_fs, ag_dbloss, counts, reps=reps, seed=seed,
        population=population, CFs=CFs, noise_type=noise_type, implnt=implnt,
        expliketype=expliketype, fs=fs, n_jobs=n_jobs, executor=executor, verbose=verbose)


def generate_count_neurograms(stim, fs_stim, species, ag_fs, ag_dbloss, counts, *,
                              reps=(None,), seed, population, CFs=None, noise_type=1, implnt=0,
                              expliketype=1, fs=FS_MODEL, n_jobs=1, executor=None, verbose=False):
    """Neurograms for several conditions given as fiber counts, which may differ per CF.

    ``counts`` maps a condition name to its (LS, MS, HS) fiber counts: either
    one triple for every CF, or an integer array of shape ``(numcfs, 3)``.
    Each condition's neurogram at a CF is the sum over the first fibers of
    each type there, so, as in :func:`generate_condition_neurograms`, the
    fibers are simulated once and conditions with fewer fibers are exact
    subsets of those with more. ``reps=(None,)`` gives a single run whose
    seeds do not include a repeat number.

    Returns ``{condition: [NeurogramResult per repeat]}``; ``numsponts`` of
    each result is the condition's counts as given.
    """
    if seed is None:
        raise ValueError("A seed is needed so that conditions share fibers")
    CFs = default_cfs() if CFs is None else np.asarray(CFs, dtype=float)
    dbloss = interp1_linear_extrap(ag_fs, ag_dbloss, CFs)
    cohcs, cihcs, _ = fit_audiogram(CFs, dbloss, species)
    if not isinstance(population, ANPopulation):
        population = load_an_population(population)
    names = list(counts)
    numsponts_list = []
    for c in names:
        ns = counts[c]
        if np.ndim(ns) == 1:
            ns = tuple(int(n) for n in ns)
        else:
            ns = np.asarray(ns, dtype=int)
            if ns.shape != (CFs.size, len(FIBER_TYPES)):
                raise ValueError(f"{c}: counts must have shape ({CFs.size}, 3), not {ns.shape}")
        numsponts_list.append(ns)
    largest = np.max([np.broadcast_to(ns, (CFs.size, 3)) for ns in numsponts_list], axis=0)
    if population.numcfs < CFs.size or any(population.sponts[t].shape[1] < largest[:, k].max()
                                            for k, t in enumerate(FIBER_TYPES)):
        raise ValueError(f"Population {population.size()} x {population.numcfs} CFs is too small")
    stim100k = resample(np.asarray(stim, dtype=float).ravel(), fs, fs_stim)
    simdur = math.ceil(stim100k.size / fs * 1.2 / PSTH_BINWIDTH_MR) * PSTH_BINWIDTH_MR
    per_rep = _run_cfs(stim100k, simdur, species, CFs, cohcs, cihcs, population, numsponts_list,
                       noise_type, implnt, expliketype, fs, seed, list(reps), n_jobs, executor, verbose)
    return {c: [rep_results[k] for rep_results in per_rep] for k, c in enumerate(names)}


def _run_cfs(stim100k, simdur, species, CFs, cohcs, cihcs, population, numsponts_list, noise_type,
             implnt, expliketype, fs, seed, reps, n_jobs, executor, verbose):
    """Simulate every CF (serially or in worker processes) and assemble the neurograms.

    Each entry of ``numsponts_list`` is one (LS, MS, HS) triple for every CF
    or a ``(numcfs, 3)`` array of counts per CF.
    Returns ``out[rep][k]``: a NeurogramResult for ``numsponts_list[k]``.
    """
    numcfs = CFs.size
    jobs = []
    for i, cf in enumerate(CFs):
        cf_counts = [tuple(int(n) for n in (ns if isinstance(ns, tuple) else ns[i]))
                     for ns in numsponts_list]
        max_counts = [max(ns[t] for ns in cf_counts) for t in range(len(FIBER_TYPES))]
        fibers = {t: [(idx,) + population.fiber(i, t, idx) for idx in range(n)]
                  for t, n in zip(FIBER_TYPES, max_counts)}
        jobs.append((i, float(cf), float(cohcs[i]), float(cihcs[i]), stim100k, simdur, species,
                     fibers, noise_type, implnt, expliketype, fs, seed, reps, cf_counts))

    results = [None] * numcfs
    own_executor = None
    if executor is None and n_jobs != 1:
        own_executor = ProcessPoolExecutor(max_workers=None if n_jobs in (-1, 0) else n_jobs)
        executor = own_executor
    try:
        if isinstance(executor, Executor):
            futures = [executor.submit(_simulate_cf, *job) for job in jobs]
            for done, fut in enumerate(futures, 1):
                i, per_rep = fut.result()
                results[i] = per_rep
                if verbose:
                    print(f"CF {done}/{numcfs}", flush=True)
        else:
            for job in jobs:
                i, per_rep = _simulate_cf(*job)
                results[i] = per_rep
                if verbose:
                    print(f"CF {i + 1}/{numcfs} ({CFs[i]:.0f} Hz)", flush=True)
    finally:
        if own_executor is not None:
            own_executor.shutdown()

    step_ft = math.ceil(WINDUR_FT / 2)
    step_mr = math.ceil(WINDUR_MR / 2)
    out = []
    for r in range(len(reps)):
        per_cond = []
        for k, numsponts in enumerate(numsponts_list):
            ft = {t: np.vstack([results[i][r][k][0][t] for i in range(numcfs)]) for t in FIBER_TYPES}
            mr = {t: np.vstack([results[i][r][k][1][t] for i in range(numcfs)]) for t in FIBER_TYPES}
            t_ft = np.arange(ft["HS"].shape[1]) * step_ft / fs
            t_mr = np.arange(mr["HS"].shape[1]) * step_mr * PSTH_BINWIDTH_MR
            per_cond.append(NeurogramResult(ft, mr, t_ft, t_mr, CFs, cohcs, cihcs, numsponts))
        out.append(per_cond)
    return out


generate_neurogram_BEZ2018a = generate_neurogram
