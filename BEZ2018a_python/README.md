# bez2018a — BEZ2018a auditory-nerve model in Python

A Python port of the MATLAB/C **BEZ2018a** auditory-periphery model of the
Carney, Bruce and Zilany labs, together with the hearing-loss, synaptopathy
and neurogram tools from the `BEZ2018a_model` project folder.

The model code is a line-by-line translation of the C MEX sources, compiled
with [numba](https://numba.pydata.org/). It needs no MATLAB and no C compiler.
It reproduces the MEX files to floating-point round-off and, given the same
random numbers, produces **identical spike trains** (see [Validation](#validation)).

> Bruce, I.C., Erfani, Y., and Zilany, M.S.A. (2018). "A phenomenological model of the
> synapse between the inner hair cell and auditory nerve: Implications of limited
> neurotransmitter release sites," *Hearing Research* 360:40–54.
>
> Bruce, I., Buller, A., and Zilany, M. (2023). "Modeling of auditory nerve fiber
> input/output functions near threshold," Acoustics 2023, Sydney, Australia.

Please cite both papers if you publish results from this code. The original
README and change log are in [`docs/`](docs/).

## Installation

```bash
pip install -e ".[all]"
```

The core model needs only `numpy`, `scipy` and `numba`. The `project` extra
adds `pandas`, `openpyxl` and `soundfile` (Excel and WAV input), `plot` adds
`matplotlib`, and `test` adds `pytest`. The first call of each model function
compiles it (a few seconds). The compiled code is cached in `__pycache__`.

On an exFAT/FAT drive, macOS writes `._*` metadata files that make
setuptools fail during `pip install`. Either install from a copy of the repo
on the internal (APFS) disk, or skip installation and run with
`PYTHONPATH=src` from the repo root.

## Quick start

```python
import numpy as np
from bez2018a import model_ihc, model_synapse, tone

fs = 100e3                                  # model sampling rate (Hz)
pin = tone(1e3, 60, 50e-3, fs)              # 1 kHz, 60 dB SPL, 50 ms, 2.5 ms ramps
vihc = model_ihc(pin, cf=1e3, nrep=100, tdres=1/fs, reptime=0.2,
                 cohc=1.0, cihc=1.0, species=1)
out = model_synapse(vihc, cf=1e3, nrep=100, tdres=1/fs, noise_type=1, implnt=0,
                    spont=100, tabs=0.6e-3, trel=0.6e-3, expliketype=1, rng=0)
out.psth, out.meanrate, out.varrate, out.synout, out.trd_vector, out.trel_vector
```

Arguments keep the MATLAB order, so `model_ihc(pin, CF, nrep, dt, reptime, cohc, cihc, species)`
and `model_synapse(vihc, CF, nrep, dt, noiseType, implnt, spont, tabs, trel, expliketype)`
work as written in MATLAB code. MATLAB-style aliases (`model_IHC_BEZ2018a`,
`fitaudiogram2`, `generateANpopulation`, ...) are also exported.

### Neurograms for a listener with hearing loss and synaptopathy

```python
from bez2018a import generate_neurogram
from bez2018a.stimuli import load_stimulus

stim, fs_stim = load_stimulus("assets/defineit.wav", db_spl=65)
ag_fs     = [250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000]
ag_dbloss = [20, 5, 20, 10, 10, 15, 35, 45, 30, 30]

ng = generate_neurogram(stim, fs_stim, 2, ag_fs, ag_dbloss,
                        ls_survival=0.47, ms_survival=0.47, hs_survival=1.0,
                        numsponts_healthy=(5, 5, 12), seed=1, n_jobs=-1)
ng.ft["HS"], ng.mr["LS"], ng.mr_total, ng.t_ft, ng.t_mr, ng.CFs
```

This follows `generate_neurogram_BEZ2018a(_parallelized).m`: 50 CFs from
125 Hz to 16 kHz, Cohc/Cihc fitted to the audiogram (`fitaudiogram2`),
`round(survival × numsponts_healthy)` LS/MS/HS fibers per CF from the
bundled population, frozen fGn, and Hamming-smoothed FT (64-sample window,
hop 32) and MR (128-bin window of 100 µs bins, hop 64) neurograms.

### Project pipeline (`wrapper_for_project.m`)

```bash
bez2018a-neurograms \
    --input-dir  "../test/wav_files_padded_noise" \
    --excel      "../Data/QuickTests_DATA.xlsx" \
    --output-dir "../Neurograms/python/50_CFs_OHC_Loss_CND_wu_age_LS_MS_22_fibers" \
    --condition CND_wu_age_LS_MS --numsponts 5 5 12 --seed 1 --n-jobs -1
```

or edit and run [`scripts/wrapper_for_project.py`](scripts/wrapper_for_project.py).
It writes `<subject>/<token>_neurogram_data.mat` files with the same
variables as the MATLAB pipeline (`neurogram_ft_LS`, ..., `t_ft`, `t_mr`,
`CFs`, `ANF_survival`, `PTA`, `ag_dbloss`, `subject_id`, ...), plus
`condition`, `numsponts`, `seed` and `generator`. Conditions:

| `--condition`       | LS, MS, HS survival                 |
|---------------------|-------------------------------------|
| `NO_CND`            | 1, 1, 1                             |
| `CND_wu_age_LS_MS`  | s, s, 1 (s = `ANF_survival`/100)    |
| `CND_wu_age_all`    | s, s, s                             |

`--reps N` writes N repeated simulations per token (`_repNN` suffix).

For many repeats or large fiber counts, `generate_condition_neurograms`
simulates the fibers once and writes every condition from them (identical to
separate runs). The neurograms of the paper (50 CFs, Wu et al. 2019 fiber
counts and age-dependent fiber loss) are produced by [`o2/`](o2/README.md),
locally or as a Slurm job array on HMS O2.

## MATLAB → Python map

| MATLAB (`BEZ2018a_model`)                               | Python (`bez2018a`)                                  |
|---------------------------------------------------------|------------------------------------------------------|
| `model_IHC_BEZ2018a` (C MEX)                            | `model_ihc` (`ihc.py`)                               |
| `model_Synapse_BEZ2018a` (C MEX)                        | `model_synapse` → `SynapseOutput` (`synapse.py`)     |
| `ffGn_2018a.m`                                          | `ffgn` (`ffgn.py`)                                   |
| `generateANpopulation.m`, `ANpopulation*.mat`           | `generate_an_population`, `load_an_population`, `get_an_population` |
| `fitaudiogram2.m`, `THRESHOLD_ALL_*.mat`                | `fit_audiogram` (`audiogram.py`)                     |
| `generate_neurogram_BEZ2018a(_parallelized).m`          | `generate_neurogram` (`neurogram.py`)                |
| `wrapper_for_project.m`                                 | `bez2018a.project`, `scripts/wrapper_for_project.py` |
| `find_CF_Threshold_BEZ2018a.m`, `compute_SIICC.m`       | `find_cf_threshold`, `compute_siicc` (`analysis.py`) |
| `mssim_v2.m` (NSIM)                                     | `mssim`, `nsim` (`analysis.py`)                      |
| `spl.m` (third party)                                   | `spl` (`analysis.py`)                                |
| `plot_neurogram.m`, `viridis.m`                         | `plot_neurogram` (`plotting.py`)                     |
| `tests/test*_BEZ2018a.m`, `examples/*.m`                | `examples/*.py`                                      |
| MATLAB `resample`, `round`, `interp1(...,'extrap')`     | `bez2018a.matlab_compat`                             |

Bundled data: the threshold tables, the 22-fiber population
`ANpopulation_5_5_12.mat` (`population="5_5_12"`, used for the paper) and the
23/23/55 population `ANpopulation.mat` (`population="23_23_55"`).

## Validation

`tests/test_matlab_reference.py` compares the port with outputs of the
original MEX files (MATLAB R2024a, Apple Silicon), produced by
[`tools/make_matlab_reference.m`](tools/make_matlab_reference.m) and stored in
`tests/reference/matlab_reference.mat`:

| Stage                                              | Agreement with MATLAB              |
|----------------------------------------------------|------------------------------------|
| IHC output (10 cases: cat/human tunings, CF 250 Hz–30 kHz, OHC/IHC loss, tones and speech) | max relative error ≤ 5e-13 |
| `resample` (×1/10, ×1000, 44.1→100 kHz)            | ≤ 4e-15                            |
| Frozen fGn (`noiseType = 0`)                       | ≤ 2e-13 (MATLAB's legacy `randn('seed',37)` generator is reproduced) |
| Synapse output `synout` (11 cases)                 | ≤ 1e-11                            |
| Spike trains, redocking times (11 cases: LS/MS/HS, `nrep` 10, `implnt` 0/1, `expliketype` 0–3, frozen/variable fGn) | identical |
| `meanrate`, `varrate`, `trel_vector`               | ≤ 4e-11                            |
| `fitaudiogram2` (3 species × 3 audiograms)         | identical                          |
| `mssim_v2` (NSIM/SSIM), `filter2`, `spl`           | ≤ 1e-10                            |

Spike trains match because `numpy.random.RandomState(seed)` gives the same
uniform numbers as MATLAB's `rng(seed,'twister')`. Variable fGn uses MATLAB's
`randn` (ziggurat), which numpy does not reproduce, so those cases inject the
MATLAB noise.

End to end, a neurogram for subject HL003 (`VCV_aba_1`, no synaptopathy, 22
fibers/CF) correlates with the MATLAB neurogram as well as two independent
MATLAB runs correlate with each other (HS mean-rate r = 0.757 vs 0.758,
fine-timing r = 0.410 vs 0.412), with mean rates within 1–4%.

Run the tests with:

```bash
pytest            # about 20 s
```

## Differences from the MATLAB code

- **Random numbers.** Every function takes `rng` (seed, `Generator` or
  `RandomState`) instead of using MATLAB's global stream. With
  `generate_neurogram(..., seed=s)` each fiber has its own stream keyed by
  (rep, CF index, fiber type, fiber index). Results do not depend on
  `n_jobs`, and a population with fewer surviving fibers is an exact subset
  of a larger one, so synaptopathy conditions differ only by the removed fibers.
- **Stimulus padding** (`pad_mode='noise'`) uses numpy's generator, not
  MATLAB's philox stream, so newly padded noise differs from the MATLAB
  padded files (the split rule, LPC order and crossfade are the same).
- **MEX quirk kept on purpose.** The C macro `__max(a, b)` evaluates `b`
  twice; in the spike generator `b` draws a random number, so the MEX code
  draws two numbers and keeps the second. The port does the same, otherwise
  spike trains would not match.
- `generate_neurogram` filters the summed PSTH of each fiber type instead of
  each fiber's PSTH. The smoothing is linear, so the result is the same up to
  round-off.
- `generate_an_population` does not overwrite a population file unless
  `save_path` is given.

## Performance

On an Apple-silicon Mac, for a 1 s stimulus the IHC stage takes about 30 ms
per CF and the synapse/spike generator about 10 ms per fiber. A
22-fiber/CF × 50-CF neurogram takes about 18 s on one core and 3–4 s with 8
worker processes.

## Repository layout

```
src/bez2018a/       the package (model, neurograms, hearing loss, analysis, plotting)
  data/             threshold tables and AN populations from the MATLAB project
examples/           Python versions of the MATLAB test*/example scripts (figures)
scripts/            project-specific run script
o2/                 the paper's neurogram simulations, local or Slurm on HMS O2 (see o2/README.md)
tests/              pytest suite and MATLAB reference data
tools/              make_matlab_reference.m (regenerates the reference data)
docs/               original readme, change log and notes
assets/defineit.wav sample speech token
```
