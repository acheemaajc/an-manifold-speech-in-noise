# Auditory-nerve simulations of the paper (HMS O2 / Slurm or local)

This folder produces the 50-CF neurograms used in the paper: the Python BEZ2018a model,
94 qVCV listeners × 20 tokens × 3 conditions (plus an ideal listener for the methods
figure). Each Slurm array task is one listener × token on one core, and it writes all
three conditions. The neurograms are shipped with the analysis repository
(`cnd-consonant-confusions/data/neurograms_wu50_raw/`), so you only need this folder
to regenerate or extend them.

## Model

| | Setting |
|---|---|
| CFs | 50, log-spaced, 125 Hz–16 kHz |
| Healthy fibers per CF | red curve of Wu et al. (2019), Fig. 1D (ANFs per IHC against CF) × IHCs per channel (Greenwood map, 3,500 IHCs over 35 mm), rounded per channel: 29,998 fibers in total |
| LS:MS:HS | 24:24:52 |
| Audiogram | each listener's thresholds (0.25–8 kHz), fitted as OHC/IHC loss at every CF (`fitaudiogram2`, species 2) |
| Fiber loss *L* | per CF from age: 0.0067 × age at CF ≤ 1 kHz, 0.0083 × age at CF ≥ 1.4 kHz, log-frequency interpolation between (Wu et al. 2019, Fig. 2A/B) |
| Noise | one frozen run: noiseType 0 (fixed fGn), spike-generator seeds per (CF, fiber type, fiber index), shared by all listeners and tokens |
| Stimuli | the 20 qVCV tokens, calibrated to the level in their file name, resampled to 44 kHz and then 100 kHz |

Conditions, at each CF with loss *L*:
- **NO_CND:** all fibers (audiometric loss only).
- **CND_LS_MS:** LS and MS fibers lose *L*; HS intact.
- **CND_all:** every fiber type loses *L*.

Each type keeps the first `round(survival × n)` fibers, so every condition is an exact
subset of NO_CND, and all three are written from one simulation. The ideal listener
(0 dB HL, age 0) gets NO_CND only. The rules are in `src/bez2018a/wu2019.py`.

## Files

| Path | Purpose |
|---|---|
| `make_inputs.py` | Builds `data/subjects/` and `data/stimuli/` from the project folder (already run; it also writes the flat 100- and 600-fiber populations of an earlier design, which the paper does not use) |
| `data/subjects/subjects_qvcv.csv` | 94 listeners: spreadsheet row, ID, age, audiogram (0.25–8 kHz), PTA |
| `data/stimuli/` | the 20 qVCV tokens (not included in the repository; from `cndcc_stimuli.zip`, see the top-level README) |
| `make_wu_inputs.py` | Builds `data/wu/` (already run): the 50-CF fiber population and healthy fiber counts |
| `data/wu/ANpopulation_wu50.mat`, `data/wu/fiber_counts_healthy_50.csv` | fiber parameters and healthy LS/MS/HS counts per CF |
| `run_task_wu.py` | one task: listener × token, all three conditions; skips finished files; `--check` lists incomplete tasks |
| `run_task.py` | shared helpers imported by `run_task_wu.py` (task list, audiogram frequencies, ideal listener) |
| `wu_array.sbatch` | Slurm array job script |
| `submit_wu.sh` | submits all tasks in arrays of 940 |
| `check_limits.sh` | shows your Slurm limits and why tasks are pending |
| `setup_o2.sh`, `setup_conda.sh` | create or check the Python environment on O2 and run the tests |

Task numbering: `task = (k − 1) × 20 + j` for the k-th listener in
`subjects_qvcv.csv` and the j-th token in `data/stimuli` (sorted by name), so
tasks 1–1880 cover everything (1–20 for the ideal listener).

Output:
`<OUT_ROOT>/50_CFs_wu_<NO_CND | CND_LS_MS | CND_all>/<subject_id>/<token>_neurogram_data.mat`
and `<OUT_ROOT>/50_CFs_wu_ideal_NH/NH_ideal/<token>_neurogram_data.mat`.
Each file holds `neurogram_{ft,mr}_{LS,MS,HS}`, `t_ft`, `t_mr`, `CFs`, `PTA`, `age`,
the fitted `cohcs`/`cihcs`, `loss_fraction`, `numsponts_used`, `numsponts_healthy`,
`fibers_total`, `seed`, `noiseType` and `generator`. The analysis uses the mean-rate
neurograms (`neurogram_mr_*`, summed over fiber types; see
`cnd-consonant-confusions/scripts/build_neurogram_cache.py`).

## Running locally

From this repository's root (`BEZ2018a_python/`), with the package installed
(`pip install -e ".[project]"`) or `PYTHONPATH=src`:

```bash
PYTHONPATH=src python o2/run_task_wu.py --task 1 --n-jobs 8 --out-root neurograms_wu50
PYTHONPATH=src python o2/run_task_wu.py --task 1 --ideal --out-root neurograms_wu50
PYTHONPATH=src python o2/run_task_wu.py --check --out-root neurograms_wu50
```

One task takes about 1 min with 8 worker processes on an Apple-silicon laptop
(all three conditions; the cost is set by the 29,998 NO_CND fibers). The output
matches the shipped neurograms to floating-point round-off.

## Running on O2

1. **Copy the repo to O2** (skip macOS metadata files):
   ```bash
   rsync -av --exclude '._*' --exclude '.DS_Store' --exclude '__pycache__' \
     BEZ2018a_python <user>@transfer.rc.hms.harvard.edu:~/
   ```
2. **Create the Python environment** in an interactive job (once):
   ```bash
   srun --pty -p interactive -t 0-0:30 --mem 4G bash
   cd ~/BEZ2018a_python
   module spider python                      # pick a Python >= 3.9 module
   export PYTHON_MODULE=python/<version>     # keep this set when you submit jobs
   bash o2/setup_o2.sh
   ```
   This creates `~/bez2018a_venv` (`VENV=...` to change it), installs the package and
   runs the test suite, which compares the model with the MATLAB reference outputs.
   Or use an existing conda environment:
   ```bash
   CONDA_ENV=<env> bash o2/setup_conda.sh             # checks packages, runs the tests
   CONDA_ENV=<env> INSTALL=1 bash o2/setup_conda.sh   # if it reports missing packages
   export BEZ_PYTHON=<the python path it prints>       # set this whenever you submit
   ```
3. **Pilot** (the first listener, 20 tasks), then everything:
   ```bash
   export OUT_ROOT=/n/scratch/users/<initial>/<user>/neurograms_wu50
   TASKS=1-20 bash o2/submit_wu.sh
   bash o2/submit_wu.sh                  # all 1,880 tasks
   IDEAL=1 bash o2/submit_wu.sh          # ideal listener, 20 tasks
   DRY_RUN=1 bash o2/submit_wu.sh        # print the sbatch commands only
   ```
   Finished files are skipped, so resubmitting only computes what is missing.
   Slurm writes one log per task to `o2/logs/`.
4. **Monitor:**
   ```bash
   squeue -u $USER
   python o2/run_task_wu.py --check --out-root "$OUT_ROOT"
   ```
5. **Copy the results back** into `cnd-consonant-confusions/data/neurograms_wu50_raw/`.

The scripts use the `short` partition with 45 min and 3 GB per task (`TIME`, `MEM`),
at most 500 concurrent tasks per array (`MAX_RUNNING`). Check O2's documentation for
current partition limits, the scratch purge policy and array-size limits
(`bash o2/check_limits.sh` prints yours).
