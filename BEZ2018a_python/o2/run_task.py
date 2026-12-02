"""One O2 array task: one subject x token, every condition and repeat.

    python o2/run_task.py --task 1 --fibers 100 --out-root /n/scratch/.../neurograms

Task numbering: ``task = (k - 1) * 20 + j`` for the k-th subject in
``data/subjects/subjects_qvcv.csv`` and the j-th token in ``data/stimuli``
(sorted by name), so tasks 1-1880 cover 94 subjects x 20 tokens.

With ``--reps-per-task K`` each subject x token is split into
``ceil(nreps / K)`` tasks of K repeats (numbered consecutively), e.g. with
K = 1 and 10 repeats, tasks 1-10 are the 10 repeats of subject 1 x token 1
and there are 18,800 tasks. The default (K = nreps) is one task per subject x
token, numbered as above.

The fibers are simulated once and every condition is written from them:
fiber seeds depend on (subject row, token, repeat, CF, fiber type, fiber
index) only, so a condition with fewer fibers is an exact subset of NO_CND.

Output: ``<out-root>/50_CFs_OHC_Loss_<NO_CND|CND_wu_age_LS_MS|CND_wu_age_all>_<N>_fibers/
<subject_id>/<token>_rep<NN>_neurogram_data.mat``. Files that already exist
are skipped, so a resubmitted task only computes what is missing. Files are
written under a temporary name and renamed when complete.
"""

import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

from bez2018a import __version__
from bez2018a.neurogram import generate_condition_neurograms
from bez2018a.population import load_an_population
from bez2018a.stimuli import load_stimulus

O2_DIR = Path(__file__).resolve().parent
DATA = O2_DIR / "data"
AG_FS = np.array([250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000], dtype=float)
FOLDERS = {"NO_CND": "NO_CND", "CND_LS_MS": "CND_wu_age_LS_MS", "CND_all": "CND_wu_age_all"}

# Ideal (normal) hearing: 0 dB HL audiogram (fitted as for every listener) and no
# synaptopathy.
# Seed base = token number (subject row 0), distinct from every cohort subject (>= 101).
IDEAL_SUBJECT = {"subject_row": "0", "subject_id": "NH_ideal", "age": "nan",
                 **{f"thr_{f}": "0" for f in ("0p25k", "0p5k", "0p75k", "1p0k", "1p5k",
                                               "2p0k", "3p0k", "4p0k", "6p0k", "8p0k")},
                 "pta": "0", "anf_survival": "100"}


def survival_for(condition, anf_survival):
    s = anf_survival / 100
    return {"NO_CND": (1.0, 1.0, 1.0), "CND_LS_MS": (s, s, 1.0), "CND_all": (s, s, s),
            "IDEAL": (1.0, 1.0, 1.0)}[condition]


def population_for(fibers):
    """(population, numsponts_healthy) for a fiber count per CF."""
    if fibers == 22:
        return load_an_population("5_5_12"), (5, 5, 12)
    path = DATA / "populations" / f"ANpopulation_{fibers}fibers.mat"
    pop = load_an_population(path)
    return pop, pop.size()


def load_tasks(ideal=False):
    if ideal:
        subjects = [IDEAL_SUBJECT]
    else:
        with open(DATA / "subjects" / "subjects_qvcv.csv") as f:
            subjects = list(csv.DictReader(f))
    tokens = sorted(p for p in (DATA / "stimuli").glob("VCV_*.wav") if not p.name.startswith("."))
    return subjects, tokens


def output_path(out_root, condition, fibers, subject_id, token, rep):
    if condition == "IDEAL":
        folder = f"50_CFs_ideal_NH_{fibers}_fibers"
    else:
        folder = f"50_CFs_OHC_Loss_{FOLDERS[condition]}_{fibers}_fibers"
    return Path(out_root) / folder / subject_id / f"{token}_rep{rep:02d}_neurogram_data.mat"


def n_tasks(nreps, reps_per_task=None, ideal=False):
    """Number of tasks for the whole cohort (or the ideal listener)."""
    subjects, tokens = load_tasks(ideal)
    k = nreps if reps_per_task is None else reps_per_task
    return len(subjects) * len(tokens) * math.ceil(nreps / k)


def task_reps(task, nreps, reps_per_task=None):
    """(subject x token index starting at 1, list of repeats) for a task."""
    k = nreps if reps_per_task is None else reps_per_task
    n_chunks = math.ceil(nreps / k)
    base = (task - 1) // n_chunks + 1
    chunk = (task - 1) % n_chunks
    return base, list(range(chunk * k + 1, min((chunk + 1) * k, nreps) + 1))


def run_task(task, fibers, out_root, nreps=10, conditions=tuple(FOLDERS), noise_type=1,
             stim_db=None, n_jobs=1, reps_per_task=None, ideal=False):
    subjects, tokens = load_tasks(ideal)
    n_tok = len(tokens)
    if ideal:
        conditions = ("IDEAL",)
    if not 1 <= task <= n_tasks(nreps, reps_per_task, ideal):
        raise SystemExit(f"task must be 1..{n_tasks(nreps, reps_per_task, ideal)}")
    base, reps = task_reps(task, nreps, reps_per_task)
    subj = subjects[(base - 1) // n_tok]
    k_tok = (base - 1) % n_tok + 1
    wav = tokens[k_tok - 1]
    token = wav.stem
    subject_id = subj["subject_id"]
    subject_row = int(subj["subject_row"])
    anf_survival = float(subj["anf_survival"])
    ag_dbloss = np.array([float(subj[k]) for k in subj if k.startswith("thr_")])
    # Seed identifies subject x token only (not condition, repeat or population size)
    seed_base = subject_row * 100 + k_tok

    # Repeats still missing in any condition
    todo = {}
    for rep in reps:
        conds = [c for c in conditions
                 if not output_path(out_root, c, fibers, subject_id, token, rep).exists()]
        if conds:
            todo[rep] = conds
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] task {task}: {subject_id} {token}, {fibers} fibers/CF, "
          f"repeats {reps[0]}-{reps[-1]}: {len(todo)} of {len(reps)} to do", flush=True)
    if not todo:
        return
    pop, numsponts_healthy = population_for(fibers)
    stim, fs_stim = load_stimulus(wav, db_spl=stim_db, target_fs=44000)
    t_task = time.time()

    # One repeat at a time, saved as soon as it is done, so a task that hits
    # its time limit keeps its finished repeats and a resubmission continues
    # from there. (Recomputing the IHC stage per repeat costs ~2%.)
    saved = 0
    for rep, conds in todo.items():
        t0 = time.time()
        results = generate_condition_neurograms(
            stim, fs_stim, 2, AG_FS, ag_dbloss,
            {c: survival_for(c, anf_survival) for c in conds},
            reps=[rep], seed=seed_base, numsponts_healthy=numsponts_healthy, population=pop,
            noise_type=noise_type, n_jobs=n_jobs)
        for c in conds:
            res = results[c][0]
            final = output_path(out_root, c, fibers, subject_id, token, rep)
            final.parent.mkdir(parents=True, exist_ok=True)
            data = res.to_mat_dict()
            data.update(
                ANF_survival=100.0 if c in ("NO_CND", "IDEAL") else anf_survival, PTA=float(subj["pta"]),
                ag_fs=AG_FS, ag_dbloss=ag_dbloss, rep=rep, seed_base=seed_base,
                subject_id=subject_id, subject_row=subject_row, condition=c, fibers_total=fibers,
                numsponts_used=np.array(res.numsponts, dtype=float),
                numsponts_healthy=np.array(numsponts_healthy, dtype=float), noiseType=noise_type,
                stim_db="from file name" if stim_db is None else stim_db,
                generator=f"bez2018a-python {__version__}")
            tmp = final.with_name(final.stem + "_partial.mat")
            sio.savemat(str(tmp), data, do_compression=True)
            os.replace(tmp, final)
            saved += 1
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] repeat {rep}: {(time.time() - t0) / 60:.1f} min, "
              f"saved {len(conds)} files (fibers/CF LS/MS/HS: "
              + ", ".join(f"{c} {results[c][0].numsponts}" for c in conds) + ")", flush=True)
    print(f"Simulated {len(todo)} repeats in {(time.time() - t_task) / 60:.1f} min; saved {saved} files",
          flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--fibers", type=int, required=True, help="fibers per CF: 22, 100 or 600")
    p.add_argument("--out-root", required=True)
    p.add_argument("--nreps", type=int, default=10)
    p.add_argument("--reps-per-task", type=int, default=None,
                   help="split each subject x token into tasks of this many repeats (default: all)")
    p.add_argument("--conditions", nargs="+", default=list(FOLDERS), choices=list(FOLDERS) + ["IDEAL"])
    p.add_argument("--ideal", action="store_true",
                   help="ideal (normal) hearing listener instead of the cohort: 20 tokens, no loss")
    p.add_argument("--noise-type", type=int, default=1, choices=[0, 1],
                   help="1 independent synapse noise per fiber/repeat (default); 0 frozen, as in the paper")
    p.add_argument("--stim-db", type=float, default=None,
                   help="presentation level in dB SPL; default: the level in each file name")
    p.add_argument("--n-jobs", type=int, default=1, help="worker processes over CFs (default 1)")
    a = p.parse_args()
    run_task(a.task, a.fibers, a.out_root, a.nreps, tuple(a.conditions), a.noise_type, a.stim_db,
             a.n_jobs, a.reps_per_task, a.ideal)


if __name__ == "__main__":
    main()
