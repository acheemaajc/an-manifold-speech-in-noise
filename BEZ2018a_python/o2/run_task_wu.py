"""One O2 array task of the simulations used in the paper: one listener x token, 50 CFs, three conditions.

    python o2/run_task_wu.py --task 1 --out-root /n/scratch/.../neurograms_wu50
    python o2/run_task_wu.py --task 1 --ideal --out-root ...    # ideal listener (tasks 1-20)
    python o2/run_task_wu.py --check --out-root ...             # list incomplete tasks

Task numbering: ``task = (k - 1) * 20 + j`` for the k-th subject in
``data/subjects/subjects_qvcv.csv`` and the j-th token in ``data/stimuli``
(sorted by name): tasks 1-1880.

Model: 50 CFs (125 Hz-16 kHz); healthy fibers per CF from the Wu et al. (2019)
red curve (ANFs per IHC against CF), 30,000 in total, LS:MS:HS 24:24:52. Each
channel's share is red(CF) x the IHCs it covers, rounded per channel (29,998 fibers
in total). The audiogram is fitted for OHC/IHC loss at every CF. Each listener loses
a fraction L of fibers at each CF set by age (0.67 %/yr at CF <= 1 kHz, 0.83 %/yr at
CF >= 1.4 kHz), applied as NO_CND (no fiber loss), CND_LS_MS (loss of LS and MS
fibers) and CND_all (loss of all fiber types); see ``bez2018a.wu2019``. The ideal
listener (0 dB HL, age 0) has NO_CND only.

Frozen noise, one run, no repeats: noiseType 0 (the paper's fixed fGn) and
one spike-generator seed per fiber that depends only on (CF, fiber type,
fiber index), the same for every listener, token and condition. The fibers
are simulated once and every condition is the sum over its first fibers of
each type, so all conditions are exact subsets of NO_CND.

Output: ``<out-root>/50_CFs_wu_<condition>/<subject_id>/<token>_neurogram_data.mat``
(``50_CFs_wu_ideal_NH/NH_ideal/...`` for the ideal listener). Existing files
are skipped; files are written under a temporary name and renamed when
complete.

``--numcfs 128`` or ``3000`` runs the same model on a finer CF grid (not used in the
paper; build the population first with ``make_wu_inputs.py --numcfs N``).
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

from bez2018a import __version__
from bez2018a.neurogram import generate_count_neurograms
from bez2018a.population import load_an_population
from bez2018a.stimuli import load_stimulus
from bez2018a.wu2019 import condition_counts, healthy_counts, loss_fraction, one_ihc_counts, wu_cfs
from run_task import AG_FS, DATA, IDEAL_SUBJECT, load_tasks

FROZEN_SEED = 2018  # the same fiber streams for every listener and token
NOISE_TYPE = 0  # frozen fGn
CHANNEL_GRIDS = (50, 128)  # channels cover several IHCs: red(CF) x IHCs, per-channel rounding
CONDITIONS = ("NO_CND", "CND_LS_MS", "CND_all")  # the three conditions of the paper


def population_path(numcfs):
    return DATA / "wu" / f"ANpopulation_wu{numcfs}.mat"


def rounding(numcfs):
    """Per-channel rounding as in the 128-CF runs; error diffusion for finer grids."""
    return "channel" if numcfs in CHANNEL_GRIDS else "diffuse"


def healthy_for(numcfs):
    """Healthy counts on the ``numcfs`` grid; finer grids keep the 128-CF total."""
    if numcfs in CHANNEL_GRIDS:
        return healthy_counts(wu_cfs(numcfs))
    return one_ihc_counts(wu_cfs(numcfs), int(healthy_counts(wu_cfs(128)).sum()))


def output_path(out_root, condition, subject_id, token, numcfs=50):
    folder = f"{numcfs}_CFs_wu_ideal_NH" if condition == "IDEAL" else f"{numcfs}_CFs_wu_{condition}"
    return Path(out_root) / folder / subject_id / f"{token}_neurogram_data.mat"


def task_info(task, ideal=False):
    """(subject row dict, token wav path, age, conditions) for a task."""
    subjects, tokens = load_tasks(ideal)
    if not 1 <= task <= len(subjects) * len(tokens):
        raise SystemExit(f"task must be 1..{len(subjects) * len(tokens)}")
    subj = subjects[(task - 1) // len(tokens)]
    wav = tokens[(task - 1) % len(tokens)]
    if ideal:
        return subj, wav, 0.0, ("IDEAL",)
    return subj, wav, float(subj["age"]), CONDITIONS


def run_task(task, out_root, ideal=False, stim_db=None, n_jobs=1, numcfs=50):
    subj, wav, age, conditions = task_info(task, ideal)
    subject_id, token = subj["subject_id"], wav.stem
    todo = [c for c in conditions if not output_path(out_root, c, subject_id, token, numcfs).exists()]
    label = token
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] task {task}: {subject_id} (age {age:g}) {label}: "
          f"{len(todo)} of {len(conditions)} conditions to do", flush=True)
    if not todo:
        return

    cfs = wu_cfs(numcfs)
    healthy = healthy_for(numcfs)
    loss = loss_fraction(cfs, age)
    counts = condition_counts(healthy, loss, rounding=rounding(numcfs))
    counts["IDEAL"] = counts["NO_CND"]
    ag_dbloss = np.array([float(subj[k]) for k in subj if k.startswith("thr_")])
    pop = load_an_population(population_path(numcfs))
    stim, fs_stim = load_stimulus(wav, db_spl=stim_db, target_fs=44000)

    t0 = time.time()
    results = generate_count_neurograms(
        stim, fs_stim, 2, AG_FS, ag_dbloss, {c: counts[c] for c in todo}, reps=(None,),
        seed=FROZEN_SEED, population=pop, CFs=cfs, noise_type=NOISE_TYPE, n_jobs=n_jobs)
    for c in todo:
        res = results[c][0]
        final = output_path(out_root, c, subject_id, token, numcfs)
        final.parent.mkdir(parents=True, exist_ok=True)
        data = res.to_mat_dict()
        data.update(
            cohcs=res.cohcs, cihcs=res.cihcs, PTA=float(subj["pta"]), age=age,
            ag_fs=AG_FS, ag_dbloss=ag_dbloss, subject_id=subject_id, subject_row=int(subj["subject_row"]),
            token=token, condition=c,
            loss_fraction=np.zeros_like(loss) if c in ("NO_CND", "IDEAL") else loss,
            numsponts_used=counts[c].astype(float), numsponts_healthy=healthy.astype(float),
            fibers_total=int(counts[c].sum()), fibers_healthy_total=int(healthy.sum()),
            seed=FROZEN_SEED, noiseType=NOISE_TYPE, rounding=rounding(numcfs),
            stim_db="from file name" if stim_db is None else stim_db,
            generator=f"bez2018a-python {__version__} (Wu 2019 {numcfs} CFs)")
        tmp = final.with_name(final.stem + "_partial.mat")
        sio.savemat(str(tmp), data, do_compression=True)
        os.replace(tmp, final)
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] simulated in {(time.time() - t0) / 60:.1f} min; saved "
          + ", ".join(f"{c} ({int(counts[c].sum())} fibers)" for c in todo), flush=True)


def check(out_root, ideal=False, numcfs=50):
    """Print finished files per condition and the incomplete task IDs."""
    subjects, tokens = load_tasks(ideal)
    n = len(subjects) * len(tokens)
    conditions = task_info(1, ideal)[3]
    done = {c: 0 for c in conditions}
    total = 0
    incomplete = []
    for task in range(1, n + 1):
        subj, wav, _, _ = task_info(task, ideal)
        total += 1
        ok = [output_path(out_root, c, subj["subject_id"], wav.stem, numcfs).exists() for c in conditions]
        for c, x in zip(conditions, ok):
            done[c] += x
        if not all(ok):
            incomplete.append(task)
    for c in conditions:
        print(f"{c:10s} {done[c]}/{total}")
    runs, start = [], None
    for i, x in enumerate(incomplete):
        start = x if start is None else start
        if i + 1 == len(incomplete) or incomplete[i + 1] != x + 1:
            runs.append(f"{start}-{x}" if x > start else f"{x}")
            start = None
    print(f"incomplete tasks ({len(incomplete)}): {','.join(runs) or 'none'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=int)
    p.add_argument("--out-root", required=True)
    p.add_argument("--ideal", action="store_true", help="ideal listener (0 dB HL, age 0, NO_CND only)")
    p.add_argument("--check", action="store_true", help="report progress instead of running a task")
    p.add_argument("--stim-db", type=float, default=None,
                   help="presentation level in dB SPL; default: the level in each file name")
    p.add_argument("--n-jobs", type=int, default=1, help="worker processes over CFs (default 1)")
    p.add_argument("--numcfs", type=int, default=50, help="CF channels: 50 (default, the paper), 128 or 3000")
    a = p.parse_args()
    if a.check:
        check(a.out_root, a.ideal, a.numcfs)
    elif a.task is None:
        p.error("--task is required unless --check is given")
    else:
        run_task(a.task, a.out_root, a.ideal, a.stim_db, a.n_jobs, a.numcfs)


if __name__ == "__main__":
    main()
