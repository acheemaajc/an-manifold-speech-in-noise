"""Per-subject neurogram generation from audiograms (``wrapper_for_project.m``).

Reads listeners' audiograms and ANF survival from the Excel sheet, prepares
the VCV stimuli, and writes one ``<token>_neurogram_data.mat`` per subject
and token, with the same variable names as the MATLAB pipeline.

Command line::

    bez2018a-neurograms --input-dir WAVS --output-dir OUT --excel DATA.xlsx \\
        --condition CND_wu_age_LS_MS --numsponts 5 5 12 --n-jobs 8 --seed 1
"""

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

from . import __version__
from .neurogram import generate_neurogram
from .population import get_an_population
from .stimuli import calibrate, name_seed, pad_stimulus, spl_from_name

FREQ_HEADERS = ["0.25 kHz", "0.5 kHz", "0.75 kHz", "1.0 kHz", "1.5 kHz",
                "2.0 kHz", "3.0 kHz", "4.0 kHz", "6.0 kHz", "8.0 kHz"]
AG_FS = np.array([250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000], dtype=float)

# Fraction of surviving LS/MS/HS fibers for each condition, given ANF_survival (%)
CONDITIONS = {
    "NO_CND": lambda s: (1.0, 1.0, 1.0),
    "CND_wu_age_LS_MS": lambda s: (s / 100, s / 100, 1.0),
    "CND_wu_age_all": lambda s: (s / 100, s / 100, s / 100),
}


@dataclass
class Subject:
    row: int  # 1-based data row in the sheet (excluding the header)
    folder: str
    subject_id: str
    age: float
    sex: str
    test_ear: str
    group: str
    pta: float
    anf_survival: float
    ag_dbloss: np.ndarray


def _num(v):
    """Numeric cell -> float; text like 'NR' or empty -> NaN."""
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return math.nan
    return math.nan


def _str(v):
    """Text/number cell -> trimmed string; empty -> ''."""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, (int, float, np.integer, np.floating)) and not (isinstance(v, float) and math.isnan(v)):
        return str(v)
    return ""


def read_subjects(excel_path, sheet_name="Audio and Tymps"):
    """Subjects from the audiogram sheet.

    Header names repeat for the non-test ear and bone conduction, so columns
    are looked up by name and the first match is used, as in MATLAB.
    """
    import pandas as pd

    raw = pd.read_excel(excel_path, sheet_name=sheet_name, header=None, dtype=object)
    hdr = [h.strip() if isinstance(h, str) else "" for h in raw.iloc[0].tolist()]

    def col(name):
        return hdr.index(name)

    pta_col = next(i for i, h in enumerate(hdr) if h.startswith("Test Ear PTA"))
    freq_cols = [col(h) for h in FREQ_HEADERS]
    if any(c > pta_col for c in freq_cols):
        raise ValueError("Audiogram columns were not found before the Test Ear PTA column.")
    cols = dict(label=col("Subject_original_labels"), sid=col("Subject ID"), age=col("Age"),
                sex=col("Sex"), ear=col("Test Ear"), anf=col("ANF_survival"), group=col("Group"))

    subjects = []
    for r in range(1, raw.shape[0]):
        v = raw.iloc[r].tolist()
        folder = _str(v[cols["label"]])
        if not folder:
            continue
        subjects.append(Subject(
            row=r, folder=folder, subject_id=_str(v[cols["sid"]]), age=_num(v[cols["age"]]),
            sex=_str(v[cols["sex"]]), test_ear=_str(v[cols["ear"]]), group=_str(v[cols["group"]]),
            pta=_num(v[pta_col]), anf_survival=_num(v[cols["anf"]]),
            ag_dbloss=np.array([_num(v[c]) for c in freq_cols])))
    return subjects


def prepare_stimuli(input_dir, target_fs=44000, pad_mode="noise", edge_ms=20, fade_ms=5,
                    padded_dir=None):
    """Load, calibrate, resample and pad every WAV under ``input_dir``.

    Returns a list of ``(name, stim, n_pre, n_post)``. If ``padded_dir`` is
    given, the padded stimuli are also written there (32-bit float, Pa).
    """
    import soundfile as sf

    from .matlab_compat import resample

    files = sorted(p for p in Path(input_dir).rglob("*.wav") if not p.name.startswith("._"))
    if not files:
        raise FileNotFoundError(f"No .wav files under {input_dir}")
    names, stims = [], []
    for f in files:
        x, fs_in = sf.read(str(f), always_2d=True)
        x = calibrate(x[:, 0], spl_from_name(f.stem))  # calibrate before padding
        if fs_in != target_fs:
            x = resample(x, target_fs, fs_in)
        names.append(f.stem)
        stims.append(x)

    target_len = max(s.size for s in stims)
    n_edge = round(edge_ms * 1e-3 * target_fs)
    n_fade = round(fade_ms * 1e-3 * target_fs)
    out = []
    for name, x in zip(names, stims):
        y, n_pre, n_post = pad_stimulus(x, target_len, pad_mode, n_edge, n_fade, seed=name_seed(name))
        out.append((name, y, n_pre, n_post))
        if padded_dir is not None:
            Path(padded_dir).mkdir(parents=True, exist_ok=True)
            sf.write(str(Path(padded_dir) / f"{name}.wav"), y, target_fs, subtype="FLOAT")
    print(f"Padded {len(out)} stimuli to {target_len / target_fs:.3f} s ({pad_mode}).")
    return out


def run_project(input_dir, output_dir, excel_path, sheet_name="Audio and Tymps",
                condition="CND_wu_age_LS_MS", numsponts_healthy=(5, 5, 12), population="5_5_12",
                species=2, target_fs=44000, pad_mode="noise", save_padded=False, seed=None,
                reps=None, n_jobs=1, subjects=None, overwrite=False):
    """Generate neurograms for every subject and token.

    Parameters
    ----------
    condition : str
        ``NO_CND``, ``CND_wu_age_LS_MS`` (synaptopathy of LS and MS fibers)
        or ``CND_wu_age_all`` (all fiber types).
    seed : int, optional
        Base seed. Each neurogram is seeded by (subject row, token name), and
        each fiber by (rep, CF, type, index), so a condition with fewer fibers
        is an exact subset of one with more.
    reps : int, optional
        Number of repeated simulations per token; files get a ``_repNN``
        suffix. ``None`` writes one file per token without a suffix.
    subjects : list of str, optional
        Only process these subject folders.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {sorted(CONDITIONS)}")
    output_dir = Path(output_dir)
    padded_dir = Path(input_dir).parent / f"wav_files_padded_{pad_mode}" if save_padded else None
    stims = prepare_stimuli(input_dir, target_fs, pad_mode, padded_dir=padded_dir)
    rep_list = [None] if reps is None else list(range(1, reps + 1))
    # Resolve the population once, so a generated one is shared by all subjects
    population = get_an_population(50, numsponts_healthy, population, rng=seed)

    executor = ProcessPoolExecutor(max_workers=None if n_jobs in (-1, 0) else n_jobs) if n_jobs != 1 else None
    try:
        for subj in read_subjects(excel_path, sheet_name):
            if subjects is not None and subj.folder not in subjects:
                continue
            try:
                if np.any(np.isnan(subj.ag_dbloss)) or math.isnan(subj.anf_survival):
                    print(f"Skipping {subj.folder} ({subj.subject_id}): missing audiogram or ANF_survival.")
                    continue
                subj_dir = output_dir / subj.folder
                subj_dir.mkdir(parents=True, exist_ok=True)
                ls, ms, hs = CONDITIONS[condition](subj.anf_survival)
                t0 = time.time()
                for name, stim, n_pre, n_post in stims:
                    for rep in rep_list:
                        suffix = "" if rep is None else f"_rep{rep:02d}"
                        out_file = subj_dir / f"{name}{suffix}_neurogram_data.mat"
                        if out_file.exists() and not overwrite:
                            continue
                        token_seed = None
                        if seed is not None:
                            token_seed = np.random.SeedSequence(seed, spawn_key=(subj.row, name_seed(name)))
                        res = generate_neurogram(
                            stim, target_fs, species, AG_FS, subj.ag_dbloss, ls, ms, hs,
                            numsponts_healthy=numsponts_healthy, population=population,
                            seed=token_seed, rep=rep, executor=executor)
                        data = res.to_mat_dict()
                        data.update(
                            ANF_survival=subj.anf_survival, PTA=subj.pta, ag_fs=AG_FS,
                            ag_dbloss=subj.ag_dbloss, subject_id=subj.subject_id, age=subj.age,
                            sex=subj.sex, test_ear=subj.test_ear, group=subj.group,
                            pad_mode=pad_mode, stim_pad_pre=n_pre, stim_pad_post=n_post,
                            Fs_stim=target_fs, condition=condition,
                            numsponts=np.array(res.numsponts, dtype=float),
                            generator=f"bez2018a-python {__version__}")
                        if seed is not None:
                            data["seed"] = seed
                        if rep is not None:
                            data["rep"] = rep
                        sio.savemat(str(out_file), data, do_compression=True)
                print(f"Processed {subj.folder} ({subj.subject_id}) in {time.time() - t0:.0f} s.")
            except Exception as exc:  # keep going with the next subject, as in MATLAB
                print(f"Error processing {subj.folder}: {exc}")
    finally:
        if executor is not None:
            executor.shutdown()
    print("All subjects processed.")


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate BEZ2018a neurograms per subject from audiograms.")
    p.add_argument("--input-dir", required=True, help="folder with *.wav stimuli (searched recursively)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--excel", required=True, help="Excel file with audiograms and ANF_survival")
    p.add_argument("--sheet", default="Audio and Tymps")
    p.add_argument("--condition", default="CND_wu_age_LS_MS", choices=sorted(CONDITIONS))
    p.add_argument("--numsponts", type=int, nargs=3, default=(5, 5, 12), metavar=("LS", "MS", "HS"),
                   help="fibers per CF in a healthy ear (default 5 5 12)")
    p.add_argument("--population", default="5_5_12",
                   help="bundled population name (5_5_12, 23_23_55) or path to a .mat file")
    p.add_argument("--species", type=int, default=2)
    p.add_argument("--target-fs", type=float, default=44000)
    p.add_argument("--pad-mode", default="noise", choices=["noise", "zeros"])
    p.add_argument("--save-padded", action="store_true", help="also write the padded stimuli as WAV")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--reps", type=int, default=None)
    p.add_argument("--n-jobs", type=int, default=1, help="worker processes (-1 = all cores)")
    p.add_argument("--subjects", nargs="*", default=None, help="only these subject folders")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    run_project(a.input_dir, a.output_dir, a.excel, a.sheet, a.condition, tuple(a.numsponts),
                a.population, a.species, a.target_fs, a.pad_mode, a.save_padded, a.seed, a.reps,
                a.n_jobs, a.subjects, a.overwrite)


if __name__ == "__main__":
    main()
