"""Plot the MR and FT neurograms (LS, MS, HS and total) of one project token (port of untitled.m).

Reads a ``*_neurogram_data.mat`` file written by the project pipeline
(``neurogram_{mr,ft}_{LS,MS,HS}``, ``t_mr``, ``t_ft``, ``CFs`` and optionally
``PTA``) and draws a 2 x 4 grid: mean-rate (top) and fine-timing (bottom)
neurograms for the LS, MS and HS fibers and their sum. Neurograms are
[numCFs x time]; the CFs are log-spaced (125 Hz - 16 kHz), so the CF index
is used as the (log-frequency) y axis.

Usage::

    python plot_project_neurogram.py ".../HL003/VCV_aba_1_18SNR_65.07SPL_neurogram_data.mat"

MATLAB's ``parula`` colormap is not available in matplotlib; ``viridis`` is
used instead.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

FIG_DIR = Path(__file__).resolve().parent / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mat_file", type=Path, help="path to a *_neurogram_data.mat file")
    parser.add_argument("--out", type=Path, default=None,
                        help="output PNG (default examples/figures/project_neurogram_<token>.png)")
    parser.add_argument("--quick", action="store_true", help="no effect (nothing is simulated)")
    parser.add_argument("--show", action="store_true", help="show the figure")
    return parser.parse_args()


def main():
    args = parse_args()
    file_path = args.mat_file

    d = sio.loadmat(str(file_path))
    name = file_path.stem.replace("_neurogram_data", "")
    CFs = np.ravel(d["CFs"])

    types = ["LS", "MS", "HS"]
    res = ["mr", "ft"]
    res_title = ["Mean-rate (MR)", "Fine-timing (FT)"]

    cf_ticks = np.array([250, 500, 1000, 2000, 4000, 8000, 16000])
    cf_ticks = cf_ticks[(cf_ticks >= CFs.min()) & (cf_ticks <= CFs.max())]
    # CFs are log-spaced, so the (1-based) index axis is a log axis
    tick_pos = np.interp(cf_ticks, CFs, np.arange(1, CFs.size + 1))

    fig, axs = plt.subplots(2, 4, figsize=(14, 6.5), constrained_layout=True)

    for r in range(2):
        t = np.ravel(d[f"t_{res[r]}"])
        ngs = [d[f"neurogram_{res[r]}_{ty}"] for ty in types]
        ngs.append(ngs[0] + ngs[1] + ngs[2])
        panel_names = types + ["Total"]

        for c in range(4):
            ax = axs[r, c]
            # MATLAB imagesc(t*1e3, 1:numCFs, ng); axis xy
            dt = (t[1] - t[0]) * 1e3
            extent = [t[0] * 1e3 - dt / 2, t[-1] * 1e3 + dt / 2, 0.5, CFs.size + 0.5]
            im = ax.imshow(ngs[c], aspect="auto", origin="lower", extent=extent,
                           interpolation="nearest", cmap="viridis")
            cb = fig.colorbar(im, ax=ax)
            cb.set_label("spike count (smoothed)")
            ax.set_yticks(tick_pos)
            ax.set_yticklabels([f"{f / 1000:g}" for f in cf_ticks])
            ax.set_title(f"{res_title[r]} - {panel_names[c]}")
            if c == 0:
                ax.set_ylabel("CF (kHz)")
            if r == 1:
                ax.set_xlabel("Time (ms)")

    subj_dir = file_path.resolve().parent
    subject = subj_dir.name
    condition = subj_dir.parent.name
    fig_title = f"{name}  |  {subject}  |  {condition}"
    if "PTA" in d:
        fig_title = f"{fig_title}  |  PTA = {float(np.ravel(d['PTA'])[0]):.1f} dB HL"
    fig.suptitle(fig_title)

    out = args.out if args.out is not None else FIG_DIR / f"project_neurogram_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
