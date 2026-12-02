"""Best threshold curve of high-spont fibers (port of testBestThresholdCurve_BEZ2018a.m).

CF-tone thresholds of 15 high-spont cat fibers at each of 20 CFs (125 Hz -
15 kHz), plotted with the composite best threshold curve (CBTC) built from
Miller et al. (1997) above 1 kHz and Liberman (1978) below (see Fig. 3 of
Miller et al. 1997; Fig. 2 of Bruce et al. 2003).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bez2018a import find_cf_threshold, get_an_population

FIG_DIR = Path(__file__).resolve().parent / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer CFs and fibers")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--show", action="store_true", help="show the figure")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    if args.quick:
        numcfs = 6
        numsponts = [0, 0, 2]
    else:
        numcfs = 20
        # numcfs = 40  # increase to get a better sampling of CFs
        numsponts = [0, 0, 15]  # just use high spont fibers to check BTC vs CF

    CFs = np.logspace(np.log10(125), np.log10(15e3), numcfs)  # CF in Hz (range to check BTC vs CF)

    # ANpopulation.mat (23 LS, 23 MS, 55 HS) is regenerated if it is too small
    pop = get_an_population(numcfs, numsponts, path="23_23_55", rng=rng)

    cohc = 1.0  # normal ohc function
    cihc = 1.0  # normal ihc function
    species = 1  # 1 for cat (2 for human with Shera et al. tuning; 3 for human with Glasberg & Moore tuning)
    implnt = 0  # 0 for approximate or 1 for actual implementation of the power-law functions in the synapse
    noise_type = 1  # 1 for variable fGn; 0 for fixed (frozen) fGn
    expliketype = 1  # 1 for shifted softplus (preferred); 0 none; 2 shifted exponential; 3 shifted Boltzmann
    Fs = 100e3  # sampling rate in Hz (must be 100, 200 or 500 kHz)

    nfib = sum(numsponts)
    thrsh = np.zeros((numcfs, nfib))
    thrsh_meanHS = np.zeros(numcfs)
    thrsh_stdHS = np.zeros(numcfs)

    for cflp in range(numcfs):
        CF = CFs[cflp]
        sponts, tabss, trels = pop.concat(cflp, numsponts)

        for spontlp in range(nfib):
            print(f"CFlp = {cflp + 1}/{numcfs}; spontlp = {spontlp + 1}/{nfib}", flush=True)

            spont = sponts[spontlp]
            tabs = tabss[spontlp]
            trel = trels[spontlp]

            thrsh[cflp, spontlp] = find_cf_threshold(CF, Fs, cohc, cihc, species, noise_type, implnt,
                                                     spont, tabs, trel, expliketype, rng=rng)

        thrsh_meanHS[cflp] = thrsh[cflp, :].mean()
        thrsh_stdHS[cflp] = thrsh[cflp, :].std(ddof=1) if nfib > 1 else 0.0

    # Composite best threshold curve (CBTC) based on new curve (NBTC) from
    # Miller et al. 1997 above 1 kHz and the Liberman 1978 curve (LBTC) - see
    # Fig. 3 of the Miller paper. This is a better match to the Bruce et al.
    # 2003 model BTC - see Fig. 2.
    thrsh_CBTC = np.array([20.0000, -4.5000, -4.5000, -4.5000, -4.5000, 6.3000, -2.9000, -4.6000, -3.1000])
    CFs_CBTC = 1e3 * np.array([0.1800, 0.8400, 1.0000, 1.2200, 2.4100, 4.0500, 4.8000, 7.2000, 10.0000])

    for cf, mn, sd in zip(CFs, thrsh_meanHS, thrsh_stdHS):
        print(f"CF {cf:7.0f} Hz: threshold {mn:5.1f} +/- {sd:4.1f} dB SPL")

    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.semilogx(CFs / 1e3, thrsh, "kx")
    ax.semilogx(CFs_CBTC / 1e3, thrsh_CBTC, "k--")
    ax.set_ylabel("Threshold (dB SPL)")
    ax.set_xlabel("CF (kHz)")
    ax.set_xlim(0.1, 20)
    ax.set_xticks([0.1, 1, 10])
    ax.set_xticklabels(["0.1", "1", "10"])

    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "fig_best_threshold_curve.png", dpi=120)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
