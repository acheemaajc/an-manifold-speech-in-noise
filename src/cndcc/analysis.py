"""Loaders, metrics, statistics and plotting style used by notebooks/03_paper_figures.ipynb.

Model results: results/autoencoders_coarse_sigma and results/autoencoders_fine_sigma (shared a05 noisy-bottleneck
autoencoders on the 50-CF mean-rate neurograms; per-listener confusion matrices of the decision-noise read-out).
Human data: data/human/qvcv_ccm.mat (94 listeners x 10 consonants x 11 responses, 20 trials per consonant) and
QVC_Combined.mat (the same trials split into the two test sessions, 10 per consonant each). "Other" responses are dropped.
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd
import scipy.io

from . import ae50, paths

FIG, TAB = paths.FIGURES, paths.TABLES
for d in (FIG, TAB):
    os.makedirs(d, exist_ok=True)

SRC = {"coarse": paths.AE_COARSE, "fine": paths.AE_FINE}   # shared encoder only (the model analyzed here)
CONDS = ["NO_CND", "CND_LS_MS", "CND_all"]
COND_LABEL = {"NO_CND": "No CND", "CND_LS_MS": "CND (LS+MS)", "CND_all": "CND (all fibers)"}
COND_SHORT = {"NO_CND": "No CND", "CND_LS_MS": "LS+MS", "CND_all": "All"}
CLFS = ["XGBoost", "Random Forest", "SVM", "Logistic Regression"]
CONS = ["b", "d", "g", "k", "n", "s", "sh", "t", "v", "z"]
K = 10
SEEDS = [42, 1, 2]


def matched_sigma(encoder):
    """Accuracy-matched sigma per condition (group mean only), as written by the training notebooks."""
    assert encoder == "shared", "only the shared encoder is shipped"
    f = os.path.join(SRC["fine"], "accuracy_matched.csv")
    t = pd.read_csv(f).set_index("Condition").sigma
    return {c: float(t[c]) for c in CONDS}


# ----------------------------------------------------------------------------------------------- human data
def load_human():
    mat = scipy.io.loadmat(os.path.join(paths.HUMAN, "qvcv_ccm.mat"))
    uids = [str(u[0][0]) for u in mat["uids"]]
    ucns = [str(x[0][0]) for x in mat["ucns"]]
    ursp = [str(x[0][0]) for x in mat["ursp"]]
    assert ucns == CONS and ursp[:10] == CONS
    H = {u: cm.astype(float)[:, :K] for u, cm in zip(uids, mat["ccms"])}
    other = {u: cm.astype(float)[:, K].sum() / cm.sum() for u, cm in zip(uids, mat["ccms"])}
    c = scipy.io.loadmat(os.path.join(paths.HUMAN, "QVC_Combined.mat"))
    T, ID = c["T_Combined"], list(c["ID"])
    S1, S2 = {}, {}
    for u in uids:
        i = ID.index(u)
        for s, D in ((2 * i, S1), (2 * i + 1, S2)):
            cm = np.zeros((K, K + 1))
            for j in range(T.shape[1]):
                a, b = str(np.squeeze(T[s, j]["consonant"])), str(np.squeeze(T[s, j]["response"]))
                cm[ucns.index(a), ursp.index(b) if b in ursp else K] += 1
            D[u] = cm[:, :K]
        assert np.allclose(S1[u] + S2[u], H[u])
    meta = ae50.load_cache("NO_CND", "MR")[1].groupby("subject")[["pta", "age"]].first()
    folds = {k: [s for s in v if s in meta.index] for k, v in ae50.outer_folds().items()}
    grp = pd.read_csv(os.path.join(paths.HUMAN, "groups.csv")).set_index("Subject ID").Group.str.capitalize()
    subj = sorted(set(uids) & set(meta.index))
    info = pd.DataFrame(dict(pta=meta.pta.loc[subj], age=meta.age.loc[subj], group=grp.reindex(subj),
                             other_frac=pd.Series(other).loc[subj]))
    info["fold"] = pd.Series({s: k for k, v in folds.items() for s in v}).reindex(subj)
    info["human_acc"] = pd.Series({u: np.trace(H[u]) / H[u].sum() for u in subj})
    return dict(H=H, S1=S1, S2=S2, info=info, folds=folds, subjects=subj)


# ----------------------------------------------------------------------------------------------- model CMs
def _pkl(src, seed, sigma):
    if src == "coarse":
        return os.path.join(SRC["coarse"], "confusions", "per_listener_cms.pkl")
    return os.path.join(SRC[src], "classification", f"seed{seed}_sigma{sigma:g}.pkl")


_CACHE = {}


def _load(path):
    if path not in _CACHE:
        _CACHE[path] = pickle.load(open(path, "rb"))
    return _CACHE[path]


def available(encoder, sigma):
    """Seeds with results at this sigma (sigma 0 = no noise anywhere). Fine sweep (0.40-0.75): seeds 42/1/2;
    coarse sweep (0, 0.25, 1.0; 0.5 is also in the fine sweep): seed 42."""
    assert encoder == "shared", "only the shared encoder is shipped"
    if sigma == 0:
        return [42]
    s = [sd for sd in SEEDS if os.path.exists(_pkl("fine", sd, sigma))]
    if not s and (sigma, "noisy", CLFS[0], CONDS[0]) in _load(_pkl("coarse", 42, sigma))["BOOT"]:
        return [42]
    return s


def model_cms(encoder, cond, sigma, kind="BOOT", clfs=None, seeds=None):
    """{listener: summed counts (10x10)} over the requested classifiers and seeds.
    BOOT = 10 listener-bootstrap fits x 2 noisy test draws per token (400 decisions per listener per classifier);
    SINGLE = one fit, 20 draws, stored as per-listener matrices divided by the number of draws (20 per row)."""
    clfs = clfs or CLFS
    seeds = seeds or available(encoder, sigma)
    out = {}
    for sd in seeds:
        if encoder == "shared" and (sigma == 0 or not os.path.exists(_pkl("fine", sd, sigma))):
            R = _load(_pkl("coarse", sd, sigma))
            key = lambda c: (float(sigma), "clean" if sigma == 0 else "noisy", c, cond)
        else:
            R = _load(_pkl("fine", sd, sigma))
            key = lambda c: (c, cond)
        for c in clfs:
            for u, cm in R[kind][key(c)].items():
                out[str(u)] = out.get(str(u), 0) + np.asarray(cm, float)
    return out


# ----------------------------------------------------------------------------------------------- metrics
rown = lambda m: m / np.where(m.sum(-1, keepdims=True) == 0, 1, m.sum(-1, keepdims=True))
OFF = ~np.eye(K, dtype=bool)


def acc(cm):
    return np.trace(cm) / cm.sum()


def js(p, q):
    """Jensen-Shannon divergence in bits (0..1) between two distributions (normalized here)."""
    p = np.asarray(p, float).ravel()
    q = np.asarray(q, float).ravel()
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    f = lambda a: np.sum(a[a > 0] * np.log2(a[a > 0] / m[a > 0]))
    return 0.5 * f(p) + 0.5 * f(q)


def js_full(cm_a, cm_b):
    """Whole 10x10 matrix after row normalization, each consonant weighted equally (matrix sums to 1)."""
    return js(rown(cm_a) / K, rown(cm_b) / K)


def js_off(cm_a, cm_b):
    """Off-diagonal entries of the row-normalized matrices, renormalized to sum to 1 (NaN if either has no errors)."""
    a, b = rown(cm_a)[OFF], rown(cm_b)[OFF]
    if a.sum() == 0 or b.sum() == 0:
        return np.nan
    return js(a, b)


def resid(y, x):
    X = np.column_stack([np.ones(len(x)), x])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def partial_r(y, m, covs):
    from scipy.stats import pearsonr
    return pearsonr(resid(m, covs), resid(y, covs))[0]


def cv_pred(X, y, folds):
    """Out-of-fold linear prediction of y (listeners) using the model's own outer folds."""
    from sklearn.linear_model import LinearRegression
    pred = pd.Series(index=y.index, dtype=float)
    for k, v in folds.items():
        te = [s for s in y.index if s in set(v)]
        tr = [s for s in y.index if s not in set(v)]
        pred[te] = LinearRegression().fit(X.loc[tr], y[tr]).predict(X.loc[te])
    return pred


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


# ----------------------------------------------------------------------------------------------- statistics
def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1, run)
    return adj


def paired_tests(d, n_perm=20000, n_boot=20000, seed=0):
    """Subject-level inference on paired differences d (one value per listener):
    mean, bootstrap 95% CI, two-sided sign-flip permutation p, Wilcoxon signed-rank p, Cohen's d_z."""
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    m = d.mean()
    boot = rng.choice(d, (n_boot, len(d)), replace=True).mean(1)
    flips = rng.choice([-1.0, 1.0], (n_perm, len(d)))
    null = (flips * d).mean(1)
    p_perm = (np.sum(np.abs(null) >= abs(m)) + 1) / (n_perm + 1)
    return dict(n=len(d), mean=m, ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), p_perm=p_perm,
                p_wilcoxon=wilcoxon(d).pvalue if np.any(d != 0) else 1.0, d_z=m / d.std(ddof=1) if d.std() > 0 else np.nan)


# ----------------------------------------------------------------------------------------------- style
def style():
    import matplotlib as mpl
    from matplotlib import font_manager
    for f in glob.glob(os.path.join(paths.FONTS, "*.ttf")):      # optional; matplotlib falls back to its default font
        font_manager.fontManager.addfont(f)
    mpl.rcParams.update({
        "font.family": "Helvetica", "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.0, "lines.markersize": 3, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
        "legend.frameon": False, "axes.titlepad": 3, "axes.labelpad": 2})


MM = 1 / 25.4
COL = {"NO_CND": "#8C8C8C", "CND_LS_MS": "#E69F00", "CND_all": "#0072B2"}
HUMAN_COL = "#5C3317"  # dark brown: human mean (distinct from the condition colors)
GROUP_COLORS = {"Normal": "#86d549", "Slight": "#22a884", "Mild": "#2c738e", "Moderate": "#46307e"}  # viridis_r near each class's mean PTA (same scale as the PTA color bars); not condition colors


def lighten(c, f=0.55):
    import matplotlib.colors as mc
    r = np.array(mc.to_rgb(c))
    return tuple(r + (1 - r) * f)


def panel(ax, letter, x=-0.18, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")


def latent_file(encoder, cond, sigma, fold, seed=42):
    """Saved latents (clean, eval mode) of one network: latent_train/val, label_*, subject_*, pta_*, age_*."""
    assert encoder == "shared", "only the shared encoder is shipped"
    d = os.path.join(SRC["fine"], f"seed{seed}", f"sigma{sigma:g}")
    if not os.path.isdir(d):        # sigma 0, 0.25, 1.0 (and 0.5 for seed 42) live in the coarse sweep
        d = os.path.join(SRC["coarse"], f"sigma{sigma:g}")
    f = glob.glob(os.path.join(d, cond, "MR", "latents", f"*_fold{fold}.npz"))
    assert len(f) == 1, (encoder, cond, sigma, fold, f)
    return np.load(f[0])
