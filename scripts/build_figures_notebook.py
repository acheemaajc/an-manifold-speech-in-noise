"""Builds notebooks/03_paper_figures.ipynb: every figure and table of the paper (Figs 1-4, Figs A1-A12).

Usage:  python scripts/build_figures_notebook.py
"""
import os
import nbformat as nbf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "notebooks", "03_paper_figures.ipynb")
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# ==================================================================================================== intro
md(r"""
# Paper figures (50-CF mean-rate neurograms)

Shared a05 noisy-bottleneck autoencoder (16-d code) with **accuracy-matched, listener-independent decision noise**
(σ = 0.60 / 0.60 / 0.45 for No CND / CND LS+MS / CND all fibers). Five listener-wise outer folds: every listener is
predicted by an autoencoder and classifiers that never saw them; classifiers are trained on the true consonant labels of
the training listeners (5 noisy copies per token) and tested on fresh noise draws of the held-out listeners' codes.
Model confusion matrices are summed over 10 listener-bootstrap refits × 2 draws and the three training seeds.

| Figure | Content | File in `figures/` |
|---|---|---|
| **1** | MAE of every classifier × condition; predicted vs actual accuracy (best read-out) | `Fig1_accuracy_MAE_and_actual_vs_predicted` |
| **2** | Error patterns: pooled matrices, every confusion, error-type profile, pooled and individual JS | `Fig2_error_patterns` |
| **3** | LDA of the 16-d codes of the three conditions, colored by consonant, test SNR and PTA | `Fig3_code_geometry` |
| **4** | Simulation and modeling pipeline (methods) | `Fig4_methods_schematic` |
| **A1** | Predicted vs actual accuracy for every classifier | `FigA1_actual_vs_predicted_all_classifiers` |
| **A2a–e** | Predicted vs actual accuracy at every decision-noise level, one figure per read-out | `FigA2{a–e}_noise_grid_<classifier>` |
| **A3** | Pooled confusion matrices of all conditions, r / JS / TV with the human matrix | `FigA3_pooled_confusion_matrices` |
| **A4** | Pooled confusion matrices at a common decision noise (σ = 0.45) | `FigA4_confusion_matrices_common_sigma` |
| **A5** | Control: the read-out applied to random codes | `FigA5_random_embedding_control` |
| **A6** | Control: listener-shuffle permutation | `FigA6_listener_shuffle_permutation` |
| **A7** | Accuracy, MAE, r and R²id against decision noise | `FigA7_noise_sweep_summary` |
| **A8** | Codes with decision noise and predictions vs PTA and age (accuracy-matched σ) | `FigA8_embeddings_with_noise` |
| **A9** | As A8 with a common σ = 0.45 | `FigA9_embeddings_with_noise_common_sigma` |
| **A10** | Dimension importance and consonant separability of the code | `FigA10_dimension_importance_separability` |
| **A11** | Within-class and between-class distances of the code, without and with decision noise | `FigA11_within_class_distances` |
| **A12** | The same per presented consonant, with accuracy and most frequent confusions | `FigA12_within_class_distances_per_consonant` |

Every number and test behind the figures is written to `results/tables/`.

### Statistics
* **Listener level (Figs 1a, 2f):** one value per listener and condition → paired within-listener design.
  Friedman omnibus test (Kendall's *W*), pairwise **Wilcoxon signed-rank** tests (matched-pairs rank-biserial *r*),
  **sign-flip permutation** test of the mean difference (100,000 flips), listener-bootstrap test of the mean difference;
  **Holm** and **Bonferroni** over the 3 pairs.
* **Pooled level (Figs 2f, A3):** one pooled matrix per condition, so the permutation test swaps *within listeners*: each
  listener's two model matrices are exchanged between the two conditions at random (5,000 permutations); listener-bootstrap
  test on the same resamples (5,000); Holm over the 3 pairs.
""")

code(r"""
import os, sys
NB_DIR = os.path.abspath("")
REPO = os.path.dirname(NB_DIR) if os.path.basename(NB_DIR) == "notebooks" else NB_DIR
sys.path.insert(0, os.path.join(REPO, "src"))
import torch  # noqa: F401  -- import before sklearn/xgboost (OpenMP clash on this machine)

import logging, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from cndcc import paths
from cndcc import error_measures as em
from cndcc.analysis import (available, CLFS, CONDS, COND_LABEL, COND_SHORT, COL, CONS, GROUP_COLORS, HUMAN_COL, MM, K, OFF,
                    acc, holm, latent_file, load_human, matched_sigma, model_cms, panel, r2, rown, style)

logging.getLogger("fontTools").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", module="fontTools")
style()
# Nature figure specifications (research-figure-guide.nature.com): sans-serif (Helvetica), all text 5-7 pt,
# panel labels 8 pt bold lowercase, width 89 mm (single) or 183 mm (double column), height <= 170 mm,
# fonts embedded as TrueType (type 42), no colored text (color only on marks)
FS_MIN, FS, FS_MAX = 5, 6, 7
plt.rcParams.update({"font.family": ["Helvetica", "Arial"],   # Arial only for glyphs Helvetica lacks (arrows)
                     "mathtext.fontset": "custom", "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica:italic",
                     "mathtext.bf": "Helvetica:bold", "mathtext.sf": "Helvetica", "mathtext.default": "regular", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
                     "xtick.labelsize": FS_MIN + 0.5, "ytick.labelsize": FS_MIN + 0.5, "legend.fontsize": FS_MIN + 0.5,
                     "figure.titlesize": FS_MAX, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                     "savefig.dpi": 1000, "figure.dpi": 150})
FIG_W, FIG_W1, FIG_HMAX = 183, 89, 170      # mm
pd.set_option("display.width", 220)

# ---------------------------------------------------------------- parameters
ENCODER = "shared"                  # main-text model (shared encoder)
SIGMA = matched_sigma(ENCODER)      # accuracy-matched decision noise per condition
CLASSIFIERS = CLFS + ["Mean of 4"]
BEST_OVERRIDE = None                # force the read-out used in Figs 1b-d, 2, 3 and A3-A10 (default: lowest CND-all MAE)
EMB_FOLD = 1                        # Fig 3: networks of this outer fold (codes of all 94 listeners)
EMB_SIGMA = SIGMA["CND_all"]        # Fig 3: one network for all three conditions (common space)
MIN_ERR_TOP = 5                     # Fig 2f: keep listeners with at least this many human errors (drops 100% and < 5 errors)
N_PERM = 100_000                    # subject-level sign-flip permutations
N_PERM_POP = 5_000                  # population-level within-listener swaps
N_BOOT_SUB = 10_000                 # subject level: listener-bootstrap resamples of the mean paired difference
N_BOOT_POP = 5_000                  # Figs 2f, A3: listener-bootstrap resamples (CIs and bootstrap tests)
FIG3_BRACKET_TEST = "bootstrap"     # Fig A3 brackets: "bootstrap" or "permutation" (both are in the table)
TOP_N = 10                          # Figs 2d, A3: number of top confusions labeled
OUT_FIG = paths.FIGURES      # <repo>/figures: every figure as .pdf, .svg and .png (1000 dpi)
OUT_TAB = paths.TABLES
os.makedirs(OUT_FIG, exist_ok=True); os.makedirs(OUT_TAB, exist_ok=True)
CLF_SHORT = {"XGBoost": "XGBoost", "Random Forest": "Random\nforest", "SVM": "SVM",
             "Logistic Regression": "Logistic\nregression", "Mean of 4": "Mean\nof 4"}
CON_PAL = plt.get_cmap("tab10").colors   # consonant identity (Fig 3)
PTA_CMAP, PTA_NORM = "viridis_r", mcolors.Normalize(vmin=0, vmax=55)   # listener PTA (dB HL), all scatter plots

def save(fig, name):
    w, h = fig.get_size_inches() / MM
    assert w <= FIG_W + 0.5 and h <= FIG_HMAX + 0.5, f"{name}: {w:.0f} x {h:.0f} mm exceeds {FIG_W} x {FIG_HMAX} mm"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(OUT_FIG, f"{name}.{ext}"), dpi=1000, bbox_inches="tight", pad_inches=0.02)

def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."

def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

print("decision-noise sigma:", SIGMA)
""")

# ==================================================================================================== data
md("## Data: human and model confusion matrices, per-listener metrics")
code(r"""
h = load_human()
I, S, H, F = h["info"], h["subjects"], h["H"], h["folds"]
y = I.human_acc
nerr = pd.Series({u: H[u].sum() - np.trace(H[u]) for u in S})
CM = {(clf, c): model_cms(ENCODER, c, SIGMA[c], clfs=None if clf == "Mean of 4" else [clf])
      for clf in CLASSIFIERS for c in CONDS}

# --- confusion-matrix comparison measures (row-normalized matrices; 'other' responses already dropped)
def _dist(cm, part):
    p = rown(cm)
    p = p.ravel() / K if part == "full" else p[OFF]          # full: each consonant weighted 1/10
    return p / p.sum() if p.sum() > 0 else None

def _js(p, q):
    m = 0.5 * (p + q)
    f = lambda a: np.sum(a[a > 0] * np.log2(a[a > 0] / m[a > 0]))
    return 0.5 * f(p) + 0.5 * f(q)

def cm_metrics(cm_h, cm_m):
    # r (Pearson over matrix cells), JS divergence (bits) and total-variation distance, whole matrix and errors only
    out = {}
    for part, tag in (("full", "whole"), ("off", "err")):
        p, q = _dist(cm_h, part), _dist(cm_m, part)
        if p is None or q is None:
            out.update({f"r_{tag}": np.nan, f"JS_{tag}": np.nan, f"TV_{tag}": np.nan}); continue
        out[f"r_{tag}"] = np.corrcoef(p, q)[0, 1] if p.std() > 0 and q.std() > 0 else np.nan
        out[f"JS_{tag}"] = _js(p, q)
        out[f"TV_{tag}"] = 0.5 * np.abs(p - q).sum()
    return out

rows = []
for (clf, c), C in CM.items():
    for u in S:
        a = acc(C[u])
        rows.append(dict(classifier=clf, condition=c, subject=u, model_acc=a, human_acc=y[u], error=a - y[u],
                         abs_err=abs(a - y[u]), pta=I.pta[u], age=I.age[u], group=I.group[u], n_err=nerr[u],
                         **cm_metrics(H[u], C[u])))
PER = pd.DataFrame(rows)
PER.to_csv(os.path.join(OUT_TAB, "per_listener_by_classifier.csv"), index=False)

# human reference: each listener vs the mean (row-normalized) matrix of the other listeners
Hn = {u: rown(H[u]) for u in S}
REF = pd.DataFrame({u: cm_metrics(H[u], np.mean([Hn[v] for v in S if v != u], 0)) for u in S}).T
print(f"{len(S)} listeners; human accuracy {y.mean():.3f} ± {y.std():.3f}; listeners with no errors: {(nerr == 0).sum()}, "
      f"with >= {MIN_ERR_TOP} error(s): {(nerr >= MIN_ERR_TOP).sum()}")
""")

code(r"""
def t_ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    t = stats.t.ppf(0.975, len(v) - 1)
    return m, m - t * se, m + t * se

summ = []
for (clf, c), q in PER.groupby(["classifier", "condition"], sort=False):
    mae, lo, hi = t_ci(q.abs_err)
    summ.append(dict(classifier=clf, condition=c, sigma=SIGMA[c], model_acc=q.model_acc.mean(), MAE=mae, MAE_lo=lo,
                     MAE_hi=hi, MAE_sd=q.abs_err.std(ddof=1), RMSE=np.sqrt((q.error ** 2).mean()), r=stats.pearsonr(q.model_acc, q.human_acc)[0],
                     rho=stats.spearmanr(q.model_acc, q.human_acc)[0],
                     R2_identity=r2(q.human_acc.values, q.model_acc.values)))
SUMMARY = pd.DataFrame(summ)
SUMMARY.to_csv(os.path.join(OUT_TAB, "accuracy_metrics_by_classifier.csv"), index=False)

# best model = lowest MAE in the best-performing condition (CND all fibers)
best_tab = (SUMMARY[SUMMARY.condition == "CND_all"].set_index("classifier")[["MAE", "RMSE", "R2_identity", "model_acc"]]
            .assign(bias=lambda d: d.model_acc - y.mean(), mean_MAE_3_conditions=SUMMARY.groupby("classifier").MAE.mean())
            .sort_values("MAE"))
BEST = BEST_OVERRIDE or best_tab.index[0]
display(SUMMARY.round(3))
display(best_tab.round(4))
print("read-out used for Figs 1b-d, 2, 3 and A3-A10:", BEST)
""")

code(r"""
# listener-level paired tests across the three conditions (Fig 1a)
PAIRS = [("NO_CND", "CND_LS_MS"), ("NO_CND", "CND_all"), ("CND_LS_MS", "CND_all")]

def signflip_p(d, n_perm=N_PERM, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    obs, cnt, done = abs(d.mean()), 0, 0
    while done < n_perm:
        b = min(20_000, n_perm - done)
        null = (rng.choice([-1.0, 1.0], (b, len(d))) * d).mean(1)
        cnt += np.sum(np.abs(null) >= obs - 1e-15); done += b
    return (cnt + 1) / (n_perm + 1)

def rank_biserial(d):
    d = np.asarray(d, float); d = d[d != 0]
    rk = stats.rankdata(np.abs(d))
    return (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum()

def boot_test(d, n_boot=None, seed=1):
    # listener bootstrap of the mean paired difference: percentile 95% CI and two-sided p (2 x smaller tail around 0)
    n_boot = n_boot or N_BOOT_SUB
    d = np.asarray(d, float)
    m = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(1)
    tail = min(np.sum(m <= 0), np.sum(m >= 0))
    return np.percentile(m, 2.5), np.percentile(m, 97.5), min(1.0, 2 * (tail + 1) / (n_boot + 1))

def condition_tests(wide, label):
    # wide: listeners x CONDS; differences are b - a
    wide = wide[CONDS].dropna()
    fr = stats.friedmanchisquare(*[wide[c] for c in CONDS])
    W = fr.statistic / (len(wide) * (len(CONDS) - 1))
    out = []
    for a, b in PAIRS:
        d = (wide[b] - wide[a]).values
        blo, bhi, pb = boot_test(d)
        out.append(dict(test=label, n=len(wide), contrast=f"{COND_SHORT[b]} − {COND_SHORT[a]}", a=a, b=b,
                        mean_diff=d.mean(), median_diff=np.median(d), frac_b_lower=np.mean(d < 0),
                        p_wilcoxon=stats.wilcoxon(d).pvalue, rank_biserial=rank_biserial(d), p_signflip=signflip_p(d),
                        boot_ci_lo=blo, boot_ci_hi=bhi, p_boot=pb,
                        friedman_chi2=fr.statistic, friedman_p=fr.pvalue, kendall_W=W))
    T = pd.DataFrame(out)
    for k in ("p_wilcoxon", "p_signflip", "p_boot"):
        T[f"{k}_holm"] = holm(T[k].values)
        T[f"{k}_bonf"] = np.minimum(1, T[k].values * len(T))
    return T

ERR_TESTS = pd.concat([condition_tests(PER[PER.classifier == clf].pivot(index="subject", columns="condition",
                                                                        values="abs_err"), clf)
                       for clf in CLASSIFIERS], ignore_index=True)
ERR_TESTS.to_csv(os.path.join(OUT_TAB, "abs_error_condition_tests.csv"), index=False)
ERR_TESTS[["test", "contrast", "mean_diff", "frac_b_lower", "p_wilcoxon_holm", "p_wilcoxon_bonf", "p_signflip_holm",
           "rank_biserial", "friedman_p"]].round(4)
""")

# ==================================================================================================== methods
md(r"""
## Methods schematic
(a) Speech token → auditory-periphery model (per listener: audiogram and age-scaled CND) → mean-rate neurogram (example:
0 dB HL, no CND). (b) Audiograms of the 94 listeners: normal hearing (n = 31) and hearing loss (slight, mild or moderate, n = 63), with group means. (c) Auditory-nerve-fiber
survival vs age in the apical and basal cochlea, as used in the simulations. (d) Fibers per CF in the healthy cochlea
(0 dB HL, no CND) by spontaneous-rate type. (e) Shared autoencoder (held-out reconstruction of the
example neurogram by the fold-1 network).
(f) Read-out: code + listener-independent embedding noise → classifier → consonant. Drawing code: `cndcc.methods_figure`.
""")
code(r"""
from cndcc.methods_figure import make_methods_figure
fig_m, MDATA = make_methods_figure(save)
plt.show()
print("healthy fibers LS / MS / HS / total:", *MDATA["healthy"].sum(0).astype(int), int(MDATA["healthy"].sum()))
""")

# ==================================================================================================== codes
md(r"""
## Learned codes of all listeners (Figs 3, A8, A9)
Clean 16-d codes of all 94 listeners (20 tokens each) from the fold-1 shared encoder trained at σ = 0.45, so all three
conditions pass through the **same network** and share one coordinate system. Of the 94 listeners, 75 were the training
listeners of this network and 19 were held out (fold 1).
""")
code(r"""
Zs = {c: latent_file(ENCODER, c, EMB_SIGMA, EMB_FOLD) for c in CONDS}
EMB = {c: (np.r_[d["latent_train"], d["latent_val"]].astype(float), np.r_[d["label_train"], d["label_val"]],
           np.r_[d["pta_train"], d["pta_val"]]) for c, d in Zs.items()}
LAB = sorted(set(EMB["NO_CND"][1]))       # aba, ada, ... (same order as CONS)
assert [l[1:-1] for l in LAB] == CONS

def repel(p, span, dmin=0.11, iters=300):
    # spread overlapping text labels apart (positions in data units, span = axis ranges)
    q = p / span
    for _ in range(iters):
        moved = False
        for a in range(len(q)):
            for b in range(a + 1, len(q)):
                d = q[b] - q[a]; r = np.hypot(*d)
                if r < dmin:
                    u = d / r if r > 1e-9 else np.array([1.0, 0.0])
                    q[a] -= u * (dmin - r) / 2; q[b] += u * (dmin - r) / 2; moved = True
        if not moved:
            break
    return q * span
""")

# ==================================================================================================== code geometry
md(r"""
## Figure 3, Figs A8–A10 — code geometry, codes with decision noise, dimension importance and separability
**Fig 3:** (a–c) LDA of the codes of all 94 listeners for the three conditions (fold-1 network trained at σ = 0.45; one
projection fitted on the three conditions pooled), colored by consonant; (d–f) colored by the token's test SNR (each
consonant was presented at one fixed SNR, so SNR follows consonant identity); (g–i) colored by the listener's PTA.
**Figs A8, A9:** the same LDA with one draw of decision noise, and the predicted accuracy against PTA and age, at the
accuracy-matched σ (A8) and at a common σ = 0.45 (A9).
**Fig A10** (one row per condition, accuracy-matched σ, held-out listeners):
* (a) importance of each of the 16 code dimensions per hearing class: drop in the random forest's accuracy when that
  dimension is replaced by its training mean (same noise draws for the full and ablated code); the same dimensions are
  used for every hearing class (rank correlations between classes in the title);
* (b, c) total consonant separability of each listener's code: the variance of the listener's 10 consonant means in each
  dimension divided by σ² (signal-to-decision-noise ratio), summed over dimensions; against model accuracy (b) and the
  listener's measured accuracy (c).
""")
code(r"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
D_LAT, N_TR_DRAW, N_TE_DRAW = 16, 5, 20
LAB10 = ["aba", "ada", "aga", "aka", "ana", "asa", "asha", "ata", "ava", "aza"]

def ablation_rf(cond, sigma, fold):
    # importance: full code vs one dimension replaced by its training mean; identical noise draws for every variant
    d = latent_file(ENCODER, cond, sigma, fold)
    le = LabelEncoder().fit(LAB10)
    Xtr, ytr = d["latent_train"].astype(float), le.transform(d["label_train"])
    Xva, yva, sva = d["latent_val"].astype(float), le.transform(d["label_val"]), d["subject_val"].astype(str)
    nrng = np.random.default_rng(7 + 1000 * CONDS.index(cond) + 100 * fold + int(round(100 * sigma)))
    Xb = np.repeat(Xtr, N_TR_DRAW, 0); Xb = Xb + sigma * nrng.standard_normal(Xb.shape); yb = np.repeat(ytr, N_TR_DRAW)
    sc = StandardScaler().fit(Xb)
    clf = RandomForestClassifier(n_estimators=50, max_features="sqrt", random_state=42, n_jobs=-1).fit(sc.transform(Xb), yb)
    E = np.random.default_rng(100 + fold).standard_normal((N_TE_DRAW,) + Xva.shape) * sigma
    yt, st = np.tile(yva, N_TE_DRAW), np.tile(sva, N_TE_DRAW)
    mu, out = Xtr.mean(0), []
    for dim in [-1] + list(range(D_LAT)):
        Xc = Xva.copy()
        if dim >= 0:
            Xc[:, dim] = mu[dim]
        pred = clf.predict(sc.transform((Xc[None] + E).reshape(-1, D_LAT)))
        out += [dict(subject=u, dim=dim, acc=(pred[st == u] == yt[st == u]).mean()) for u in np.unique(sva)]
    return out

GEO = {}
geo_rows = []
for c in CONDS:
    A = pd.DataFrame([r_ for k in range(1, 6) for r_ in ablation_rf(c, SIGMA[c], k)])
    full = A[A.dim == -1].set_index("subject").acc
    A = A[A.dim >= 0].copy(); A["drop"] = full.reindex(A.subject).values - A.acc
    IMP = A.pivot(index="subject", columns="dim", values="drop")
    zrows = []
    for k in range(1, 6):
        d = latent_file(ENCODER, c, SIGMA[c], k)
        zrows += [dict(subject=u, label=l, **{f"z{i}": zz[i] for i in range(D_LAT)})
                  for zz, l, u in zip(d["latent_val"], d["label_val"], d["subject_val"].astype(str))]
    Zl = pd.DataFrame(zrows); zc = [f"z{i}" for i in range(D_LAT)]
    SEP = Zl.groupby("subject").apply(lambda q: q.groupby("label")[zc].mean().var(ddof=0) / SIGMA[c] ** 2)
    tot = SEP.sum(1)
    macc = PER[(PER.classifier == BEST) & (PER.condition == c)].set_index("subject").model_acc
    CLS = IMP.groupby(I.group.reindex(IMP.index)).mean().reindex(["Normal", "Slight", "Mild", "Moderate"])
    rc = CLS.T.corr("spearman")
    GEO[c] = dict(IMP=IMP, CLS=CLS, rc=rc, tot=tot, macc=macc)
    geo_rows.append(dict(condition=c, sigma=SIGMA[c], rho_sep_model=stats.spearmanr(tot.loc[macc.index], macc)[0],
                         rho_sep_human=stats.spearmanr(tot.loc[S], y.loc[S])[0], rho_sep_pta=stats.spearmanr(tot.loc[S], I.pta.loc[S])[0],
                         rho_NH_slight=rc.loc["Normal", "Slight"], rho_NH_mild=rc.loc["Normal", "Mild"],
                         rho_NH_moderate=rc.loc["Normal", "Moderate"]))
GEO_SUM = pd.DataFrame(geo_rows); GEO_SUM.to_csv(os.path.join(OUT_TAB, "code_geometry_separability.csv"), index=False)
GEO_SUM.round(3)
""")
code(r"""
Zp = np.concatenate([EMB[c][0] for c in CONDS]); Lp = np.concatenate([EMB[c][1] for c in CONDS])
LDAp = LinearDiscriminantAnalysis(n_components=2).fit(Zp, Lp)
E2 = {c: LDAp.transform(EMB[c][0]) for c in CONDS}
allE = np.concatenate(list(E2.values())); lo, hi = np.percentile(allE, [0.5, 99.5], 0); pad = 0.1 * (hi - lo); span = hi - lo + 2 * pad
sh_ = LDAp.explained_variance_ratio_[:2] * 100

# test SNR of every token, from the stimulus file names (VCV_<consonant>_<talker>_<SNR>SNR_<SPL>SPL.wav)
import glob as _glob, re as _re
SNR_OF = {}
for f_ in _glob.glob(os.path.join(paths.DATA, "stimuli", "VCV_*_*SNR_*.wav")):
    m_ = _re.search(r"VCV_(a[a-z]+a)_\d_(-?\d+)SNR", os.path.basename(f_))
    SNR_OF[m_.group(1)] = int(m_.group(2))
SNR_LEVELS = sorted(set(SNR_OF.values()))
_tol = ["#332288", "#44AA99", "#88CCEE", "#DDCC77", "#CC6677", "#AA4499", "#117733"]   # Tol muted, color-blind safe
SNR_COL = {v: _tol[i] for i, v in enumerate(SNR_LEVELS)}
print("test SNR per consonant (dB):", dict(sorted(SNR_OF.items(), key=lambda kv: kv[1])))

fig = plt.figure(figsize=(FIG_W * MM, 165 * MM))
g0 = fig.add_gridspec(3, 1, hspace=0.32, left=0.08, right=0.9, top=0.96, bottom=0.06)
g1 = g0[0].subgridspec(1, 3, wspace=0.22)
gS = g0[1].subgridspec(1, 3, wspace=0.22)            # row 2: test SNR
gP = g0[2].subgridspec(1, 3, wspace=0.22)            # row 3: PTA
for j, c in enumerate(CONDS):
    e, L, pta = E2[c], EMB[c][1], EMB[c][2]
    ax = fig.add_subplot(g1[0, j])
    for k, l in enumerate(LAB):
        ax.scatter(e[L == l, 0], e[L == l, 1], s=1.0, color=CON_PAL[k], lw=0, alpha=0.6)
    med = np.array([np.median(e[L == l], 0) for l in LAB]); pos = repel(med, span)
    for k in range(len(LAB)):
        if np.hypot(*((pos[k] - med[k]) / span)) > 0.02:
            ax.plot([med[k, 0], pos[k, 0]], [med[k, 1], pos[k, 1]], color=CON_PAL[k], lw=0.5, zorder=4)
        ax.text(pos[k, 0], pos[k, 1], CONS[k], fontsize=FS_MIN, fontweight="bold", ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=CON_PAL[k], lw=0.6, alpha=0.9))
    ax.set_title(COND_LABEL[c], fontsize=FS)
    axP = fig.add_subplot(gP[0, j])
    o = np.argsort(pta)
    scP = axP.scatter(e[o, 0], e[o, 1], c=pta[o], cmap=PTA_CMAP, norm=PTA_NORM, s=1.0, lw=0, alpha=0.8)
    axS = fig.add_subplot(gS[0, j])                     # colored by the token's test SNR
    snr = np.array([SNR_OF[l] for l in L])
    for v in SNR_LEVELS:
        axS.scatter(e[snr == v, 0], e[snr == v, 1], s=1.0, color=SNR_COL[v], lw=0, alpha=0.8, label=f"{v} dB")
    for i, axx in enumerate((ax, axS, axP)):
        axx.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); axx.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        axx.set_xlabel(f"LD 1 ({sh_[0]:.0f}% of between-consonant var.)", fontsize=FS_MIN + 0.5)
        if j == 0:
            axx.set_ylabel(["Colored by consonant", "Colored by test SNR", "Colored by PTA"][i]
                           + f"\nLD 2 ({sh_[1]:.0f}% of between-consonant var.)", fontsize=FS_MIN + 0.5)
        panel(axx, "abcdefghi"[3 * i + j], x=-0.16, y=1.04)

bb = gP[0, 2].get_position(fig)                       # PTA color bar beside row 3
cax = fig.add_axes([0.915, bb.y0 + 0.15 * bb.height, 0.012, 0.7 * bb.height])
cb = fig.colorbar(scP, cax=cax); cb.set_label("PTA (dB HL)", fontsize=FS_MIN + 0.5); cax.tick_params(labelsize=FS_MIN)
bb = gS[0, 2].get_position(fig)                       # discrete SNR legend beside row 2
hand = [Line2D([], [], marker="o", ls="", ms=3.5, color=SNR_COL[v]) for v in SNR_LEVELS]
labs = [f"{v} dB\n" + ", ".join(c[1:-1] for c in sorted(k for k, x in SNR_OF.items() if x == v)) for v in SNR_LEVELS]
fig.legend(hand, labs, title="Test SNR", title_fontsize=FS_MIN + 0.5, fontsize=FS_MIN, loc="center left",
           bbox_to_anchor=(0.905, bb.y0 + bb.height / 2), frameon=False, handletextpad=0.2, labelspacing=0.6,
           alignment="left")
save(fig, "Fig3_code_geometry")
plt.show()

# Figs A8, A9: the codes with decision noise (same LDA as Fig 3) and the resulting predictions vs PTA and age.
# A8: each condition at its own accuracy-matched sigma; A9: a common sigma for all conditions.
def cons_scatter(ax, e, L, lo_, hi_, pad_, span_):
    for k, l in enumerate(LAB):
        ax.scatter(e[L == l, 0], e[L == l, 1], s=0.7, color=CON_PAL[k], lw=0, alpha=0.55)
    med = np.array([np.median(e[L == l], 0) for l in LAB]); pos = repel(med, span_)
    for k in range(len(LAB)):
        ax.text(pos[k, 0], pos[k, 1], CONS[k], fontsize=FS_MIN, fontweight="bold", ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=CON_PAL[k], lw=0.6, alpha=0.9))
    ax.set_xlim(lo_[0] - pad_[0], hi_[0] + pad_[0]); ax.set_ylim(lo_[1] - pad_[1], hi_[1] + pad_[1])
    ax.tick_params(labelsize=FS_MIN)

def noise_fig(SIG, name, noise_label):
    nz = np.random.default_rng(2024)
    E2N = {c: LDAp.transform(EMB[c][0] + SIG[c] * nz.standard_normal(EMB[c][0].shape)) for c in CONDS}
    allN = np.concatenate([E2N[c] for c in CONDS])
    loN, hiN = np.minimum(lo, np.percentile(allN, 0.5, 0)), np.maximum(hi, np.percentile(allN, 99.5, 0))
    padN = 0.06 * (hiN - loN); spanN = hiN - loN + 2 * padN
    NC = {}
    for c in CONDS:                                        # the read-out itself: best classifier without and with noise
        C0 = model_cms(ENCODER, c, 0.0, clfs=None if BEST == "Mean of 4" else [BEST])
        C1 = model_cms(ENCODER, c, SIG[c], clfs=None if BEST == "Mean of 4" else [BEST])
        NC[c] = pd.DataFrame(dict(clean=pd.Series({u: acc(C0[u]) for u in S}), noisy=pd.Series({u: acc(C1[u]) for u in S})))
    fig = plt.figure(figsize=(FIG_W * MM, 150 * MM))
    gg = fig.add_gridspec(3, 4, width_ratios=[1, 1, 0.9, 0.9], wspace=0.34, hspace=0.42, left=0.075, right=0.99,
                          top=0.95, bottom=0.1)
    for i, c in enumerate(CONDS):
        L = EMB[c][1]
        ax = fig.add_subplot(gg[i, 0]); cons_scatter(ax, E2[c], L, loN, hiN, padN, spanN)
        ax.set_ylabel(f"{COND_LABEL[c]}\nLD 2 ({sh_[1]:.0f}%)", fontsize=FS_MIN + 0.5)
        if i == 0: ax.set_title("Clean codes", fontsize=FS)
        if i == 2: ax.set_xlabel(f"LD 1 ({sh_[0]:.0f}%)", fontsize=FS_MIN + 0.5)
        panel(ax, "aei"[i], x=-0.3, y=1.05)
        ax = fig.add_subplot(gg[i, 1]); cons_scatter(ax, E2N[c], L, loN, hiN, padN, spanN)
        ax.text(0.98, 0.03, f"σ = {SIG[c]:g}\n{BEST} accuracy (16-d) {100 * NC[c].noisy.mean():.0f}%",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_MIN)
        if i == 0: ax.set_title("Codes + one draw of decision noise", fontsize=FS)
        if i == 2: ax.set_xlabel(f"LD 1 ({sh_[0]:.0f}%)", fontsize=FS_MIN + 0.5)
        panel(ax, "bfj"[i], x=-0.12, y=1.05)
        q_ = NC[c].join(I[["pta", "age"]])
        for jj, (xv, xlab, xl) in enumerate((("pta", "PTA (dB HL)", (-2, 58)), ("age", "Age (years)", (15, 85)))):
            ax = fig.add_subplot(gg[i, 2 + jj])
            ax.scatter(q_[xv], q_.clean, s=5, facecolor="white", edgecolor="0.45", lw=0.4)
            ax.scatter(q_[xv], q_.noisy, s=4, color=COL[c], lw=0)
            ax.scatter(q_[xv], y.loc[q_.index], s=4, marker="x", color="k", lw=0.4)
            ax.set_ylim(0, 1.03); ax.set_xlim(*xl); ax.tick_params(labelsize=FS_MIN)
            rp, rm = stats.spearmanr(q_[xv], q_.noisy)[0], stats.spearmanr(q_[xv], y.loc[q_.index])[0]
            ax.text(0.97, 0.03, f"ρ predicted = {rp:.2f}\nρ measured = {rm:.2f}", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=FS_MIN)
            if jj == 0:
                ax.set_ylabel(f"Accuracy ({BEST})", fontsize=FS_MIN + 0.5)
            else:
                ax.set_yticklabels([])
            if i == 0: ax.set_title("Accuracy vs PTA" if jj == 0 else "Accuracy vs age", fontsize=FS)
            if i == 2: ax.set_xlabel(xlab, fontsize=FS_MIN + 0.5)
            panel(ax, ("cgk" if jj == 0 else "dhl")[i], x=-0.25 if jj == 0 else -0.1, y=1.05)
    fig.legend([Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec="0.45", mew=0.5),
                Line2D([], [], ls="", marker="o", ms=3, color="0.3"), Line2D([], [], ls="", marker="x", ms=3, color="k", mew=0.6)],
               ["predicted, no decision noise", f"predicted, {noise_label} (condition color)", "measured (listeners)"],
               fontsize=FS_MIN, loc="lower center", bbox_to_anchor=(0.71, 0.0), ncol=3, frameon=False, handletextpad=0.2)
    save(fig, name)
    plt.show()
    out = pd.DataFrame({c: dict(mean_pred_acc=NC[c].noisy.mean(),
                                MAE=(NC[c].noisy - y.loc[NC[c].index]).abs().mean(),
                                rho_PTA=stats.spearmanr(NC[c].noisy, I.pta.loc[NC[c].index])[0],
                                rho_age=stats.spearmanr(NC[c].noisy, I.age.loc[NC[c].index])[0]) for c in CONDS})
    display(out.round(3))
    return out

A8_TAB = noise_fig(SIGMA, "FigA8_embeddings_with_noise", "decision noise at the matched σ")
A9_TAB = noise_fig({c: 0.45 for c in CONDS}, "FigA9_embeddings_with_noise_common_sigma", "decision noise σ = 0.45")
pd.concat({"matched sigma": A8_TAB, "sigma 0.45": A9_TAB}).to_csv(os.path.join(OUT_TAB, "embeddings_with_noise_summary.csv"))

# Fig A10: dimension importance and consonant separability, one row per condition
fig = plt.figure(figsize=(FIG_W * MM, 150 * MM))
g2 = fig.add_gridspec(3, 3, wspace=0.38, hspace=0.7, width_ratios=[1.3, 1, 1], left=0.08, right=0.91, top=0.92, bottom=0.07)
for i_, c_ in enumerate(CONDS):
    G = GEO[c_]
    ax = fig.add_subplot(g2[i_, 0])
    for g, row in G["CLS"].iterrows():
        n_g = int((I.group.reindex(G["IMP"].index) == g).sum())
        ax.plot(range(D_LAT), row.values, marker="o", ms=2.0, lw=0.8, color=GROUP_COLORS[g], label=f"{g} (n = {n_g})")
    ax.set_xticks(range(D_LAT)); ax.set_xticklabels([str(i + 1) for i in range(D_LAT)], fontsize=FS_MIN)
    ax.set_ylabel(f"{COND_LABEL[c_]}\nAccuracy drop when removed", fontsize=FS_MIN + 0.5)
    if i_ == 2:
        ax.set_xlabel("Code dimension (1–16)", fontsize=FS_MIN + 0.5)
    rc = G["rc"]
    ax.set_title(f"Importance per hearing class\n(ρ with Normal: Slight {rc.loc['Normal', 'Slight']:.2f}, "
                 f"Mild {rc.loc['Normal', 'Mild']:.2f}, Moderate {rc.loc['Normal', 'Moderate']:.2f})", fontsize=FS_MIN + 0.5)
    if i_ == 0:
        ax.legend(fontsize=FS_MIN, ncol=2, loc="upper right", handlelength=1.2, columnspacing=0.8)
    panel(ax, "adg"[i_], x=-0.2, y=1.08)
    tot, macc = G["tot"], G["macc"]
    for k_, (yy, yl) in enumerate([(macc, f"Model accuracy ({BEST})"), (y, "Listener accuracy (measured)")]):
        ax = fig.add_subplot(g2[i_, 1 + k_])
        idx = yy.index.intersection(tot.index); o = I.pta.loc[idx].sort_values().index
        sc = ax.scatter(tot.loc[o], yy.loc[o], c=I.pta.loc[o], cmap=PTA_CMAP, norm=PTA_NORM, s=5, edgecolor="white", lw=0.25)
        ax.set_xscale("log"); ax.set_ylim(0.1, 1.03)
        if i_ == 2:
            ax.set_xlabel("Consonant separability of the code (Σ var / σ²)", fontsize=FS_MIN + 0.5)
        ax.set_ylabel(yl, fontsize=FS_MIN + 0.5)
        rho = stats.spearmanr(tot.loc[idx], yy.loc[idx])[0]
        ax.set_title(f"σ = {SIGMA[c_]:g}: ρ = {rho:.2f}", fontsize=FS_MIN + 0.5)
        panel(ax, ("beh" if k_ == 0 else "cfi")[i_], x=-0.27, y=1.08)
cax = fig.add_axes([0.925, 0.35, 0.01, 0.3]); fig.colorbar(sc, cax=cax).set_label("PTA (dB HL)", fontsize=FS_MIN + 0.5)
cax.tick_params(labelsize=FS_MIN)
save(fig, "FigA10_dimension_importance_separability")
plt.show()
""")

# ==================================================================================================== Fig 1
md(r"""
## Figure 1 — accuracy prediction
(a) MAE between model and listener accuracy for every classifier × condition (95% *t*-interval over listeners;
brackets: Holm-corrected Wilcoxon on per-listener |error| for all three condition pairs). (b–d) actual vs predicted
accuracy for the best model, colored by the listener's PTA; dashed line = identity.
""")
code(r"""
lo_ = min(PER.model_acc.min(), PER.human_acc.min()) - 0.02
LIM = (np.floor(lo_ * 20) / 20, 1.01)

def scatter_panel(ax, clf, c, s=7, annotate=True):
    q = PER[(PER.classifier == clf) & (PER.condition == c)]
    ax.plot(LIM, LIM, color="0.6", lw=0.6, ls="--", zorder=1)
    q = q.sort_values("pta")
    sc = ax.scatter(q.model_acc, q.human_acc, s=s, c=q.pta, cmap=PTA_CMAP, norm=PTA_NORM, edgecolor="white", lw=0.3,
                    zorder=2)
    r = SUMMARY[(SUMMARY.classifier == clf) & (SUMMARY.condition == c)].iloc[0]
    if annotate:
        ax.text(0.04, 0.97, f"MAE = {r.MAE:.3f}\nr = {r.r:.2f}\nρ = {r.rho:.2f}\nR$^2_\\mathrm{{id}}$ = {r.R2_identity:.2f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=FS_MIN, linespacing=1.2)
    ax.set_xlim(LIM); ax.set_ylim(LIM); ax.set_aspect("equal")
    return sc

fig = plt.figure(figsize=(183 * MM, 128 * MM))
gs = fig.add_gridspec(2, 3, height_ratios=[0.85, 1], hspace=0.42, wspace=0.35)
ax = fig.add_subplot(gs[0, :])
w = 0.26
for i, clf in enumerate(CLASSIFIERS):
    xc = i + (0.35 if clf == "Mean of 4" else 0)
    for j, c in enumerate(CONDS):
        r = SUMMARY[(SUMMARY.classifier == clf) & (SUMMARY.condition == c)].iloc[0]
        x = xc + (j - 1) * w
        ax.bar(x, r.MAE, w * 0.88, color=COL[c], lw=0, zorder=2)
        ax.errorbar(x, r.MAE, yerr=[[r.MAE - r.MAE_lo], [r.MAE_hi - r.MAE]], fmt="none", ecolor="k",
                    elinewidth=0.5, capsize=1.2, zorder=3)                                   # 95% t-interval
    # all three pairs: LS+MS vs No CND (lowest), All vs LS+MS, All vs No CND (top); Holm-corrected Wilcoxon
    tt = ERR_TESTS[ERR_TESTS.test == clf].copy()
    tt["lvl"] = tt.apply(lambda r_: {("NO_CND", "CND_LS_MS"): 0, ("CND_LS_MS", "CND_all"): 1, ("NO_CND", "CND_all"): 2}[(r_.a, r_.b)], axis=1)
    top = SUMMARY[SUMMARY.classifier == clf].MAE_hi.max()
    for _, rr in tt.sort_values("lvl").iterrows():
        k = rr.lvl
        x0, x1 = xc + (CONDS.index(rr.a) - 1) * w, xc + (CONDS.index(rr.b) - 1) * w
        yb = top + 0.006 + k * 0.012
        ax.plot([x0, x0, x1, x1], [yb - 0.002, yb, yb, yb - 0.002], color="k", lw=0.5)
        ax.text((x0 + x1) / 2, yb + 0.0005, stars(rr.p_wilcoxon_holm), ha="center", va="bottom", fontsize=5.5)
ax.axvline(len(CLFS) - 0.5 + 0.175, color="0.8", lw=0.5, zorder=0)
ax.set_xticks([i + (0.35 if clf == "Mean of 4" else 0) for i, clf in enumerate(CLASSIFIERS)])
ax.set_xticklabels([CLF_SHORT[c] for c in CLASSIFIERS])
ax.set_ylabel("Mean absolute error\n(model vs listener accuracy)")
ax.set_ylim(0, SUMMARY.MAE_hi.max() + 0.05); ax.set_xlim(-0.55, len(CLASSIFIERS) - 0.15)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[c]) for c in CONDS],
          labels=[f"{COND_LABEL[c]} (σ = {SIGMA[c]:g})" for c in CONDS], ncol=3, loc="upper center",
          bbox_to_anchor=(0.5, 1.2), handlelength=1, columnspacing=1.2)
panel(ax, "a", x=-0.07, y=1.05)
for k, c in enumerate(CONDS):
    ax = fig.add_subplot(gs[1, k])
    sc = scatter_panel(ax, BEST, c)
    ax.set_title(f"{COND_LABEL[c]}")
    ax.set_xlabel(f"Predicted accuracy ({BEST})")
    if k == 0:
        ax.set_ylabel("Actual accuracy (listener)")
    if k == 2:
        cax = ax.inset_axes([1.05, 0.1, 0.05, 0.8])
        fig.colorbar(sc, cax=cax).set_label("PTA (dB HL)", fontsize=5.5)
        cax.tick_params(labelsize=5)
    panel(ax, "bcd"[k], x=-0.24)
save(fig, "Fig1_accuracy_MAE_and_actual_vs_predicted")
plt.show()
""")

# ==================================================================================================== pooled matrices
md(r"""
## Pooled confusion matrices: r, JS and TV with listener-bootstrap CIs and tests (Figs 2f and A3)
Pooled matrix = mean of the 94 row-normalized listener matrices (human) or of the 94 model predictions (best model).
Comparison measures, each on the **whole matrix** (rows normalized, each consonant weighted 1/10) and on the
**error pattern** only (off-diagonal cells renormalized to sum to 1):
* **r** — Pearson correlation over cells (higher = more similar);
* **JS** — Jensen–Shannon divergence in bits (0–1, lower = more similar);
* **TV** — total-variation distance, ½ Σ|p − q| (0–1, lower = more similar; the share of probability mass that has to move).

Error bars: 95% **listener-bootstrap** percentile CIs (listeners resampled with replacement, the human and all model
matrices resampled together, 5,000 resamples). Brackets (default): **bootstrap test** of the paired difference between two
conditions on the same resamples (two-sided p = 2 × the smaller tail of the bootstrap differences around 0), Holm over the
3 pairs; the within-listener condition-swap **permutation** p values are in the same table (`FIG3_BRACKET_TEST` switches
the brackets of Fig A3; Fig 2f shows both). Note: a resampled pooled divergence is biased upwards (duplicated listeners make the pooled human matrix
noisier), so the CIs are shifted above the point estimates; the paired differences are much less affected.
Fig A3 bottom (h–j): every confusion (the 90 off-diagonal cells of the pooled matrices), model vs human, one panel per condition;
filled brown = the 10 most frequent human confusions, open = the 10 most frequent model confusions (labeled);
dashed = identity; r and Spearman ρ over the 90 cells (r here equals the error-pattern r in panel e).
""")
code(r"""
Hs = np.stack([Hn[u] for u in S])
Ms = {c: np.stack([rown(CM[(BEST, c)][u]) for u in S]) for c in CONDS}
HP = Hs.mean(0); MP = {c: Ms[c].mean(0) for c in CONDS}

def batch_metrics(A, Hpool):
    # A: (B,10,10) pooled model matrices; Hpool: (10,10) or (B,10,10) pooled human matrices
    # returns dict of arrays (B,) for r/JS/TV, whole matrix and error pattern
    Hpool = np.broadcast_to(Hpool, A.shape)
    out = {}
    for part, tag in (("full", "whole"), ("off", "err")):
        p = Hpool.reshape(len(A), -1) / K if part == "full" else Hpool[:, OFF]
        q = A.reshape(len(A), -1) / K if part == "full" else A[:, OFF]
        p = p / p.sum(1, keepdims=True); q = q / q.sum(1, keepdims=True)
        pc, qc = p - p.mean(1, keepdims=True), q - q.mean(1, keepdims=True)
        out[f"r_{tag}"] = (qc * pc).sum(1) / (np.linalg.norm(qc, axis=1) * np.linalg.norm(pc, axis=1))
        m = 0.5 * (p + q)
        kl = lambda a, mm: np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(mm > 0, mm, 1)), 0).sum(-1)
        out[f"JS_{tag}"] = 0.5 * kl(p, m) + 0.5 * kl(q, m)
        out[f"TV_{tag}"] = 0.5 * np.abs(q - p).sum(1)
    return out

METRICS = ["r_whole", "JS_whole", "TV_whole", "r_err", "JS_err", "TV_err"]
POPV = {c: {k: v[0] for k, v in batch_metrics(MP[c][None], HP).items()} for c in CONDS}
rng = np.random.default_rng(11)
pop_tests = []
for a, b in PAIRS:
    obs = {k: POPV[b][k] - POPV[a][k] for k in METRICS}
    sw = rng.random((N_PERM_POP, len(S))) < 0.5                        # swap this listener's two model matrices
    A_ = (np.einsum("pn,nij->pij", (~sw).astype(float), Ms[a]) + np.einsum("pn,nij->pij", sw.astype(float), Ms[b])) / len(S)
    B_ = (np.einsum("pn,nij->pij", (~sw).astype(float), Ms[b]) + np.einsum("pn,nij->pij", sw.astype(float), Ms[a])) / len(S)
    ma, mb = batch_metrics(A_, HP), batch_metrics(B_, HP)
    for k in METRICS:
        null = mb[k] - ma[k]
        pop_tests.append(dict(metric=k, a=a, b=b, contrast=f"{COND_SHORT[b]} − {COND_SHORT[a]}", value_a=POPV[a][k],
                              value_b=POPV[b][k], diff=obs[k],
                              p_perm=(np.sum(np.abs(null) >= abs(obs[k]) - 1e-15) + 1) / (N_PERM_POP + 1)))
POP_TESTS = pd.DataFrame(pop_tests)

# listener bootstrap: resample listeners (human and model matrices together), recompute every pooled measure
bidx = np.random.default_rng(12).integers(0, len(S), (N_BOOT_POP, len(S)))
HPb = Hs[bidx].mean(1)                                                # (B,10,10) resampled pooled human matrices
BOOTM = {c: batch_metrics(Ms[c][bidx].mean(1), HPb) for c in CONDS}
POP_CI = pd.DataFrame([dict(condition=c, metric=k, value=POPV[c][k], ci_lo=np.percentile(BOOTM[c][k], 2.5),
                            ci_hi=np.percentile(BOOTM[c][k], 97.5), boot_mean=BOOTM[c][k].mean())
                       for c in CONDS for k in METRICS])
bt = []
for _, rr in POP_TESTS.iterrows():
    d = BOOTM[rr.b][rr.metric] - BOOTM[rr.a][rr.metric]
    tail = min(np.sum(d <= 0), np.sum(d >= 0))
    bt.append(dict(diff_ci_lo=np.percentile(d, 2.5), diff_ci_hi=np.percentile(d, 97.5),
                   p_boot=min(1.0, 2 * (tail + 1) / (N_BOOT_POP + 1))))
POP_TESTS = pd.concat([POP_TESTS, pd.DataFrame(bt)], axis=1)
for k in ("p_perm", "p_boot"):
    POP_TESTS[f"{k}_holm"] = POP_TESTS.groupby("metric")[k].transform(lambda p: holm(p.values))
    POP_TESTS[f"{k}_bonf"] = np.minimum(1, POP_TESTS[k] * 3)
POP_CI.to_csv(os.path.join(OUT_TAB, "population_cm_bootstrap_ci.csv"), index=False)
display(POP_CI.pivot(index="metric", columns="condition", values=["value", "ci_lo", "ci_hi"]).round(4))
POP_TESTS.insert(0, "model", BEST)
POP_TESTS.to_csv(os.path.join(OUT_TAB, "population_cm_tests.csv"), index=False)
display(pd.DataFrame(POPV).T.round(4))
POP_TESTS.round(4)
""")

md(r"""
## Figure 2 — error patterns: shared structure, missing place confusions, no individual specificity
(a–c) Pooled confusion matrices (mean of the 94 row-normalized listener matrices): human, the all-fiber model (best
read-out, accuracy-matched σ) and model − human (percentage points). (d) Every confusion (90 off-diagonal cells), model
vs human rate, all-fiber model; top-10 human and model confusions labeled. (e) Error-type profile of the pooled
matrices: share of the error mass by which phonetic features differ (V voicing, M manner, P place). (f) Per listener
(≥ `MIN_ERR_TOP` errors and errors in both test sessions): error-pattern JS between the listener and the model (three
conditions), the other listeners' mean matrix, and the listener's own other session (test–retest, 10 trials per
consonant each, a conservative reliability ceiling); mean ± 95% listener-bootstrap CI, points = listeners. Left of (f):
error-pattern JS between the pooled model and pooled human matrices (a–b), 95% listener-bootstrap CI. Brackets
(pooled and individual): listener-bootstrap / within-listener permutation test (condition swap; for individual listeners
a sign flip of the paired difference), each Holm over the 3 pairs.
""")
code(r"""
FOCUS = "CND_all"
TS = em.ERR_TYPES
PROF = pd.DataFrame({"Human": em.error_type_profile(HP), **{c: em.error_type_profile(MP[c]) for c in CONDS}}, index=TS)
keep3 = nerr.index[nerr >= MIN_ERR_TOP]
F3 = PER[(PER.classifier == BEST) & PER.subject.isin(keep3)].pivot(index="subject", columns="condition", values="JS_err")[CONDS]
F3["REF"] = REF.loc[F3.index, "JS_err"].astype(float)
F3["TR"] = pd.Series({u: em.js_err(h["S1"][u], h["S2"][u]) for u in F3.index})
F3 = F3.dropna()
F3_COLS = CONDS + ["REF", "TR"]
f3_boot = np.random.default_rng(31).integers(0, len(F3), (N_BOOT_SUB, len(F3)))
F3_SUM = pd.DataFrame([dict(predictor=c, n=len(F3), mean=F3[c].mean(), ci_lo=np.percentile(F3[c].values[f3_boot].mean(1), 2.5),
                            ci_hi=np.percentile(F3[c].values[f3_boot].mean(1), 97.5)) for c in F3_COLS])
F3_TESTS = pd.DataFrame([dict(contrast=f"{a} − {b}", mean_diff=(F3[a] - F3[b]).mean(),
                              **dict(zip(["ci_lo", "ci_hi", "p_boot"], em.boot_test((F3[a] - F3[b]).values, N_BOOT_SUB))),
                              p_wilcoxon=stats.wilcoxon(F3[a] - F3[b]).pvalue)
                         for a, b in [(c, "REF") for c in CONDS] + [("REF", "TR")]])
F3_TESTS["p_boot_holm"] = holm(F3_TESTS.p_boot.values)
# paired tests between the three conditions on the same listeners (bootstrap + Wilcoxon, Holm over the 3 pairs)
F3_COND = em.condition_tests(F3, CONDS, PAIRS, N_BOOT_SUB)
F3_COND.to_csv(os.path.join(OUT_TAB, "fig2_individual_js_condition_tests.csv"), index=False)
PROF.to_csv(os.path.join(OUT_TAB, "fig2_error_type_profile.csv"))
F3_SUM.to_csv(os.path.join(OUT_TAB, "fig2_individual_js_summary.csv"), index=False)
F3_TESTS.to_csv(os.path.join(OUT_TAB, "fig2_individual_js_tests.csv"), index=False)

fig = plt.figure(figsize=(FIG_W * MM, 150 * MM))
g0 = fig.add_gridspec(2, 1, height_ratios=[1, 1.08], hspace=0.36, left=0.07, right=0.945, top=0.95, bottom=0.08)
g1 = g0[0].subgridspec(1, 6, width_ratios=[1, 1, 0.05, 0.22, 1, 0.05], wspace=0.12)
g2 = g0[1].subgridspec(1, 3, width_ratios=[1, 1.05, 1.38], wspace=0.42)
g2f = g2[0, 2].subgridspec(1, 2, width_ratios=[0.46, 1], wspace=0.07)
norm = mcolors.PowerNorm(gamma=0.35, vmin=0, vmax=100)
dnorm = mcolors.TwoSlopeNorm(vmin=-15, vcenter=0, vmax=15)

def cm_heat(ax, P, nrm, cmap, fmt, thresh, show_y):
    im_ = ax.imshow(P, cmap=cmap, norm=nrm)
    for i in range(K):
        for j in range(K):
            v = P[i, j]
            if abs(v) >= thresh:
                dark = nrm(v) > 0.62 if cmap == "Blues" else abs(nrm(v) - 0.5) > 0.36
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=FS_MIN, color="white" if dark else "0.15")
    ax.set_xticks(range(K)); ax.set_xticklabels(CONS, fontsize=FS_MIN)
    ax.set_yticks(range(K)); ax.set_yticklabels(CONS if show_y else [], fontsize=FS_MIN)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Response", fontsize=FS_MIN + 0.5)
    return im_

ax = fig.add_subplot(g1[0, 0])
cm_heat(ax, 100 * HP, norm, "Blues", lambda v: f"{v:.0f}", 1, True)
ax.set_ylabel("Presented consonant", fontsize=FS_MIN + 0.5)
ax.set_title(f"Human (pooled)\naccuracy {100 * np.trace(HP) / K:.1f}%", fontsize=FS)
panel(ax, "a", x=-0.22, y=1.13)
ax = fig.add_subplot(g1[0, 1])
im = cm_heat(ax, 100 * MP[FOCUS], norm, "Blues", lambda v: f"{v:.0f}", 1, False)
ax.set_title(f"Model, {COND_LABEL[FOCUS]}\naccuracy {100 * np.trace(MP[FOCUS]) / K:.1f}%", fontsize=FS)
panel(ax, "b", x=-0.06, y=1.13)
cax = fig.add_subplot(g1[0, 2]); cb = fig.colorbar(im, cax=cax); cb.set_ticks([0, 1, 5, 20, 50, 100])
cb.set_label("% of presentations", fontsize=FS_MIN + 0.5); cax.tick_params(labelsize=FS_MIN)
ax = fig.add_subplot(g1[0, 4])
imd = cm_heat(ax, 100 * (MP[FOCUS] - HP), dnorm, "RdBu_r", lambda v: f"{v:+.0f}", 3, True)
ax.set_title("Model − human\n(percentage points)", fontsize=FS)
panel(ax, "c", x=-0.2, y=1.13)
cax = fig.add_subplot(g1[0, 5]); cb = fig.colorbar(imd, cax=cax, extend="both")
cb.set_label("Model more (red) / less (blue) often", fontsize=FS_MIN); cax.tick_params(labelsize=FS_MIN)

# d: every confusion, model vs human
ax = fig.add_subplot(g2[0, 0])
hx, my = 100 * HP[OFF], 100 * MP[FOCUS][OFF]
pairs_ = [(CONS[i], CONS[j]) for i, j in np.argwhere(OFF)]
top_h, top_m = set(np.argsort(hx)[::-1][:TOP_N]), set(np.argsort(my)[::-1][:TOP_N])
lim = 1.08 * max(hx.max(), my.max())
ax.plot([0, lim], [0, lim], color="0.6", ls="--", lw=0.6, zorder=1)
rest = [i for i in range(len(hx)) if i not in top_h | top_m]
ax.scatter(hx[rest], my[rest], s=4, color="0.7", lw=0, zorder=2)
ho, mo, both = sorted(top_h - top_m), sorted(top_m - top_h), sorted(top_h & top_m)
ax.scatter(hx[ho], my[ho], s=9, color=HUMAN_COL, lw=0, zorder=3, label=f"Top {TOP_N} human")
ax.scatter(hx[mo], my[mo], s=9, facecolor="white", edgecolor=COL[FOCUS], lw=0.8, zorder=3, label=f"Top {TOP_N} model")
ax.scatter(hx[both], my[both], s=11, color=HUMAN_COL, edgecolor=COL[FOCUS], lw=0.8, zorder=4, label="Top in both")
lab = sorted(top_h | top_m)
pts = np.c_[hx[lab], my[lab]]
pos = repel(pts.copy() + np.array([0.0, 0.04 * lim]), np.array([lim, lim]), dmin=0.1)
for (x_, y_), (tx, ty), i in zip(pts, pos, lab):
    ax.plot([x_, tx], [y_, ty], color="0.55", lw=0.3, zorder=2)
    ax.text(tx, ty, f"{pairs_[i][0]}→{pairs_[i][1]}", fontsize=FS_MIN, ha="center", va="center", zorder=5,
            bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.75))
r_ = np.corrcoef(hx, my)[0, 1]; rho_ = stats.spearmanr(hx, my)[0]
ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
ax.set_xlabel("Human confusion (% of presentations)", fontsize=FS_MIN + 0.5)
ax.set_ylabel(f"Model confusion (%)", fontsize=FS_MIN + 0.5)
ax.set_title(f"{COND_LABEL[FOCUS]}: r = {r_:.2f}, ρ = {rho_:.2f}", fontsize=FS)
ax.legend(loc="upper left", fontsize=FS_MIN, handletextpad=0.1, borderaxespad=0.1)
panel(ax, "d", x=-0.28, y=1.06)

# e: error-type profile
ax = fig.add_subplot(g2[0, 1])
ecol = plt.get_cmap("Set2").colors
rowsP = ["Human"] + CONDS
left = np.zeros(len(rowsP))
yy = np.arange(len(rowsP))[::-1]
for t_, et in enumerate(TS):
    v = PROF.loc[et, rowsP].values
    ax.barh(yy, v, left=left, color=ecol[t_], lw=0, height=0.62, label=et)
    for y0, vv, ll in zip(yy, v, left):
        if vv >= 0.08:
            ax.text(ll + vv / 2, y0, f"{100 * vv:.0f}", ha="center", va="center", fontsize=FS_MIN)
    left += v
ax.set_yticks(yy); ax.set_yticklabels(["Human"] + [COND_SHORT[c] for c in CONDS])
ax.set_xlim(0, 1); ax.set_xlabel("Share of error mass", fontsize=FS_MIN + 0.5)
ax.legend(ncol=7, fontsize=FS_MIN, loc="upper center", bbox_to_anchor=(0.45, 1.2), handlelength=0.6, columnspacing=0.5,
          handletextpad=0.2, title="Features that differ (V voicing, M manner, P place)", title_fontsize=FS_MIN)
panel(ax, "e", x=-0.2, y=1.06)

# f (left): pooled error-pattern JS, the three conditions (listener-bootstrap CI; brackets = paired bootstrap, Holm)
axp = fig.add_subplot(g2f[0, 0])
TPOOL = POP_TESTS[POP_TESTS.metric == "JS_err"]
CIP = POP_CI[POP_CI.metric == "JS_err"].set_index("condition")
for x, c in enumerate(CONDS):
    v0 = POPV[c]["JS_err"]
    axp.errorbar(x, v0, yerr=[[v0 - CIP.loc[c, "ci_lo"]], [CIP.loc[c, "ci_hi"] - v0]], fmt="o", ms=3.4, color="k",
                 mfc=COL[c], mec="k", mew=0.4, elinewidth=0.9, capsize=1.6, zorder=3)
for _, rr in TPOOL.iterrows():
    k_ = {("NO_CND", "CND_LS_MS"): 0, ("CND_LS_MS", "CND_all"): 1, ("NO_CND", "CND_all"): 2}[(rr.a, rr.b)]
    x0, x1 = CONDS.index(rr.a), CONDS.index(rr.b)
    yb = 0.40 + 0.065 * k_
    axp.plot([x0, x0, x1, x1], [yb - 0.015, yb, yb, yb - 0.015], color="k", lw=0.45)
    axp.text((x0 + x1) / 2, yb + 0.003, f"{stars(rr.p_boot_holm)} / {stars(rr.p_perm_holm)}", ha="center",
             va="bottom", fontsize=FS_MIN)
axp.text(1, 0.63, "bootstrap /\npermutation", ha="center", va="bottom", fontsize=FS_MIN - 0.5, linespacing=1.1)
axp.set_xlim(-0.6, 2.6); axp.set_xticks(range(3)); axp.set_xticklabels([COND_SHORT[c] for c in CONDS], fontsize=FS_MIN,
                                                                         rotation=90)
axp.set_ylim(0, 1.24); axp.set_yticks(np.arange(0, 1.01, 0.2))
axp.set_ylabel("Error-pattern JS, bits (↓ closer)", fontsize=FS_MIN + 0.5)
axp.set_title("Pooled", fontsize=FS)
panel(axp, "f", x=-0.95, y=1.06)

# f (right): individual error-pattern JS vs references
ax = fig.add_subplot(g2f[0, 1], sharey=axp)
xl = {**{c: COND_SHORT[c] for c in CONDS}, "REF": "Other\nlisteners", "TR": "Own other\nsession"}
fc = {**COL, "REF": HUMAN_COL, "TR": "0.25"}
jit_ = np.random.default_rng(4).uniform(-0.13, 0.13, len(F3))
for x, c in enumerate(F3_COLS):
    ax.scatter(x + jit_, F3[c].values, s=2, color=fc[c], alpha=0.35, lw=0, zorder=1)
    r0 = F3_SUM.set_index("predictor").loc[c]
    ax.errorbar(x, r0["mean"], yerr=[[r0["mean"] - r0.ci_lo], [r0.ci_hi - r0["mean"]]], fmt="o", ms=3.4, color="k",
                mfc=fc[c], mec="k", mew=0.4, elinewidth=0.9, capsize=1.6, zorder=3)
lvl = {("NO_CND", "CND_LS_MS"): 0, ("CND_LS_MS", "CND_all"): 1, ("NO_CND", "CND_all"): 2}
for _, rr in F3_COND.iterrows():
    k_ = lvl[(rr.a, rr.b)]; x0, x1 = CONDS.index(rr.a), CONDS.index(rr.b)
    yb = 1.04 + 0.065 * k_
    ax.plot([x0, x0, x1, x1], [yb - 0.015, yb, yb, yb - 0.015], color="k", lw=0.45)
    ax.text((x0 + x1) / 2, yb + 0.003, f"{stars(rr.p_boot_holm)} / {stars(rr.p_signflip_holm)}", ha="center",
            va="bottom", fontsize=FS_MIN)
ax.axvline(2.5, color="0.85", lw=0.5, zorder=0)
ax.set_xticks(range(len(F3_COLS))); ax.set_xticklabels([xl[c] for c in F3_COLS], fontsize=FS_MIN)
ax.tick_params(labelleft=False)
ax.set_title(f"Individual listeners (n = {len(F3)})", fontsize=FS)
save(fig, "Fig2_error_patterns")
plt.show()
display(PROF.round(3)); display(F3_SUM.round(3))
display(F3_COND.round(4))
F3_TESTS.round(4)
""")

code(r"""
def top_confusions(P, n=TOP_N):
    idx = np.argwhere(OFF)
    v = P[OFF]
    o = np.argsort(v)[::-1][:n]
    return [(CONS[idx[i][0]], CONS[idx[i][1]], idx[i][0], idx[i][1], v[i]) for i in o]

fig = plt.figure(figsize=(FIG_W * MM, FIG_HMAX * MM))
gs0 = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.78, 1.05], hspace=0.42, top=0.95, bottom=0.06, left=0.08, right=0.955)
g1 = gs0[0].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.18)
g2 = gs0[1].subgridspec(1, 3, wspace=0.42)
g3 = gs0[2].subgridspec(1, 3, wspace=0.3)

norm = mcolors.PowerNorm(gamma=0.35, vmin=0, vmax=100)
cmap = plt.get_cmap("Blues")
mats = [("Human (pooled)", HP, HUMAN_COL)] + [(f"{COND_LABEL[c]}\n{BEST}", MP[c], COL[c]) for c in CONDS]
for k, (title, P, tc) in enumerate(mats):
    ax = fig.add_subplot(g1[0, k])
    im = ax.imshow(100 * P, cmap=cmap, norm=norm)
    for i in range(K):
        for j in range(K):
            v = 100 * P[i, j]
            if v >= 1:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5,
                        color="white" if norm(v) > 0.62 else "0.15")
    ax.set_xticks(range(K)); ax.set_xticklabels(CONS, fontsize=5)
    ax.set_yticks(range(K)); ax.set_yticklabels(CONS if k == 0 else [], fontsize=5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=FS)
    ax.set_xlabel("Response", fontsize=5.5)
    if k == 0:
        ax.set_ylabel("Presented consonant", fontsize=5.5)
    panel(ax, "abcd"[k], x=-0.2 if k == 0 else -0.08, y=1.12)
cax = fig.add_subplot(g1[0, 4])
cb = fig.colorbar(im, cax=cax); cb.set_label("% of presentations", fontsize=5.5)
cb.set_ticks([0, 1, 5, 20, 50, 100]); cax.tick_params(labelsize=5)

NAMES = {"r": "Pearson r (higher = closer)", "JS": "JS divergence, bits (lower = closer)",
         "TV": "TV distance (lower = closer)"}
for k, base in enumerate(("r", "JS", "TV")):
    ax = fig.add_subplot(g2[0, k])
    for gi, tag in enumerate(("whole", "err")):
        key = f"{base}_{tag}"
        for j, c in enumerate(CONDS):
            x = gi + (j - 1) * 0.26
            ci = POP_CI[(POP_CI.condition == c) & (POP_CI.metric == key)].iloc[0]
            ax.bar(x, POPV[c][key], 0.23, color=COL[c], lw=0)
            ax.errorbar(x, POPV[c][key], yerr=[[max(0, POPV[c][key] - ci.ci_lo)], [max(0, ci.ci_hi - POPV[c][key])]],
                        fmt="none", ecolor="k", elinewidth=0.5, capsize=1)
        T = POP_TESTS[POP_TESTS.metric == key]
        top = POP_CI[POP_CI.metric == key].ci_hi.max()
        pcol = "p_boot_holm" if FIG3_BRACKET_TEST == "bootstrap" else "p_perm_holm"
        for n_, (_, rr) in enumerate(T.sort_values("contrast", key=lambda s_: s_.map(
                {"LS+MS − No CND": 0, "All − LS+MS": 1, "All − No CND": 2})).iterrows()):
            x0 = gi + (CONDS.index(rr.a) - 1) * 0.26; x1 = gi + (CONDS.index(rr.b) - 1) * 0.26
            yb = top * (1.06 + 0.1 * n_) if base != "r" else top + 0.05 + 0.07 * n_
            ax.plot([x0, x0, x1, x1], [yb - top * 0.02, yb, yb, yb - top * 0.02], color="k", lw=0.45)
            ax.text((x0 + x1) / 2, yb, stars(rr[pcol]), ha="center", va="bottom", fontsize=5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Whole\nmatrix", "Error\npattern"])
    ax.set_ylabel(NAMES[base], fontsize=5.8)
    ax.set_ylim(0, (1.3 if base == "r" else 1.42) * POP_CI[POP_CI.metric.str.startswith(base + "_")].ci_hi.max())
    if k == 1:
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[c]) for c in CONDS],
                  labels=[f"{COND_LABEL[c]} ({BEST})" for c in CONDS], loc="lower center", bbox_to_anchor=(0.5, 1.13),
                  ncol=3, fontsize=5.3, handlelength=0.9)
    panel(ax, "efg"[k], x=-0.3, y=1.04)

# h-j: every confusion (off-diagonal cell) of the pooled matrices, model vs human, one panel per condition
hx = 100 * HP[OFF]
pairs_ = [(CONS[i], CONS[j]) for i, j in np.argwhere(OFF)]
top_h = set(np.argsort(hx)[::-1][:TOP_N])
lim = 1.08 * max(hx.max(), max(100 * MP[c][OFF].max() for c in CONDS))
for k, c in enumerate(CONDS):
    ax = fig.add_subplot(g3[0, k])
    my = 100 * MP[c][OFF]
    top_m = set(np.argsort(my)[::-1][:TOP_N])
    ax.plot([0, lim], [0, lim], color="0.6", ls="--", lw=0.6, zorder=1)
    rest = [i for i in range(len(hx)) if i not in top_h | top_m]
    ax.scatter(hx[rest], my[rest], s=5, color="0.7", lw=0, zorder=2)
    mo = sorted(top_m - top_h); ho = sorted(top_h - top_m); both = sorted(top_h & top_m)
    ax.scatter(hx[ho], my[ho], s=10, color=HUMAN_COL, lw=0, zorder=3, label=f"top {TOP_N} human")
    ax.scatter(hx[mo], my[mo], s=10, facecolor="white", edgecolor=COL[c], lw=0.9, zorder=3, label=f"top {TOP_N} model")
    ax.scatter(hx[both], my[both], s=12, color=HUMAN_COL, edgecolor=COL[c], lw=0.9, zorder=4, label="top in both")
    lab = sorted(top_h | top_m)
    pts = np.c_[hx[lab], my[lab]]
    pos = repel(pts.copy() + np.array([0.0, 0.04 * lim]), np.array([lim, lim]), dmin=0.095)
    for (x_, y_), (tx, ty), i in zip(pts, pos, lab):
        ax.plot([x_, tx], [y_, ty], color="0.55", lw=0.3, zorder=2)
        ax.text(tx, ty, f"{pairs_[i][0]}→{pairs_[i][1]}", fontsize=FS_MIN, ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.75))
    r_ = np.corrcoef(hx, my)[0, 1]; rho = stats.spearmanr(hx, my)[0]
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
    ax.set_xlabel("Human confusion (% of presentations)")
    if k == 0:
        ax.set_ylabel(f"Model confusion ({BEST}, %)")
        ax.legend(loc="center right", fontsize=5, handletextpad=0.1, borderaxespad=0.2)
    ax.set_title(f"{COND_LABEL[c]}\nr = {r_:.2f}, ρ = {rho:.2f} (90 confusions)", fontsize=6)
    panel(ax, "hij"[k], x=-0.25, y=1.04)
save(fig, "FigA3_pooled_confusion_matrices")
plt.show()
""")

# ==================================================================================================== supp: CMs at a common sigma
md(r"""
## Fig A4 — confusion matrices of all three conditions at the same decision noise (σ = 0.45)
Pooled confusion matrices (mean of the 94 row-normalized listener matrices; best read-out) when every condition gets the
same decision noise, σ = 0.45 (the accuracy-matched value of all-fiber CND), compared with the pooled human matrix.
Top: % of presentations. Bottom: model − human, in percentage points (red = the model makes this response more often
than listeners, blue = less often). Titles give the model accuracy and the error-pattern r and JS against the human matrix.
At a common σ the conditions differ in accuracy as well as in pattern; the accuracy-matched matrices are in Fig A3a–d.
""")
code(r"""
SIG_COMMON = 0.45
CMc = {c: model_cms(ENCODER, c, SIG_COMMON, clfs=None if BEST == "Mean of 4" else [BEST]) for c in CONDS}
MPc = {c: np.mean([rown(CMc[c][u]) for u in S], 0) for c in CONDS}
mets = {c: {k: v[0] for k, v in batch_metrics(MPc[c][None], HP).items()} for c in CONDS}
CM_COMMON = pd.DataFrame([dict(condition=c, sigma=SIG_COMMON, model_acc=np.trace(MPc[c]) / K, human_acc=np.trace(HP) / K,
                               **mets[c]) for c in CONDS])
CM_COMMON.to_csv(os.path.join(OUT_TAB, "pooled_cm_common_sigma.csv"), index=False)

fig = plt.figure(figsize=(FIG_W * MM, 106 * MM))
gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.16, hspace=0.42, left=0.07, right=0.94,
                      top=0.84, bottom=0.08)
norm = mcolors.PowerNorm(gamma=0.35, vmin=0, vmax=100)
dlim = 10
dnorm = mcolors.TwoSlopeNorm(vmin=-dlim, vcenter=0, vmax=dlim)

def heat(ax, P, nrm, cmap, fmt, show_y, thresh):
    im_ = ax.imshow(P, cmap=cmap, norm=nrm)
    for i in range(K):
        for j in range(K):
            v = P[i, j]
            if abs(v) >= thresh:
                dark = nrm(v) > 0.62 if cmap == "Blues" else abs(nrm(v) - 0.5) > 0.38
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=FS_MIN, color="white" if dark else "0.15")
    ax.set_xticks(range(K)); ax.set_xticklabels(CONS, fontsize=FS_MIN)
    ax.set_yticks(range(K)); ax.set_yticklabels(CONS if show_y else [], fontsize=FS_MIN)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im_

mats = [("Human (pooled)", HP, None)] + [(COND_LABEL[c], MPc[c], c) for c in CONDS]
for k, (title, P, c) in enumerate(mats):
    ax = fig.add_subplot(gs[0, k])
    im = heat(ax, 100 * P, norm, "Blues", lambda v: f"{v:.0f}", k == 0, 1)
    if c is None:
        ax.set_title(f"{title}\naccuracy {100 * np.trace(HP) / K:.1f}%", fontsize=FS)
    else:
        m_ = mets[c]
        ax.set_title(f"{title}, σ = {SIG_COMMON:g}\naccuracy {100 * np.trace(P) / K:.1f}%; "
                     f"error r = {m_['r_err']:.2f}, JS = {m_['JS_err']:.2f}", fontsize=FS_MIN + 0.5)
    ax.set_xlabel("Response", fontsize=FS_MIN + 0.5)
    if k == 0:
        ax.set_ylabel("Presented consonant", fontsize=FS_MIN + 0.5)
    panel(ax, "abcd"[k], x=-0.22 if k == 0 else -0.08, y=1.16)
cax = fig.add_subplot(gs[0, 4]); cb = fig.colorbar(im, cax=cax); cb.set_label("% of presentations", fontsize=FS_MIN + 0.5)
cb.set_ticks([0, 1, 5, 20, 50, 100]); cax.tick_params(labelsize=FS_MIN)

for k, c in enumerate(CONDS):
    ax = fig.add_subplot(gs[1, k + 1])
    imd = heat(ax, 100 * (MPc[c] - HP), dnorm, "RdBu_r", lambda v: f"{v:+.0f}", k == 0, 3)
    ax.set_title(f"{COND_LABEL[c]} − human", fontsize=FS)
    ax.set_xlabel("Response", fontsize=FS_MIN + 0.5)
    if k == 0:
        ax.set_ylabel("Presented consonant", fontsize=FS_MIN + 0.5)
    panel(ax, "efg"[k], x=-0.22 if k == 0 else -0.08, y=1.08)
ax0 = fig.add_subplot(gs[1, 0]); ax0.axis("off")
ax0.text(0.5, 0.5, "Difference maps\n(model − human,\npercentage points;\nvalues ≥ 3 shown)", ha="center", va="center",
         fontsize=FS_MIN + 0.5, transform=ax0.transAxes)
cax = fig.add_subplot(gs[1, 4]); cb = fig.colorbar(imd, cax=cax, extend="both")
cb.set_label("Model − human (pp)", fontsize=FS_MIN + 0.5); cax.tick_params(labelsize=FS_MIN)
fig.suptitle(f"Pooled confusion matrices at a common decision noise (σ = {SIG_COMMON:g}), {BEST}", fontsize=FS_MAX, y=0.995)
save(fig, "FigA4_confusion_matrices_common_sigma")
plt.show()
CM_COMMON.round(3)
""")

# ==================================================================================================== supp: random-embedding control
md(r"""
## Fig A5 — random-code control
The read-out applied to random codes instead of the learned ones: every token of every listener gets an independent
16-d code drawn from N(0, I) (the learned codes are batch-normalized to zero mean and unit variance, so the scale
matches). Everything else is identical to the main analysis: the same five listener-wise folds, the same four
classifiers and settings, five noisy copies per training token, 10 listener-bootstrap fits × 2 noisy draws per
held-out token. Decision noise: none, 0.45 and 0.60 (the accuracy-matched values of the main analysis).
""")
code(r"""
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
RND_SIGMAS = [0.0, 0.45, 0.60]
RND_LAT, RND_TOK = 16, 2 * K                   # 16-d codes; 10 consonants x 2 talkers per listener

def rnd_clf(name, seed):
    # identical to scripts/classify_coarse_sigma.py
    if name == "Logistic Regression":
        return LogisticRegression(solver="lbfgs", max_iter=1000, random_state=seed, C=1.0)
    if name == "Random Forest":
        return RandomForestClassifier(n_jobs=1, random_state=seed, n_estimators=50, max_features="sqrt")
    if name == "SVM":
        return SVC(kernel="rbf", random_state=seed, C=1.0, gamma="scale")
    return XGBClassifier(subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=1, verbosity=0,
                         objective="multi:softmax", num_class=K, n_estimators=150, learning_rate=0.05, max_depth=6)

def rnd_codes(subjs, seed):
    g = np.random.default_rng(seed)
    X = g.standard_normal((len(subjs) * RND_TOK, RND_LAT))
    lab = np.tile(np.repeat(np.arange(K), 2), len(subjs))
    return X, lab, np.repeat(np.asarray(subjs), RND_TOK)

def rnd_fold(clf_name, sigma, fold):
    held = list(F[fold]); train = [u for u in S if u not in held]
    Xtr, ytr, str_ = rnd_codes(train, 500 + fold)          # same random codes for every classifier and sigma
    Xva, yva, sva = rnd_codes(held, 900 + fold)
    rng = np.random.default_rng(1000 + 100 * fold)
    nrng = np.random.default_rng(7 + 100 * fold + int(100 * sigma))
    rows_ = {p: np.flatnonzero(str_ == p) for p in train}
    cms = {u: np.zeros((K, K)) for u in held}
    for b in range(1, 11):                                  # 10 listener-bootstrap fits
        idx = np.concatenate([rows_[p] for p in rng.choice(train, len(train), replace=True)])
        if sigma > 0:
            Xb = np.repeat(Xtr[idx], 5, 0); Xb = Xb + sigma * nrng.standard_normal(Xb.shape); yb = np.repeat(ytr[idx], 5)
            Xt = np.repeat(Xva, 2, 0); Xt = Xt + sigma * nrng.standard_normal(Xt.shape)
            yt, st = np.repeat(yva, 2), np.repeat(sva, 2)
        else:
            Xb, yb, Xt, yt, st = Xtr[idx], ytr[idx], Xva, yva, sva
        sc = StandardScaler().fit(Xb)
        pred = rnd_clf(clf_name, 42 + b).fit(sc.transform(Xb), yb).predict(sc.transform(Xt))
        for u in held:
            w = st == u
            np.add.at(cms[u], (yt[w], pred[w]), 1)
    return clf_name, sigma, cms

jobs = [(c_, s_, k_) for c_ in CLFS for s_ in RND_SIGMAS for k_ in F]
outs = Parallel(n_jobs=-1)(delayed(rnd_fold)(*j) for j in jobs)
RND_CM = {}
for c_, s_, cms in outs:
    RND_CM.setdefault((c_, s_), {}).update(cms)
for s_ in RND_SIGMAS:                                       # mean of 4 = pooled counts of the four classifiers
    RND_CM[("Mean of 4", s_)] = {u: sum(RND_CM[(c_, s_)][u] for c_ in CLFS) for u in S}

rrows = []
for (c_, s_), C in RND_CM.items():
    a_ = pd.Series({u: acc(C[u]) for u in S})
    err_ = (a_ - y.loc[S]).abs()
    rrows.append(dict(classifier=c_, sigma=s_, model_acc=a_.mean(), MAE=err_.mean(), r=stats.pearsonr(a_, y.loc[S])[0],
                      rho=stats.spearmanr(a_, y.loc[S])[0], R2_identity=r2(y.loc[S].values, a_.values)))
RND = pd.DataFrame(rrows)
RND.to_csv(os.path.join(OUT_TAB, "random_embedding_control.csv"), index=False)
display(RND.round(3))
""")
code(r"""
REAL = SUMMARY.set_index(["classifier", "condition"])
fig = plt.figure(figsize=(FIG_W * MM, 58 * MM))
gg = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.35, 1.35], wspace=0.55, left=0.06, right=0.99, top=0.82, bottom=0.3)
# a: predicted vs actual accuracy, random codes, best read-out at sigma = 0.45
ax = fig.add_subplot(gg[0, 0])
Cr = RND_CM[(BEST, 0.45)]
pa = np.array([acc(Cr[u]) for u in S]); ha = y.loc[S].values; pt = I.pta.loc[S].values
o = np.argsort(pt)
ax.plot([0, 1], [0, 1], ls="--", color="0.6", lw=0.6)
sc_ = ax.scatter(pa[o], ha[o], c=pt[o], cmap=PTA_CMAP, norm=PTA_NORM, s=4, lw=0)
rr_ = RND[(RND.classifier == BEST) & (RND.sigma == 0.45)].iloc[0]
ax.text(0.97, 0.03, f"MAE = {rr_.MAE:.2f}\nr = {rr_.r:.2f}\nR²id = {rr_.R2_identity:.2f}", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=FS_MIN)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
ax.set_xlabel(f"Predicted accuracy ({BEST})", fontsize=FS_MIN + 0.5); ax.set_ylabel("Actual accuracy", fontsize=FS_MIN + 0.5)
ax.set_title("Random codes, σ = 0.45", fontsize=FS)
panel(ax, "a", x=-0.35, y=1.1)
# b: pooled confusion matrix of the random codes
ax = fig.add_subplot(gg[0, 1])
P_ = np.mean([rown(Cr[u]) for u in S], 0)
im_ = ax.imshow(100 * P_, cmap="Blues", norm=mcolors.PowerNorm(gamma=0.35, vmin=0, vmax=100))
for i_ in range(K):
    for j_ in range(K):
        ax.text(j_, i_, f"{100 * P_[i_, j_]:.0f}", ha="center", va="center", fontsize=FS_MIN - 1, color="0.15")
ax.set_xticks(range(K)); ax.set_xticklabels(CONS, fontsize=FS_MIN); ax.set_yticks(range(K)); ax.set_yticklabels(CONS, fontsize=FS_MIN)
ax.tick_params(length=0); [sp_.set_visible(False) for sp_ in ax.spines.values()]
ax.set_xlabel("Response", fontsize=FS_MIN + 0.5); ax.set_ylabel("Presented", fontsize=FS_MIN + 0.5)
ax.set_title(f"Pooled matrix, accuracy {100 * np.trace(P_) / K:.0f}%", fontsize=FS)
panel(ax, "b", x=-0.3, y=1.1)
# c, d: MAE and Pearson r, learned codes (CND all fibers, matched sigma) vs random codes at each sigma
# learned codes of each condition at its accuracy-matched sigma vs random codes at the two matched sigmas
BARS = [(("learned", c_), COL[c_], f"Learned codes, {COND_LABEL[c_]} (σ = {SIGMA[c_]:g})") for c_ in CONDS] + \
       [(("random", 0.45), "white", "Random codes, σ = 0.45"), (("random", 0.60), "white", "Random codes, σ = 0.60")]
HATCH = {0.45: "", 0.60: "//////"}
for k_, (met, ylab) in enumerate((("MAE", "Mean absolute error"), ("r", "Pearson r (predicted vs actual)"))):
    ax = fig.add_subplot(gg[0, 2 + k_])
    w_ = 0.16
    for i_, clf in enumerate(CLASSIFIERS):
        for j_, ((kind_, key), colr, lab) in enumerate(BARS):
            v = REAL.loc[(clf, key), met] if kind_ == "learned" else \
                RND[(RND.classifier == clf) & (RND.sigma == key)][met].iloc[0]
            if kind_ == "learned":
                ax.bar(i_ + (j_ - 2) * w_, v, w_ * 0.9, color=colr, lw=0, label=lab if i_ == 0 else None)
            else:
                ax.bar(i_ + (j_ - 2) * w_, v, w_ * 0.9, facecolor="white", edgecolor="0.25", lw=0.4, hatch=HATCH[key],
                       label=lab if i_ == 0 else None)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(CLASSIFIERS)))
    ax.set_xticklabels([CLF_SHORT[c_].replace("\n", " ") for c_ in CLASSIFIERS], fontsize=FS_MIN, rotation=35,
                       ha="right", rotation_mode="anchor")
    ax.set_ylabel(ylab, fontsize=FS_MIN + 0.5)
    panel(ax, "cd"[k_], x=-0.25, y=1.1)
    if k_ == 0:
        hl_, ll_ = ax.get_legend_handles_labels()
fig.legend(hl_, ll_, fontsize=FS_MIN, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False,
           handlelength=1.0, columnspacing=1.0)
cax = fig.add_axes([0.075, 0.075, 0.12, 0.018])
cb_ = fig.colorbar(sc_, cax=cax, orientation="horizontal"); cb_.set_label("PTA (dB HL)", fontsize=FS_MIN)
cax.tick_params(labelsize=FS_MIN - 0.5)
save(fig, "FigA5_random_embedding_control")
plt.show()
""")

# ==================================================================================================== supp: listener-shuffle permutation
md(r"""
## Fig A6 — listener-shuffle permutation control
Null hypothesis: the model's prediction for a listener is no more related to that listener than the prediction made
for any other listener. Within each cross-validation fold, the held-out listeners' simulated codes are reassigned at
random to the other held-out listeners of the same fold. Because the classifiers of a fold are fixed and a code's
prediction does not depend on whose label it carries, this is equivalent to permuting the predicted confusion matrices
among the held-out listeners of each fold (folds are PTA-stratified, so every fold spans the full range of hearing).
10,000 permutations; one-sided p = (number of permutations at least as good as observed + 1) / (10,000 + 1).
Measures: MAE, Pearson r and R²id of predicted vs measured accuracy (all 94 listeners) and the mean error-pattern JS
(listeners with ≥ 5 errors and errors in both sessions, as in Fig 2f).
""")
code(r"""
N_SHUF = 10_000
FOLD_OF = I.fold.loc[S]
fold_idx = [np.flatnonzero(FOLD_OF.values == k_) for k_ in sorted(FOLD_OF.unique())]
keepJ = [u for u in S if u in F3.index]                     # Fig 2f listeners (n = 63)
pos = {u: i_ for i_, u in enumerate(S)}
shuf_rows, NULLS = [], {}
rng_s = np.random.default_rng(2025)
PERMS = np.empty((N_SHUF, len(S)), int)
for b_ in range(N_SHUF):                                   # same permutations for every condition and classifier
    pm = np.arange(len(S))
    for ix in fold_idx:
        pm[ix] = rng_s.permutation(ix)
    PERMS[b_] = pm
ha = y.loc[S].values
for clf in CLASSIFIERS:
    for c_ in CONDS:
        C = CM[(clf, c_)]
        pa = np.array([acc(C[u]) for u in S])
        # pairwise error-pattern JS between listener u's human matrix and the prediction made for listener v (same fold)
        Jm = np.full((len(S), len(S)), np.nan)
        for ix in fold_idx:
            for i_ in ix:
                if S[i_] not in keepJ:
                    continue
                for j_ in ix:
                    Jm[i_, j_] = cm_metrics(H[S[i_]], C[S[j_]])["JS_err"]
        jrows = np.array([pos[u] for u in keepJ])
        def stats_of(pm):
            pp = pa[pm]
            return (np.abs(pp - ha).mean(), np.corrcoef(pp, ha)[0, 1], r2(ha, pp), np.nanmean(Jm[jrows, pm[jrows]]))
        obs = stats_of(np.arange(len(S)))
        null = np.array([stats_of(pm) for pm in PERMS])
        NULLS[(clf, c_)] = (obs, null)
        better = [null[:, 0] <= obs[0], null[:, 1] >= obs[1], null[:, 2] >= obs[2], null[:, 3] <= obs[3]]
        pv = [(b.sum() + 1) / (N_SHUF + 1) for b in better]
        shuf_rows.append(dict(classifier=clf, condition=c_, MAE=obs[0], MAE_null_mean=null[:, 0].mean(),
                              MAE_null_95=np.percentile(null[:, 0], 5), p_MAE=pv[0], r=obs[1],
                              r_null_mean=null[:, 1].mean(), r_null_95=np.percentile(null[:, 1], 95), p_r=pv[1],
                              R2=obs[2], R2_null_mean=null[:, 2].mean(), p_R2=pv[2], JS_err=obs[3],
                              JS_null_mean=np.nanmean(null[:, 3]), p_JS=pv[3]))
SHUF = pd.DataFrame(shuf_rows)
SHUF.to_csv(os.path.join(OUT_TAB, "listener_shuffle_permutation.csv"), index=False)
display(SHUF.round(4))
""")
code(r"""
fig, axs = plt.subplots(3, 3, figsize=(FIG_W * MM, 130 * MM), gridspec_kw=dict(wspace=0.3, hspace=0.75, left=0.08,
                                                                               right=0.99, top=0.93, bottom=0.07))
MEAS = [(0, "Mean absolute error", "lower"), (1, "Pearson r (predicted vs actual)", "higher"),
        (3, "Mean error-pattern JS (bits)", "lower")]
for i_, (k_, lab, better_) in enumerate(MEAS):
    for j_, c_ in enumerate(CONDS):
        ax = axs[i_, j_]
        obs, null = NULLS[(BEST, c_)]
        v = null[:, k_]
        ax.hist(v[np.isfinite(v)], bins=50, color="0.75", lw=0)
        ax.axvline(obs[k_], color=COL[c_], lw=1.2)
        q_ = SHUF[(SHUF.classifier == BEST) & (SHUF.condition == c_)].iloc[0]
        pv = {0: q_.p_MAE, 1: q_.p_r, 3: q_.p_JS}[k_]
        xt_, ha_ = (0.02, "left") if k_ == 1 else (0.98, "right")      # r: observed line sits on the right
        ax.text(xt_, 0.95, f"observed {obs[k_]:.3f}\nnull {np.nanmean(v):.3f}\n{fmt_p(pv)}", transform=ax.transAxes,
                ha=ha_, va="top", fontsize=FS_MIN)
        ax.set_xlabel(f"{lab} ({better_} = better)", fontsize=FS_MIN + 0.5)
        ax.set_yticks([])
        for sp_ in ("left",):
            ax.spines[sp_].set_visible(False)
        if i_ == 0:
            ax.set_title(f"{COND_LABEL[c_]}, σ = {SIGMA[c_]:g}", fontsize=FS)
        if j_ == 0:
            ax.set_ylabel("Permutations", fontsize=FS_MIN + 0.5)
        panel(ax, "abcdefghi"[3 * i_ + j_], x=-0.08, y=1.08)
fig.suptitle(f"{BEST}: real assignment of simulated listeners (colored line) vs 10,000 within-fold listener shuffles (gray)",
             fontsize=FS, y=0.995)
save(fig, "FigA6_listener_shuffle_permutation")
plt.show()
""")

# ==================================================================================================== supp: within-class distances
md(r"""
## Figs A11 and A12 — within-class and between-class distances in the code, without and with decision noise
Codes of all 94 listeners from every fold's network (five folds × three initializations; distances computed within each
network and then averaged). For every consonant: the within-class RMS distance (tokens to their consonant centroid, pooled
over listeners and talkers), the distance between consonant centroids, and the nearest-centroid error (share of tokens
closer to another consonant's centroid than to their own). "With decision noise": 20 draws of σε per token at the
accuracy-matched σ (A11a, A12) or at a common σ = 0.45 (A11b). The noise is isotropic, so the noisy within-class distance
is √(within² + 16σ²) and the centroids do not move. A12d adds each consonant's most frequent confusion for the random
forest (CND of all fibers) and for listeners.
""")
code(r"""
WC_SETTINGS = {"matched": SIGMA, "common": {c: 0.45 for c in CONDS}}
WC_SEEDS, WC_DRAW, D_CODE = [42, 1, 2], 20, 16
wc_rows, wc_cons, wc_tok = [], [], []
for setting, SIG_ in WC_SETTINGS.items():
    for c in CONDS:
        s_ = SIG_[c]
        for seed in WC_SEEDS:
            for k in range(1, 6):
                d_ = latent_file(ENCODER, c, s_, k, seed)
                Zc = np.r_[d_["latent_train"], d_["latent_val"]].astype(float)
                lab_ = np.r_[d_["label_train"], d_["label_val"]]
                held_ = np.r_[np.zeros(len(d_["label_train"]), bool), np.ones(len(d_["label_val"]), bool)]
                subj_ = np.r_[d_["subject_train"], d_["subject_val"]].astype(str)
                yc = np.array([LAB.index(l) for l in lab_])
                rng_ = np.random.default_rng(1000 * seed + 10 * k + CONDS.index(c))
                for kind in ("clean", "noisy"):
                    if kind == "noisy":
                        X_ = np.repeat(Zc, WC_DRAW, 0) + s_ * rng_.standard_normal((len(Zc) * WC_DRAW, D_CODE))
                        y_, h_, sb_ = np.repeat(yc, WC_DRAW), np.repeat(held_, WC_DRAW), np.repeat(subj_, WC_DRAW)
                    else:
                        X_, y_, h_, sb_ = Zc, yc, held_, subj_
                    Cn = np.array([X_[y_ == j].mean(0) for j in range(K)])                 # consonant centroids
                    dist_ = np.linalg.norm(X_[:, None, :] - Cn[None], axis=2)
                    own = dist_[np.arange(len(X_)), y_]
                    other = np.where(np.eye(K, dtype=bool)[y_], np.inf, dist_).min(1)
                    CC = np.linalg.norm(Cn[:, None] - Cn[None], axis=2)
                    cd_ = CC[np.triu_indices(K, 1)]; np.fill_diagonal(CC, np.inf)
                    W2 = np.mean(own ** 2)
                    wc_rows.append(dict(setting=setting, condition=c, sigma=s_, seed=seed, fold=k, kind=kind,
                                        within_rms=np.sqrt(W2), between_centroid=cd_.mean(), ratio=cd_.mean() / np.sqrt(W2),
                                        nc_error=np.mean(other < own)))
                    for j in range(K):
                        w_ = y_ == j
                        wc_cons.append(dict(setting=setting, condition=c, sigma=s_, seed=seed, fold=k, kind=kind,
                                            consonant=CONS[j], within_rms=np.sqrt(np.mean(own[w_] ** 2)),
                                            nearest_centroid=CC[j].min(), nearest_consonant=CONS[CC[j].argmin()],
                                            nc_error=np.mean(other[w_] < own[w_])))
                    if setting == "matched" and seed == 42:
                        wc_tok.append(pd.DataFrame(dict(condition=c, kind=kind, margin=(other - own)[h_])))
WC = pd.DataFrame(wc_rows); WCC = pd.DataFrame(wc_cons); WCT = pd.concat(wc_tok)
WC_SUM = WC.groupby(["setting", "condition", "sigma", "kind"], sort=False).agg(
    within_rms=("within_rms", "mean"), within_sd=("within_rms", "std"), between_centroid=("between_centroid", "mean"),
    ratio=("ratio", "mean"), nc_error=("nc_error", "mean")).reset_index()
_mode = lambda v: v.value_counts().index[0]
WCC_SUM = WCC.groupby(["setting", "condition", "kind", "consonant"], sort=False).agg(
    sigma=("sigma", "first"), within_rms=("within_rms", "mean"), nearest_centroid=("nearest_centroid", "mean"),
    nearest_consonant=("nearest_consonant", _mode), nc_error=("nc_error", "mean")).reset_index()
WCC_SUM["separation"] = WCC_SUM.nearest_centroid / WCC_SUM.within_rms
# per-consonant accuracy and most frequent confusion: random forest (accuracy-matched sigma) and listeners
top_rows = []
for who, P_ in [("Human", HP)] + [(c, MP[c]) for c in CONDS]:
    for i_, cn in enumerate(CONS):
        r_ = P_[i_].copy(); r_[i_] = -1
        top_rows.append(dict(who=who, consonant=cn, accuracy=P_[i_, i_], top_confusion=CONS[int(np.argmax(r_))],
                             top_confusion_rate=r_.max()))
TOPC = pd.DataFrame(top_rows)
# check: noisy within-class RMS = sqrt(clean^2 + 16 sigma^2)
_w = WC_SUM.pivot_table(index=["setting", "condition", "sigma"], columns="kind", values="within_rms").reset_index()
assert np.allclose(_w.noisy, np.sqrt(_w.clean ** 2 + D_CODE * _w.sigma ** 2), atol=0.01)
WC_SUM.to_csv(os.path.join(OUT_TAB, "within_class_distances.csv"), index=False)
WCC_SUM.to_csv(os.path.join(OUT_TAB, "within_class_distances_per_consonant.csv"), index=False)
TOPC.to_csv(os.path.join(OUT_TAB, "top_confusion_per_consonant.csv"), index=False)
display(WC_SUM.round(3))
""")
code(r"""
# Fig A11: within-class spread, between-centroid distance and their ratio, without and with decision noise
from matplotlib.patches import Patch
fig = plt.figure(figsize=(FIG_W * MM, 112 * MM))
gw = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.38, left=0.07, right=0.98, top=0.88, bottom=0.09)
for j_, (setting, ttl) in enumerate((("matched", f"Accuracy-matched σ ({SIGMA['NO_CND']:.2f} / {SIGMA['CND_LS_MS']:.2f} / {SIGMA['CND_all']:.2f})"),
                                     ("common", "Common σ = 0.45"))):
    ax = fig.add_subplot(gw[0, j_]); w_ = 0.36
    for i_, c in enumerate(CONDS):
        q_ = WC_SUM[(WC_SUM.setting == setting) & (WC_SUM.condition == c)].set_index("kind")
        sd_ = WC[(WC.setting == setting) & (WC.condition == c)].groupby("kind").within_rms.std()
        ax.bar(i_ - w_ / 2, q_.loc["clean", "within_rms"], w_ * 0.92, facecolor="white", edgecolor=COL[c], lw=1)
        ax.bar(i_ + w_ / 2, q_.loc["noisy", "within_rms"], w_ * 0.92, color=COL[c], lw=0)
        ax.errorbar([i_ - w_ / 2, i_ + w_ / 2], [q_.loc["clean", "within_rms"], q_.loc["noisy", "within_rms"]],
                    yerr=[sd_["clean"], sd_["noisy"]], fmt="none", ecolor="k", elinewidth=0.5, capsize=1)
        ax.text(i_ + w_ / 2, q_.loc["noisy", "within_rms"] + 0.12,
                f"+{100 * (q_.loc['noisy', 'within_rms'] / q_.loc['clean', 'within_rms'] - 1):.0f}%", ha="center", fontsize=FS_MIN)
        ax.plot([i_ - w_, i_ + w_], [q_.loc["clean", "between_centroid"]] * 2, color="k", lw=1.0, ls="--")
    ax.set_xticks(range(3)); ax.set_xticklabels([COND_SHORT[c] for c in CONDS]); ax.set_ylim(0, 5)
    ax.set_ylabel("Distance in the 16-d code"); ax.set_title(ttl, fontsize=FS)
    panel(ax, "ab"[j_], x=-0.22, y=1.06)
ax = fig.add_subplot(gw[0, 2])
for c in CONDS:
    for setting, mk in (("matched", "o"), ("common", "s")):
        q_ = WC_SUM[(WC_SUM.setting == setting) & (WC_SUM.condition == c)].set_index("kind")
        ax.plot([0, 1], [q_.loc["clean", "ratio"], q_.loc["noisy", "ratio"]], color=COL[c], marker=mk, ms=3.2, lw=0.9,
                ls="-" if setting == "matched" else ":", mfc=COL[c] if setting == "matched" else "white")
ax.set_xticks([0, 1]); ax.set_xticklabels(["No noise", "With decision noise"]); ax.set_xlim(-0.3, 1.3)
ax.set_ylabel("Between-centroid / within-class distance"); ax.set_title("Separation of consonants", fontsize=FS)
panel(ax, "c", x=-0.25, y=1.06)
for i_, c in enumerate(CONDS):
    ax = fig.add_subplot(gw[1, i_]); q_ = WCT[WCT.condition == c]; bins_ = np.linspace(-3, 4, 60)
    for kind, st_ in (("clean", dict(histtype="step", color=COL[c], lw=1)), ("noisy", dict(color=COL[c], alpha=0.45, lw=0))):
        m_ = q_[q_.kind == kind].margin.values
        ax.hist(m_, bins=bins_, density=True, label=("no noise" if kind == "clean" else "with noise")
                + f" ({100 * np.mean(m_ < 0):.0f}% < 0)", **st_)
    ax.axvline(0, color="k", lw=0.6); ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.set_title(f"{COND_LABEL[c]}, σ = {SIGMA[c]:g}", fontsize=FS)
    ax.set_xlabel("Margin: nearest other centroid − own centroid")
    if i_ == 0:
        ax.set_ylabel("Density (held-out tokens)")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2, fontsize=FS_MIN)
    panel(ax, "def"[i_], x=-0.2, y=1.06)
fig.legend([Patch(facecolor="white", edgecolor="0.3"), Patch(facecolor="0.4"), Line2D([], [], color="k", ls="--"),
            Line2D([], [], color="0.3", marker="o", ms=3), Line2D([], [], color="0.3", marker="s", ms=3, mfc="white", ls=":")],
           ["within-class RMS, no noise", "within-class RMS, with decision noise", "mean between-centroid distance",
            "accuracy-matched σ", "common σ = 0.45"], loc="upper center", ncol=5, frameon=False, fontsize=FS_MIN)
save(fig, "FigA11_within_class_distances")
plt.show()
""")
code(r"""
# Fig A12: the same per presented consonant (ordered by test SNR), with model and listener accuracy and top confusions
ORDER_SNR = sorted(CONS, key=lambda c_: (SNR_OF["a" + c_ + "a"], CONS.index(c_)))
xs = np.arange(K); wb = 0.27
def wcc(c, kind, col, setting="matched"):
    return WCC_SUM[(WCC_SUM.setting == setting) & (WCC_SUM.condition == c) & (WCC_SUM.kind == kind)].set_index("consonant").loc[ORDER_SNR, col].values
def snr_axis(ax):
    ax.set_xticks(xs); ax.set_xticklabels([f"/{c_}/" for c_ in ORDER_SNR]); ax.set_xlim(-0.6, K - 0.4)
    lv = [SNR_OF["a" + c_ + "a"] for c_ in ORDER_SNR]
    for b_ in [i_ + 0.5 for i_ in range(K - 1) if lv[i_] != lv[i_ + 1]]:
        ax.axvline(b_, color="0.85", lw=0.5, zorder=0)
    return lv
fig = plt.figure(figsize=(FIG_W * MM, 160 * MM))
gp = fig.add_gridspec(4, 1, hspace=0.55, height_ratios=[1, 1, 1, 1.25], left=0.08, right=0.99, top=0.93, bottom=0.08)
ax = fig.add_subplot(gp[0])
for i_, c in enumerate(CONDS):
    xo = xs + (i_ - 1) * wb
    ax.bar(xo, wcc(c, "noisy", "within_rms"), wb * 0.9, color=COL[c], lw=0, alpha=0.9)
    ax.bar(xo, wcc(c, "clean", "within_rms"), wb * 0.9, facecolor="white", edgecolor=COL[c], lw=0.8)
lv = snr_axis(ax)
for v_ in sorted(set(lv)):
    idx_ = [i_ for i_, l_ in enumerate(lv) if l_ == v_]
    ax.text(np.mean(idx_), 1.01, f"{v_} dB SNR" if v_ == 0 else f"{v_} dB", ha="center", va="bottom", fontsize=FS_MIN,
            color="0.35", transform=ax.get_xaxis_transform())
ax.set_ylim(0, 5); ax.set_ylabel("Within-class RMS\ndistance"); panel(ax, "a", x=-0.07, y=1.12)
ax = fig.add_subplot(gp[1])
for i_, c in enumerate(CONDS):
    ax.bar(xs + (i_ - 1) * wb, wcc(c, "clean", "nearest_centroid"), wb * 0.9, color=COL[c], lw=0)
nn_ = wcc("CND_all", "clean", "nearest_consonant"); top_ = np.max([wcc(c, "clean", "nearest_centroid") for c in CONDS], 0)
for j_ in range(K):
    ax.text(xs[j_], top_[j_] + 0.08, f"→/{nn_[j_]}/", ha="center", va="bottom", fontsize=FS_MIN)
snr_axis(ax); ax.set_ylim(0, 4); ax.set_ylabel("Distance to nearest\nother centroid"); panel(ax, "b", x=-0.07, y=1.08)
ax = fig.add_subplot(gp[2])
for i_, c in enumerate(CONDS):
    xo = xs + (i_ - 1) * wb; a_, b_ = wcc(c, "clean", "separation"), wcc(c, "noisy", "separation")
    for xx, aa, bb in zip(xo, a_, b_):
        ax.plot([xx, xx], [aa, bb], color=COL[c], lw=0.6)
    ax.plot(xo, a_, ls="", marker="o", ms=3, mfc="white", mec=COL[c], mew=0.8)
    ax.plot(xo, b_, ls="", marker="o", ms=3, color=COL[c])
snr_axis(ax); ax.set_ylim(0, 1.2); ax.set_ylabel("Separation\n(nearest centroid / within)"); panel(ax, "c", x=-0.07, y=1.08)
ax = fig.add_subplot(gp[3])
T_ = TOPC.set_index(["who", "consonant"])
for i_, c in enumerate(CONDS):
    ax.bar(xs + (i_ - 1) * wb, [T_.loc[(c, cn), "accuracy"] for cn in ORDER_SNR], wb * 0.9, color=COL[c], lw=0)
ax.plot(xs, [T_.loc[("Human", cn), "accuracy"] for cn in ORDER_SNR], ls="", marker="_", ms=14, mew=1.6, color="k")
for j_, cn in enumerate(ORDER_SNR):
    m_, h_ = T_.loc[("CND_all", cn)], T_.loc[("Human", cn)]
    ax.text(xs[j_], 1.13, f"→/{m_.top_confusion}/ {100 * m_.top_confusion_rate:.0f}%", ha="center", va="bottom", fontsize=FS_MIN)
    ax.text(xs[j_], 1.27, f"→/{h_.top_confusion}/ {100 * h_.top_confusion_rate:.0f}%", ha="center", va="bottom", fontsize=FS_MIN,
            fontweight="bold" if h_.top_confusion != m_.top_confusion else "normal")
ax.text(-0.75, 1.13, "Model", ha="right", va="bottom", fontsize=FS_MIN)
ax.text(-0.75, 1.27, "Listeners", ha="right", va="bottom", fontsize=FS_MIN)
snr_axis(ax); ax.set_ylim(0, 1.42); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_ylabel("Proportion correct")
ax.set_xlabel("Presented consonant (grouped by test SNR)"); panel(ax, "d", x=-0.07, y=1.08)
fig.legend([Patch(facecolor=COL[c]) for c in CONDS] + [Patch(facecolor="white", edgecolor="0.3"), Patch(facecolor="0.4"),
            Line2D([], [], ls="", marker="_", ms=10, mew=1.6, color="k")],
           [f"{COND_LABEL[c]} (σ = {SIGMA[c]:g})" for c in CONDS] + ["no noise (a, c)", "with decision noise (a, c)", "listeners (d)"],
           loc="upper center", ncol=6, frameon=False, fontsize=FS_MIN, handlelength=1.2)
save(fig, "FigA12_within_class_distances_per_consonant")
plt.show()
TOPC.pivot(index="consonant", columns="who", values="top_confusion").loc[ORDER_SNR]
""")

# ==================================================================================================== supplementary
md("## Fig A1 — actual vs predicted for every classifier (accuracy-matched σ)")
code(r"""
fig, axs = plt.subplots(len(CLASSIFIERS), 3, figsize=(118 * MM, FIG_HMAX * MM), gridspec_kw=dict(wspace=0.1, hspace=0.12))
for i, clf in enumerate(CLASSIFIERS):
    for j, c in enumerate(CONDS):
        ax = axs[i, j]
        sc = scatter_panel(ax, clf, c, s=3)
        if i == 0:
            ax.set_title(COND_LABEL[c])
        if j == 0:
            ax.set_ylabel(f"{clf}\nactual accuracy")
        else:
            ax.set_yticklabels([])
        if i == len(CLASSIFIERS) - 1:
            ax.set_xlabel("Predicted accuracy")
        else:
            ax.set_xticklabels([])
fig.colorbar(sc, ax=axs, shrink=0.3, pad=0.02, aspect=25).set_label("PTA (dB HL)", fontsize=5.5)
save(fig, "FigA1_actual_vs_predicted_all_classifiers")
plt.show()
""")

md("""
## Figs A7 and A2a–e — agreement at every decision-noise level
Fig A7: accuracy, MAE, r and R²id against σ, one row per read-out. Figs A2a–e (one per read-out): rows = condition,
columns = decision-noise σ (σ = 0 = noise-free read-out); framed panel = accuracy-matched σ.
σ = 0, 0.25 and 1.0 have one seed (42); the others pool seeds 42/1/2.
""")
code(r"""
SIGMA_GRID = [0.0, 0.25, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 1.0]
SIGMAS = [s_ for s_ in SIGMA_GRID if available(ENCODER, s_)]
grid_rows, GRID = [], {}
for clf in CLASSIFIERS:
    for c in CONDS:
        for s_ in SIGMAS:
            C = model_cms(ENCODER, c, s_, clfs=None if clf == "Mean of 4" else [clf])
            m = pd.Series({u: acc(C[u]) for u in S}); GRID[(clf, c, s_)] = m; e = m - y
            grid_rows.append(dict(classifier=clf, condition=c, sigma=s_, n_seeds=len(available(ENCODER, s_)),
                                  model_acc=m.mean(), MAE=e.abs().mean(), RMSE=np.sqrt((e ** 2).mean()),
                                  r=stats.pearsonr(m, y)[0], R2_identity=r2(y.values, m.values)))
GRID_SUMMARY = pd.DataFrame(grid_rows)
GRID_SUMMARY.to_csv(os.path.join(OUT_TAB, "actual_vs_predicted_all_noise_levels.csv"), index=False)
print("noise levels:", SIGMAS)
GRID_SUMMARY.pivot_table(index=["classifier", "condition"], columns="sigma", values="MAE").round(3)
""")
code(r"""
# noise sweep summary: accuracy, MAE, r and R2id against sigma, one line per condition, one row per read-out
MET = [("model_acc", "Mean predicted accuracy", (0.2, 1.0)), ("MAE", "Mean absolute error", (0.08, 0.3)),
       ("r", "Pearson r", (0.35, 0.9)), ("R2_identity", "R² (identity line)", (-0.6, 0.75))]
fig, axs = plt.subplots(len(CLASSIFIERS), 4, figsize=(FIG_W * MM, 165 * MM), sharex=True,
                        gridspec_kw=dict(wspace=0.38, hspace=0.25, left=0.09, right=0.99, top=0.93, bottom=0.06))
for i_, clf in enumerate(CLASSIFIERS):
    for j_, (met, lab, yl) in enumerate(MET):
        ax = axs[i_, j_]
        for c_ in CONDS:
            g_ = GRID_SUMMARY[(GRID_SUMMARY.classifier == clf) & (GRID_SUMMARY.condition == c_)].sort_values("sigma")
            ax.plot(g_.sigma, g_[met], color=COL[c_], lw=0.9, marker="o", ms=1.8, label=COND_LABEL[c_])
            m_ = g_[np.isclose(g_.sigma, SIGMA[c_])]
            ax.plot(m_.sigma, m_[met], ls="", marker="o", ms=4.2, mfc="white", mec=COL[c_], mew=0.9, zorder=4)
        if met == "model_acc":
            ax.axhline(y.mean(), color=HUMAN_COL, lw=0.7, ls="--")
            if i_ == 0:
                ax.text(0.02, y.mean() - 0.04, "human mean", color="0.2", fontsize=FS_MIN, va="top")
        ax.set_ylim(*yl); ax.set_xlim(-0.03, 1.03)
        ax.tick_params(labelsize=FS_MIN)
        if i_ == 0:
            ax.set_title(lab, fontsize=FS)
        if i_ == len(CLASSIFIERS) - 1:
            ax.set_xlabel("Decision noise σ", fontsize=FS_MIN + 0.5)
        if j_ == 0:
            ax.set_ylabel(CLF_SHORT[clf].replace("\n", " "), fontsize=FS_MIN + 0.5)
        panel(ax, "abcdefghijklmnopqrstuvwxyz"[4 * i_ + j_], x=-0.3, y=1.05)
hand = [Line2D([], [], color=COL[c_], lw=0.9, marker="o", ms=1.8) for c_ in CONDS] + \
       [Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec="0.3", mew=0.9),
        Line2D([], [], color=HUMAN_COL, lw=0.7, ls="--")]
fig.legend(hand, [COND_LABEL[c_] for c_ in CONDS] + ["accuracy-matched σ", "human mean accuracy"], fontsize=FS_MIN,
           loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, handlelength=1.4)
save(fig, "FigA7_noise_sweep_summary")
plt.show()
""")
code(r"""
pta_s = I.pta.reindex(S).sort_values()
NCOL = 6
BLOCKS = [SIGMAS[:NCOL], SIGMAS[NCOL:]]
for clf in CLASSIFIERS:
    fig, axs = plt.subplots(7, NCOL, figsize=(FIG_W * MM, FIG_HMAX * MM),      # row 3 = spacer between the two blocks
                            gridspec_kw=dict(wspace=0.12, hspace=0.25, left=0.09, right=0.88, top=0.93, bottom=0.05,
                                             height_ratios=[1, 1, 1, 0.3, 1, 1, 1]))
    for ax in axs[3]:
        ax.axis("off")
    for bi, sigs in enumerate(BLOCKS):
        for i, c in enumerate(CONDS):
            for j in range(NCOL):
                ax = axs[4 * bi + i, j]
                if j >= len(sigs):
                    ax.axis("off"); continue
                s_ = sigs[j]; m = GRID[(clf, c, s_)]
                ax.plot((0, 1.02), (0, 1.02), color="0.6", lw=0.5, ls="--", zorder=1)
                sc = ax.scatter(m[pta_s.index], y[pta_s.index], s=1.6, c=pta_s.values, cmap=PTA_CMAP, norm=PTA_NORM,
                                lw=0, zorder=2)
                rr = GRID_SUMMARY[(GRID_SUMMARY.classifier == clf) & (GRID_SUMMARY.condition == c)
                                  & (GRID_SUMMARY.sigma == s_)].iloc[0]
                ax.text(0.97, 0.03, f"MAE {rr.MAE:.3f}\nr {rr.r:.2f}\nacc {rr.model_acc:.2f}", transform=ax.transAxes,
                        va="bottom", ha="right", fontsize=FS_MIN, linespacing=1.05, zorder=5,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.4))
                ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
                ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["", "0.5", "1"])
                ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
                ax.tick_params(labelsize=FS_MIN, length=1.5, pad=1)
                if np.isclose(s_, SIGMA[c]):                 # accuracy-matched sigma used in the paper
                    for sp in ax.spines.values():
                        sp.set_visible(True); sp.set_color(COL[c]); sp.set_linewidth(1.2)
                if i == 0:
                    ax.set_title(("no noise" if s_ == 0 else f"σ = {s_:g}") + ("" if rr.n_seeds == 3 else " (1 seed)"),
                                 fontsize=FS_MIN + 0.5, pad=2)
                if j == 0:
                    ax.set_ylabel(f"{COND_SHORT[c]}\nactual", fontsize=FS_MIN + 0.5, labelpad=1)
                else:
                    ax.set_yticklabels([])
                if i == 2:
                    ax.set_xlabel("predicted", fontsize=FS_MIN, labelpad=1)
                else:
                    ax.set_xticklabels([])
    cax = fig.add_axes([0.9, 0.35, 0.012, 0.3])
    fig.colorbar(sc, cax=cax).set_label("PTA (dB HL)", fontsize=FS_MIN + 0.5)
    cax.tick_params(labelsize=FS_MIN)
    fig.suptitle(f"{clf}: actual vs predicted accuracy at every decision-noise level "
                 f"(framed = accuracy-matched σ)", fontsize=FS_MAX, y=0.985)
    letter_ = {'Random Forest': 'a', 'XGBoost': 'b', 'SVM': 'c', 'Logistic Regression': 'd', 'Mean of 4': 'e'}[clf]
    fig.text(0.01, 0.985, letter_, fontsize=8, fontweight="bold", ha="left", va="center")     # panel letter of Fig A2
    save(fig, f"FigA2{letter_}_noise_grid_{clf.replace(' ', '_')}")
    plt.show()
""")

md("""
### Notes
* Figs 1b–d, 2, 3 and A3–A10 use the best read-out (`BEST`, the lowest CND-all MAE: random forest); set `BEST_OVERRIDE`
  to change it.
* Listener-level differences are `b − a`; `frac_b_lower` = share of listeners for whom the later condition is lower.
* Figures: `figures/` at the repository root, each as `.pdf`, `.svg` and `.png` (1000 dpi), formatted to the Nature figure
  specifications (Helvetica, text 5–7 pt, panel labels 8 pt bold, 183 mm wide, ≤ 170 mm high, no colored text).
* Tables: `results/tables/*.csv`.
""")



nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print("wrote", OUT)
