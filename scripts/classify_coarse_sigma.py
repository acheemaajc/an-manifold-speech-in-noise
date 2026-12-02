"""Per-listener confusion matrices of the coarse-sigma networks (notebook 01) with the decision-noise read-out.

Writes results/autoencoders_coarse_sigma/confusions/per_listener_cms.pkl, used by notebooks/03_paper_figures.ipynb for
sigma = 0 (noise-free read-out), 0.25, 0.5 and 1.0. The fine-sigma networks are classified inside notebook 02
(results/autoencoders_fine_sigma/classification/seed*_sigma*.pkl).

Read-out (identical to notebooks 01 and 02): every training token's clean 16-d code is copied N_TRAIN_DRAWS times with
independent Gaussian noise (SD sigma), the copies are standardized and the four classifiers are trained on the true
consonant labels of the training listeners; every held-out token gets fresh noise draws. SINGLE = one fit with 20 draws
per held-out token (counts divided by 20); BOOT = 10 fits on listener-bootstrap resamples of the training listeners,
2 draws per held-out token each (counts summed; used for all analyses).

Usage:  python scripts/classify_coarse_sigma.py            (about 5 min on 8 cores)
"""
import glob
import os
import pickle
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import torch  # noqa: F401,E402  -- import before sklearn/xgboost (avoids an OpenMP clash on some macOS set-ups)
from joblib import Parallel, delayed  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.preprocessing import LabelEncoder, StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from cndcc import ae50, paths  # noqa: E402

warnings.filterwarnings("ignore")
OUT = paths.AE_COARSE
CONDITIONS = ["NO_CND", "CND_LS_MS", "CND_all"]
K = 10
CLASSIFIERS = ["XGBoost", "Random Forest", "SVM", "Logistic Regression"]
LABELS = ae50.LABELS
N_TRAIN_DRAWS, N_TEST_DRAWS_SINGLE, N_TEST_DRAWS_BOOT, N_FIT_BOOT = 5, 20, 2, 10
CONFIGS = [(0.0, "clean"), (0.25, "noisy"), (0.5, "noisy"), (1.0, "noisy")]


def make_clf(name, seed):
    if name == "Logistic Regression":
        return LogisticRegression(solver="lbfgs", max_iter=1000, random_state=seed, C=1.0)
    if name == "Random Forest":
        return RandomForestClassifier(n_jobs=1, random_state=seed, n_estimators=50, max_features="sqrt")
    if name == "SVM":
        return SVC(kernel="rbf", random_state=seed, C=1.0, gamma="scale")
    return XGBClassifier(subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=1, verbosity=0,
                         objective="multi:softmax", num_class=K, n_estimators=150, learning_rate=0.05, max_depth=6)


def fit_fold(sigma, readout, clf_name, cond, fold):
    f = glob.glob(os.path.join(OUT, f"sigma{sigma:g}", cond, "MR", "latents", f"*_fold{fold}.npz"))
    assert len(f) == 1, f
    d = np.load(f[0])
    le = LabelEncoder().fit(LABELS)
    Xtr, ytr, str_ = d["latent_train"].astype(float), le.transform(d["label_train"]), d["subject_train"]
    Xva, yva, sva = d["latent_val"].astype(float), le.transform(d["label_val"]), d["subject_val"]
    noisy = readout == "noisy" and sigma > 0
    held = sorted(set(sva))
    single, boot = {}, {s: np.zeros((K, K)) for s in held}
    rng = np.random.default_rng(1000 * CONDITIONS.index(cond) + 100 * fold)
    nrng = np.random.default_rng(7 + 1000 * CONDITIONS.index(cond) + 100 * fold + int(100 * sigma))
    pool = np.unique(str_)
    rows = {p: np.flatnonzero(str_ == p) for p in pool}
    for b in range(N_FIT_BOOT + 1):
        idx = np.arange(len(ytr)) if b == 0 else np.concatenate([rows[p] for p in rng.choice(pool, len(pool), replace=True)])
        if noisy:
            Xb = np.repeat(Xtr[idx], N_TRAIN_DRAWS, 0)
            Xb = Xb + sigma * nrng.standard_normal(Xb.shape)
            yb = np.repeat(ytr[idx], N_TRAIN_DRAWS)
            nd = N_TEST_DRAWS_SINGLE if b == 0 else N_TEST_DRAWS_BOOT
            Xt = np.repeat(Xva, nd, 0)
            Xt = Xt + sigma * nrng.standard_normal(Xt.shape)
            yt, st = np.repeat(yva, nd), np.repeat(sva, nd)
        else:
            Xb, yb, Xt, yt, st, nd = Xtr[idx], ytr[idx], Xva, yva, sva, 1
        sc = StandardScaler().fit(Xb)
        pred = make_clf(clf_name, 42 + b).fit(sc.transform(Xb), yb).predict(sc.transform(Xt))
        for s in held:
            cm = confusion_matrix(yt[st == s], pred[st == s], labels=range(K)).astype(float)
            if b == 0:
                single[s] = cm / nd
            else:
                boot[s] += cm
    return single, boot


if __name__ == "__main__":
    jobs = [(s, ro, c, cond, k) for s, ro in CONFIGS for c in CLASSIFIERS for cond in CONDITIONS for k in range(1, 6)]
    out = Parallel(n_jobs=-1)(delayed(fit_fold)(*j) for j in jobs)
    SINGLE, BOOT = {}, {}
    for (s, ro, c, cond, k), (a, b) in zip(jobs, out):
        SINGLE.setdefault((s, ro, c, cond), {}).update(a)
        BOOT.setdefault((s, ro, c, cond), {}).update(b)
    os.makedirs(os.path.join(OUT, "confusions"), exist_ok=True)
    pickle.dump(dict(SINGLE=SINGLE, BOOT=BOOT, CONFIGS=CONFIGS),
                open(os.path.join(OUT, "confusions", "per_listener_cms.pkl"), "wb"))
    print("saved", len(SINGLE), "configurations")
