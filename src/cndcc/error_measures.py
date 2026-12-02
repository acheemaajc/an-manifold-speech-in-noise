"""Error-pattern measures, phonetic features and paired tests used for Fig 2 (notebooks/03_paper_figures.ipynb).

All matrices are 10 x 10 counts or probabilities (rows = presented consonant, columns = response, "other" dropped).
"Error pattern" = the 90 off-diagonal cells of the row-normalized matrix, renormalized to sum to 1.
"""

import numpy as np
from scipy import stats
from scipy.optimize import linprog

from .analysis import CONS, K, OFF, holm, rown

# ------------------------------------------------------------------------------------------------ phonetic features
FEATURES = {
    "voicing": dict(b=1, d=1, g=1, n=1, v=1, z=1, k=0, s=0, sh=0, t=0),                 # voiced / voiceless
    "manner": dict(b=0, d=0, g=0, k=0, t=0, n=1, s=2, sh=2, v=2, z=2),                  # stop / nasal / fricative
    "place": dict(b=0, v=0, d=1, n=1, s=1, t=1, z=1, sh=2, g=3, k=3),                   # labial / alveolar / post-alv. / velar
}
FEAT_NAMES = ["voicing", "manner", "place"]
FV = np.array([[FEATURES[f][c] for f in FEAT_NAMES] for c in CONS])                     # (10, 3)
FEAT_DIST = (FV[:, None, :] != FV[None, :, :]).sum(-1)                                   # 0-3 differing features
ERR_TYPES = ["V", "M", "P", "VM", "VP", "MP", "VMP"]                                    # which features differ


def error_type(i, j):
    d = FV[i] != FV[j]
    return "".join(n for n, x in zip("VMP", d) if x)


ETYPE = np.array([[ERR_TYPES.index(error_type(i, j)) if i != j else -1 for j in range(K)] for i in range(K)])


# ------------------------------------------------------------------------------------------------ helpers
def err_dist(cm):
    """90-cell error distribution (row-normalized, off-diagonal, renormalized); None if no errors."""
    p = rown(np.asarray(cm, float))[OFF]
    return p / p.sum() if p.sum() > 0 else None


def cond_err(P, lam=0.0):
    """Per-row error distribution P(response | stimulus, error) as a 10 x 10 matrix with zero diagonal.
    Rows without errors become uniform over the 9 errors; lam mixes every row with uniform (smoothing)."""
    P = rown(np.asarray(P, float)).copy()
    np.fill_diagonal(P, 0)
    s = P.sum(1, keepdims=True)
    Q = np.where(s > 0, P / np.where(s == 0, 1, s), (1 - np.eye(K)) / (K - 1))
    Q = (1 - lam) * Q + lam * (1 - np.eye(K)) / (K - 1)
    np.fill_diagonal(Q, 0)
    return Q


def _js(p, q):
    m = 0.5 * (p + q)
    f = lambda a: np.sum(a[a > 0] * np.log2(a[a > 0] / m[a > 0]))
    return 0.5 * f(p) + 0.5 * f(q)


# ------------------------------------------------------------------------------------------------ 1. distances
def distances(H, M, kl_eps=1e-3):
    p, q = err_dist(H), err_dist(M)
    if p is None or q is None:
        return dict(JS=np.nan, TV=np.nan, Hellinger=np.nan, KL=np.nan)
    qs = (q + kl_eps) / (q + kl_eps).sum()                       # smoothing: KL(human || model) is infinite at zeros
    return dict(JS=_js(p, q), TV=0.5 * np.abs(p - q).sum(),
                Hellinger=np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)),
                KL=float(np.sum(p[p > 0] * np.log2(p[p > 0] / qs[p > 0]))))


def emd_rows(H, M):
    """Earth mover's distance between the human and predicted error responses of each presented consonant, with the
    number of differing phonetic features as ground distance (0-3), averaged over rows weighted by the human errors.
    A /d/->/g/ error predicted as /d/->/b/ (both place errors) costs less than one predicted as /d/->/s/."""
    H = np.asarray(H, float)
    Qm = cond_err(M)
    tot, wsum = 0.0, 0.0
    for i in range(K):
        e = H[i].copy(); e[i] = 0
        if e.sum() == 0:
            continue
        idx = [j for j in range(K) if j != i]
        a, b = e[idx] / e.sum(), Qm[i, idx]
        C = FEAT_DIST[np.ix_(idx, idx)].astype(float).ravel()
        n = len(idx)
        A_eq = np.vstack([np.kron(np.eye(n), np.ones(n)), np.kron(np.ones(n), np.eye(n))])
        r = linprog(C, A_eq=A_eq, b_eq=np.r_[a, b], bounds=(0, None), method="highs")
        tot += e.sum() * r.fun
        wsum += e.sum()
    return tot / wsum if wsum > 0 else np.nan


# ------------------------------------------------------------------------------------------------ 2. correlation / rank
def rank_overlap(h_counts, m_scores, k=5, p=0.9):
    """Top-k overlap (share of the listener's k most frequent confusions, ties at the boundary included, that are among
    the model's k most frequent) and rank-biased overlap (RBO, persistence p) of the two rankings."""
    h, m = np.asarray(h_counts, float), np.asarray(m_scores, float)
    nz = np.flatnonzero(h > 0)
    if len(nz) == 0:
        return np.nan, np.nan
    kk = min(k, len(nz))
    thr = np.sort(h[nz])[::-1][kk - 1]
    top_h = set(np.flatnonzero(h >= thr))
    top_m = set(np.argsort(-m, kind="stable")[:k])
    topk = len(top_h & top_m) / len(top_h)
    rh = list(nz[np.argsort(-h[nz], kind="stable")])
    rm = list(np.argsort(-m, kind="stable"))
    D = len(rh)
    rbo = (1 - p) * sum(p ** (d - 1) * len(set(rh[:d]) & set(rm[:d])) / d for d in range(1, D + 1)) / (1 - p ** D)
    return topk, rbo


def correlations(H, M, k=5):
    p, q = err_dist(H), err_dist(M)
    if p is None or q is None:
        return dict(r=np.nan, rho=np.nan, tau=np.nan, cosine=np.nan, topk=np.nan, RBO=np.nan)
    ok = p.std() > 0 and q.std() > 0
    tk, rbo = rank_overlap(np.asarray(H, float)[OFF], q, k=k)
    return dict(r=np.corrcoef(p, q)[0, 1] if ok else np.nan, rho=stats.spearmanr(p, q)[0] if ok else np.nan,
                tau=stats.kendalltau(p, q)[0] if ok else np.nan,
                cosine=float(p @ q / (np.linalg.norm(p) * np.linalg.norm(q))), topk=tk, RBO=rbo)


# ------------------------------------------------------------------------------------------------ 3. likelihood
def loglik(H, P, lam=0.01):
    """Mean log2-likelihood of the listener's responses under the predictor, scored on the raw counts.
    err: per error trial, P(response | stimulus, error) (9 options); all: per trial, P(response | stimulus) (10 options).
    The predictor is mixed with lam x uniform so no response has zero probability. Uniform guessing: -3.17 / -3.32 bits."""
    H = np.asarray(H, float)
    E = H * (1 - np.eye(K))
    Q = cond_err(P, lam)
    Pa = (1 - lam) * rown(np.asarray(P, float)) + lam / K
    ll_err = np.sum(E[E > 0] * np.log2(Q[E > 0])) / E.sum() if E.sum() > 0 else np.nan
    ll_all = np.sum(H[H > 0] * np.log2(Pa[H > 0])) / H.sum()
    return dict(LL_err=ll_err, LL_all=ll_all, LLgain_err=ll_err - np.log2(1 / (K - 1)), LLgain_all=ll_all - np.log2(1 / K))


def g_test(H, P, lam=0.01, n_sim=2000, rng=None):
    """Goodness of fit of the listener's error counts to the predicted error probabilities (per-row multinomials with the
    listener's own error totals); Monte-Carlo p from n_sim simulated listeners. Returns (G per error, p)."""
    rng = rng or np.random.default_rng(0)
    H = np.asarray(H, float)
    Q = cond_err(P, lam)
    e = H.sum(1) - np.diag(H)
    rows = np.flatnonzero(e > 0)
    if len(rows) == 0:
        return np.nan, np.nan

    def G(O):
        Ex = e[rows, None] * Q[rows]
        m = O > 0
        return 2 * np.sum(O[m] * np.log(O[m] / Ex[m]))

    O = H[rows].copy(); O[np.arange(len(rows)), rows] = 0
    g0 = G(O)
    sims = np.zeros(n_sim)
    for t in range(n_sim):
        Os = np.stack([rng.multinomial(int(e[i]), Q[i]) for i in rows]).astype(float)
        sims[t] = G(Os)
    return g0 / e.sum(), (np.sum(sims >= g0) + 1) / (n_sim + 1)


# ------------------------------------------------------------------------------------------------ 4. phonetic features
def info_transfer(P, feature):
    """Relative transmitted information of one feature (Miller & Nicely 1955): T(stimulus; response) / H(stimulus) for
    the feature-collapsed matrix, every consonant weighted 1/10 (row-normalized input)."""
    P = rown(np.asarray(P, float)) / K
    lab = np.array([FEATURES[feature][c] for c in CONS])
    cats = np.unique(lab)
    J = np.array([[P[np.ix_(lab == a, lab == b)].sum() for b in cats] for a in cats])
    px, py = J.sum(1), J.sum(0)
    m = J > 0
    T = np.sum(J[m] * np.log2(J[m] / np.outer(px, py)[m]))
    return T / -np.sum(px[px > 0] * np.log2(px[px > 0]))


def error_type_profile(P):
    """Share of the (row-normalized) error mass in each error type: which of voicing / manner / place differ."""
    P = rown(np.asarray(P, float))
    out = np.array([P[ETYPE == t].sum() for t in range(len(ERR_TYPES))])
    return out / out.sum() if out.sum() > 0 else np.full(len(ERR_TYPES), np.nan)


# ------------------------------------------------------------------------------------------------ 5. structure
def similarity(P):
    """Symmetrised confusability of every consonant pair, (P_ij + P_ji) / 2 of the row-normalized matrix (45 pairs)."""
    P = rown(np.asarray(P, float))
    S = 0.5 * (P + P.T)
    return S[np.triu_indices(K, 1)]


def rsa_rho(H, M):
    a, b = similarity(H), similarity(M)
    return stats.spearmanr(a, b)[0] if a.std() > 0 and b.std() > 0 else np.nan


def mantel(Pa, Pb, n_perm=10000, seed=0):
    """Spearman correlation of the pair similarities with a consonant-label permutation null."""
    rng = np.random.default_rng(seed)
    a = 0.5 * (rown(Pa) + rown(Pa).T)
    b = 0.5 * (rown(Pb) + rown(Pb).T)
    iu = np.triu_indices(K, 1)
    r0 = stats.spearmanr(a[iu], b[iu])[0]
    null = np.empty(n_perm)
    for t in range(n_perm):
        pm = rng.permutation(K)
        null[t] = stats.spearmanr(a[iu], b[np.ix_(pm, pm)][iu])[0]
    return r0, (np.sum(null >= r0) + 1) / (n_perm + 1)


def shepard_distance(P, eps=1e-3):
    """Shepard (1957) distance -ln[(P_ij + P_ji) / (P_ii + P_jj)] of the row-normalized matrix."""
    P = rown(np.asarray(P, float))
    d = np.diag(P)
    s = (P + P.T) / (d[:, None] + d[None, :])
    D = -np.log(np.clip(s, eps, None))
    np.fill_diagonal(D, 0)
    return D


def classical_mds(D, n=2):
    J = np.eye(len(D)) - 1 / len(D)
    B = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh(B)
    o = np.argsort(w)[::-1][:n]
    return V[:, o] * np.sqrt(np.clip(w[o], 0, None))


# ------------------------------------------------------------------------------------------------ 6. trial-matched
def sample_counts(P, n_per_row, rng):
    P = rown(np.asarray(P, float))
    return np.stack([rng.multinomial(n_per_row, P[i]) for i in range(K)]).astype(float)


def js_err(A, B):
    p, q = err_dist(A), err_dist(B)
    return _js(p, q) if p is not None and q is not None else np.nan


def sampled_js(P, target, n_per_row, reps, rng):
    """Mean error-pattern JS between `target` counts and predictions sampled with the human trial count."""
    v = [js_err(target, sample_counts(P, n_per_row, rng)) for _ in range(reps)]
    return float(np.nanmean(v)) if np.any(np.isfinite(v)) else np.nan


# ------------------------------------------------------------------------------------------------ statistics
def boot_test(d, n_boot=10000, seed=1):
    d = np.asarray(d, float)
    m = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(1)
    tail = min(np.sum(m <= 0), np.sum(m >= 0))
    return np.percentile(m, 2.5), np.percentile(m, 97.5), min(1.0, 2 * (tail + 1) / (n_boot + 1))


def condition_tests(wide, conds, pairs, n_boot=10000):
    """Friedman across conds + per pair Wilcoxon signed-rank, listener-bootstrap and sign-flip permutation test of the
    mean paired difference, Holm over the pairs. wide: listeners x conds."""
    import pandas as pd
    w = wide[conds].dropna()
    fr = stats.friedmanchisquare(*[w[c] for c in conds])
    out = []
    rng = np.random.default_rng(5)
    for a, b in pairs:
        d = (w[b] - w[a]).values
        lo, hi, pb = boot_test(d, n_boot)
        # within-listener permutation = random sign flip of each listener's paired difference
        null = (rng.choice([-1.0, 1.0], (n_boot, len(d))) * d).mean(1)
        psf = (np.sum(np.abs(null) >= abs(d.mean()) - 1e-15) + 1) / (n_boot + 1)
        out.append(dict(a=a, b=b, n=len(w), mean_diff=d.mean(), boot_ci_lo=lo, boot_ci_hi=hi, p_boot=pb, p_signflip=psf,
                        p_wilcoxon=stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0, friedman_p=fr.pvalue))
    T = pd.DataFrame(out)
    T["p_boot_holm"], T["p_wilcoxon_holm"] = holm(T.p_boot.values), holm(T.p_wilcoxon.values)
    T["p_signflip_holm"] = holm(T.p_signflip.values)
    return T


def boot_means(wide, cols, n_boot=10000, seed=21):
    """Mean of each column over listeners with 95% listener-bootstrap percentile CIs (same resamples for all columns)."""
    w = wide[cols].dropna()
    V = w.values[np.random.default_rng(seed).integers(0, len(w), (n_boot, len(w)))].mean(1)
    return {c: (w[c].mean(), *np.percentile(V[:, i], [2.5, 97.5])) for i, c in enumerate(cols)}, len(w)
