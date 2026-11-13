"""Spectral analysis of extended logit matrices, following Golowich et al. (2025, Sec. 3 / App. A.1)."""
import numpy as np


def singular_values(M):
    return np.linalg.svd(M.astype(np.float64), compute_uv=False)


def normalized_sv(M):
    """Singular values divided by sqrt(#entries), as in the paper's plots."""
    return singular_values(M) / np.sqrt(M.size)


def fit_power_law(s):
    """Fit log s_i = c - alpha * log(i/n) + beta * log((n-i)/n), i in [2, n-1], weights 1/i.

    The largest singular value is excluded and the second covariate absorbs the drop-off at the tail.
    Returns (alpha, beta, c).
    """
    # For weighted least squares, multiply both the design matrix and target by the square root of the weights.
    n = len(s)
    i = np.arange(2, n)
    y = np.log(s[1:n - 1])
    X = np.stack([np.ones_like(y), np.log(i / n), np.log((n - i) / n)], 1)
    w = np.sqrt(1.0 / i)
    coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    return -coef[1], coef[2], coef[0]

def fixed_fit_power_law(s):
    """Fit log s_i = c - alpha * log(i/n) + beta * log((n-i)/n), i in [1, n-1], weights 1/i.

    The largest singular value is excluded and the second covariate absorbs the drop-off at the tail.
    Returns (alpha, beta, c).
    """
    # For weighted least squares, multiply both the design matrix and target by the square root of the weights.
    n = len(s)
    i = np.arange(1, n)
    y = np.log(s[1:])
    X = np.stack([np.ones_like(y), np.log(i / n), np.log((n - i) / n)], 1)
    w = np.sqrt(1.0 / i)
    coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    return -coef[1], coef[2], coef[0]


def downsized(M, n_fut, k, factor):
    """Submatrix with the first |H|/sqrt(factor) histories and |F|/sqrt(factor) futures."""
    nH = int(round(M.shape[0] / np.sqrt(factor)))
    nF = int(round(n_fut / np.sqrt(factor)))
    return M[:nH, :nF * k]


def effective_rank(s):
    """Roy & Vetterli (2007): exp of the entropy of the normalized singular values."""
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def energy_rank(s, frac):
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(e, frac) + 1)


def low_rank_errors(M, k, ranks):
    """Average KL (Def. 3.1, restricted to the k selected tokens) and relative Frobenius error
    of the best rank-r approximation, for each r in ranks."""
    # Compute the SVD once and use its first r components for each rank-r approximation.
    U, s, Vt = np.linalg.svd(M.astype(np.float64), full_matrices=False)
    nH = M.shape[0]
    # For KL, normalize probabilities over the selected k tokens for each future.
    P = _log_softmax(M.reshape(nH, -1, k))
    norm = np.linalg.norm(M)
    out = []
    for r in ranks:
        if r > len(s):
            break
        A = (U[:, :r] * s[:r]) @ Vt[:r]
        Q = _log_softmax(A.reshape(nH, -1, k))
        kl = float((np.exp(P) * (P - Q)).sum(-1).mean())
        out.append(dict(rank=r, kl=kl, rel_fro=float(np.linalg.norm(M - A) / norm)))
    return out


def _log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def summarize(M, n_fut, k, ranks=(1, 2, 5, 10, 20, 50, 100, 200)):
    s = normalized_sv(M)
    alpha, beta, _ = fit_power_law(s)
    # Subtract the history mean of each column to remove the history-independent component.
    Mc = M - M.mean(0, keepdims=True)  # remove the history-independent component
    sc = normalized_sv(Mc)
    alpha_c, _, _ = fit_power_law(sc)
    out = dict(
        shape=list(M.shape), alpha=alpha, beta=beta, alpha_centered=alpha_c,
        sigma1_share=float(s[0] ** 2 / np.sum(s ** 2)),
        eff_rank=effective_rank(s), eff_rank_centered=effective_rank(sc),
        rank90=energy_rank(s, 0.9), rank99=energy_rank(s, 0.99),
        rank90_centered=energy_rank(sc, 0.9), rank99_centered=energy_rank(sc, 0.99),
        sv=s.tolist(), sv_centered=sc.tolist(),
        errors=low_rank_errors(M, k, ranks),
        downsized={},
    )
    for f in (2, 4, 8):
        sub = downsized(M, n_fut, k, f)
        out["downsized"][str(f)] = dict(shape=list(sub.shape), alpha=fit_power_law(normalized_sv(sub))[0])
    return out


def subsample_stats(M, n_hist, n_fut, k, reps=20, seed=0):
    """Refit on random |H|/sqrt(2) x |F|/sqrt(2) submatrices (half the entries) to gauge sampling spread.
    Returns a list of dicts with alpha, alpha_centered and eff_rank_centered per replicate."""
    # Select each future together with all of its k columns.
    M = M.reshape(n_hist, n_fut, k)
    m = int(round(n_hist / np.sqrt(2)))
    mf = int(round(n_fut / np.sqrt(2)))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        hi = rng.choice(n_hist, m, replace=False)
        fi = rng.choice(n_fut, mf, replace=False)
        S = M[hi][:, fi].reshape(m, -1)
        sc = normalized_sv(S - S.mean(0))
        out.append(dict(alpha=fit_power_law(normalized_sv(S))[0], alpha_centered=fit_power_law(sc)[0],
                        eff_rank_centered=effective_rank(sc)))
    return out
