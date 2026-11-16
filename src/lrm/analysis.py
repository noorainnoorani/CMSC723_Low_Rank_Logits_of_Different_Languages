"""Spectral analysis of extended logit matrices, following Golowich et al. (2025, Sec. 3 / App. A.1)."""
import numpy as np


def singular_values(M):
    return np.linalg.svd(M.astype(np.float64), compute_uv=False)


def normalized_sv(M):
    """Singular values divided by sqrt(#entries), as in the paper's plots."""
    return singular_values(M) / np.sqrt(M.size)


def _wls_power_law(y, i, n):
    """Weighted least squares of y on (1, log(i/n), log((n-i)/n)) with weight 1/i. Returns (alpha, beta, c)."""
    # For weighted least squares, multiply both the design matrix and target by the square root of the weights.
    X = np.stack([np.ones_like(y), np.log(i / n), np.log((n - i) / n)], 1)
    w = np.sqrt(1.0 / i)
    coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    return -coef[1], coef[2], coef[0]


ZERO_RTOL = 1e-10  # singular values below this fraction of sigma_1 are exact zeros (rank deficiency)


def nonzero_sv(s):
    """Singular values above ZERO_RTOL * sigma_1; duplicate histories leave exact zeros (rank < n)."""
    s = np.asarray(s, dtype=np.float64)
    return s[s > ZERO_RTOL * s[0]]


def fit_power_law(s):
    """Paper fit (Golowich et al. 2025, App. A.1.1, p. 20).

    Drop the largest singular value and renumber the rest sigma_1..sigma_{n-1}; regress log sigma_i on
    (1, log(i/n), log((n-i)/n)) for i in [n-1] with weight 1/i. The smallest nonzero singular value is kept.
    Exact zeros are removed first, so n is the rank. Returns (alpha, beta, c).
    """
    s = nonzero_sv(s)
    n = len(s)
    i = np.arange(1, n)
    return _wls_power_law(np.log(s[1:]), i, n)


# Name used by Max's fix (2026-11-13); identical to fit_power_law.
fixed_fit_power_law = fit_power_law


def fit_power_law_centered(sc):
    """fit_power_law for a history-centered matrix. Centering removes one dimension, so the last singular
    value is zero up to round-off (up to ~1e-3 of its neighbour, above ZERO_RTOL); it is dropped and the fit
    uses the remaining n-1 values (rank n-1)."""
    return fit_power_law(np.asarray(sc)[:-1])


def fit_line(s, centered=False):
    """Fitted curve of fit_power_law (fit_power_law_centered) at the original 1-based ranks 2..rank.
    Returns (ranks, values)."""
    s = np.asarray(s, dtype=np.float64)
    alpha, beta, c = (fit_power_law_centered if centered else fit_power_law)(s)
    n = len(nonzero_sv(s[:-1] if centered else s))
    i = np.arange(1, n)
    return i + 1, np.exp(c - alpha * np.log(i / n) + beta * np.log((n - i) / n))


def legacy_fit_power_law(s):
    """Pre-2026-11-13 fit, kept only for before/after comparisons: keeps the original numbering
    (largest = rank 1), fits ranks i in [2, n-1] (largest and smallest excluded), weights 1/i."""
    n = len(s)
    i = np.arange(2, n)
    return _wls_power_law(np.log(s[1:n - 1]), i, n)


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
    alpha_c, _, _ = fit_power_law_centered(sc)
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
        s_sub = normalized_sv(sub)  # spectra are kept so a fit change needs no new SVD
        out["downsized"][str(f)] = dict(shape=list(sub.shape), alpha=fit_power_law(s_sub)[0], sv=s_sub.tolist())
    return out


def save_subsample_sv(path, stats):
    """Store the replicate spectra of subsample_stats(..., return_sv=True) as one .npz per run."""
    np.savez_compressed(path, sv=np.stack([s["sv"] for s in stats]), sv_centered=np.stack([s["sv_centered"] for s in stats]))


def subsample_stats(M, n_hist, n_fut, k, reps=20, seed=0, return_sv=False):
    """Refit on random |H|/sqrt(2) x |F|/sqrt(2) submatrices (half the entries) to gauge sampling spread.
    Returns a list of dicts with alpha, alpha_centered and eff_rank_centered per replicate
    (plus the spectra sv / sv_centered with return_sv=True)."""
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
        s = normalized_sv(S)
        out.append(dict(alpha=fit_power_law(s)[0], alpha_centered=fit_power_law_centered(sc)[0],
                        eff_rank_centered=effective_rank(sc), **(dict(sv=s, sv_centered=sc) if return_sv else {})))
    return out
