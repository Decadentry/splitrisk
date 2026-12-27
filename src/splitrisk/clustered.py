"""Discrimination and regression with teeth clustered in children."""

from __future__ import annotations

import warnings

import numpy as np
from scipy import stats


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney; ties count 1/2). For a binary outcome this equals the C-index."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(score, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cluster_bootstrap_auroc(y: np.ndarray, score: np.ndarray, cluster: np.ndarray, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """AUROC with a percentile CI from resampling whole clusters (children), and the naive CI from resampling teeth."""
    y = np.asarray(y)
    s = np.asarray(score, float)
    c = np.asarray(cluster)
    if n_boot < 2:
        raise ValueError("n_boot must be >= 2")
    if len(np.unique(y)) < 2:
        raise ValueError("the outcome needs both events and non-events for AUROC")
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(c, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(ids))]
    est = auroc(y, s)
    clus, naive = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        idx = np.concatenate([members[k] for k in pick])
        clus.append(auroc(y[idx], s[idx]))
        idx2 = rng.integers(0, len(y), len(y))
        naive.append(auroc(y[idx2], s[idx2]))
    a = (1 - level) / 2
    clus = np.array([v for v in clus if np.isfinite(v)])
    naive = np.array([v for v in naive if np.isfinite(v)])
    if len(clus) < 2 or len(naive) < 2:
        raise ValueError("too few bootstrap samples contained both outcome classes")
    return {
        "auroc": est,
        "cluster_ci": [float(np.quantile(clus, a)), float(np.quantile(clus, 1 - a))],
        "naive_ci": [float(np.quantile(naive, a)), float(np.quantile(naive, 1 - a))],
        "cluster_se": float(clus.std(ddof=1)),
        "naive_se": float(naive.std(ddof=1)),
    }


def logistic_fit(X: np.ndarray, y: np.ndarray, cluster: np.ndarray | None = None) -> dict:
    """Unpenalised logistic regression (intercept added) with model-based and cluster-robust (sandwich) SEs."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y, float)
    Z = np.column_stack([np.ones(len(y)), X])

    b = np.zeros(Z.shape[1])
    converged = False
    try:
        for _ in range(100):  # Newton-Raphson (IRLS)
            p = 1 / (1 + np.exp(-np.clip(Z @ b, -700, 700)))
            A = (Z * (p * (1 - p))[:, None]).T @ Z
            step = np.linalg.solve(A, Z.T @ (y - p))
            b = b + step
            if np.max(np.abs(step)) < 1e-10:
                converged = True
                break
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -700, 700)))
        A = (Z * (p * (1 - p))[:, None]).T @ Z
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError as exc:
        raise ValueError("logistic fit failed (singular information matrix): likely perfect separation or a constant predictor") from exc
    if not converged or np.max(np.abs(b)) > 15:
        warnings.warn("logistic fit did not converge or has very large coefficients (possible separation)", RuntimeWarning, stacklevel=2)
    out = {"coef": b, "se_model": np.sqrt(np.diag(Ainv)), "converged": bool(converged and np.max(np.abs(b)) <= 15)}
    if cluster is not None:
        c = np.asarray(cluster)
        U = Z * (y - p)[:, None]
        ids, inv = np.unique(c, return_inverse=True)
        G = np.zeros((len(ids), Z.shape[1]))
        np.add.at(G, inv, U)
        g = len(ids)
        B = G.T @ G * (g / (g - 1))
        V = Ainv @ B @ Ainv
        out["se_cluster"] = np.sqrt(np.diag(V))
    return out


def pairwise_icc_binary(y: np.ndarray, cluster: np.ndarray) -> float:
    """ANOVA estimator of the intraclass correlation for a binary outcome with clusters of size 2."""
    y = np.asarray(y, float)
    c = np.asarray(cluster)
    ids, inv = np.unique(c, return_inverse=True)
    sizes = np.bincount(inv)
    if not np.all(sizes == 2):
        raise ValueError("pairwise_icc_binary needs clusters of size exactly 2")
    sums = np.bincount(inv, weights=y)
    k = len(ids)
    grand = y.mean()
    msb = 2 * np.sum((sums / 2 - grand) ** 2) / (k - 1)
    msw = np.sum((y - (sums / 2)[inv]) ** 2) / (k * (2 - 1))
    den = msb + msw
    return float((msb - msw) / den) if den > 0 else float("nan")
