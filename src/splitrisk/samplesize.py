"""Minimum sample size for developing a binary-outcome prediction model (Riley et al., BMJ 2020),
with the C-statistic to Cox-Snell R-squared conversion of Riley et al. (Stat Med 2021) and a simple
design effect for clustered observations (e.g. two teeth per child in a split-mouth trial).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats


def max_r2_cs(prevalence: float) -> float:
    """Maximum Cox-Snell R-squared for a binary outcome with this prevalence."""
    if not 0 < prevalence < 1:
        raise ValueError("prevalence must lie in (0, 1)")
    phi = prevalence
    ll_null_per_obs = phi * math.log(phi) + (1 - phi) * math.log(1 - phi)
    return 1 - math.exp(2 * ll_null_per_obs)


def r2cs_from_cstat(cstat: float, prevalence: float, n_sim: int = 1_000_000, seed: int = 1234) -> float:
    """Approximate Cox-Snell R-squared from a C-statistic (Riley et al. 2021 simulation approach).

    Assumes the linear predictor is normal with unit variance in non-events and events, with mean
    difference ``sqrt(2) * Phi^-1(C)``; a logistic model of the outcome on that predictor is then fitted
    to a large simulated sample and its likelihood-ratio statistic converted to R2_CS.
    """
    if not 0.5 < cstat < 1:
        raise ValueError("cstat must lie in (0.5, 1)")
    rng = np.random.default_rng(seed)
    y = rng.random(n_sim) < prevalence
    mu = math.sqrt(2) * stats.norm.ppf(cstat)
    lp = rng.standard_normal(n_sim) + mu * y
    yf = y.astype(float)

    def nll(beta):
        eta = beta[0] + beta[1] * lp
        return float(np.sum(np.logaddexp(0, eta) - yf * eta))

    def grad(beta):
        p = 1 / (1 + np.exp(-(beta[0] + beta[1] * lp)))
        r = p - yf
        return np.array([r.sum(), (r * lp).sum()])

    fit = optimize.minimize(nll, x0=np.array([math.log(prevalence / (1 - prevalence)), mu]), jac=grad, method="BFGS")
    phi = yf.mean()
    ll_null = n_sim * (phi * math.log(phi) + (1 - phi) * math.log(1 - phi))
    lr = 2 * (-fit.fun - ll_null)
    return 1 - math.exp(-lr / n_sim)


def riley_binary(prevalence: float, parameters: int, r2cs: float, shrinkage: float = 0.9, delta: float = 0.05, margin: float = 0.05) -> dict:
    """Riley et al. (2020) criteria 1-3 for a binary outcome. Returns sizes, events and EPP."""
    if parameters < 1:
        raise ValueError("parameters must be >= 1")
    mx = max_r2_cs(prevalence)
    if not 0 < r2cs < mx:
        raise ValueError(f"r2cs must lie in (0, max R2_CS = {mx:.4f})")
    n1 = parameters / ((shrinkage - 1) * math.log(1 - r2cs / shrinkage))
    s2 = r2cs / (r2cs + delta * mx)
    n2 = parameters / ((s2 - 1) * math.log(1 - r2cs / s2))
    n3 = (stats.norm.ppf(0.975) / margin) ** 2 * prevalence * (1 - prevalence)
    sizes = {"criterion1_shrinkage": math.ceil(n1), "criterion2_optimism": math.ceil(n2), "criterion3_intercept": math.ceil(n3)}
    n = max(sizes.values())
    events = n * prevalence
    return {
        "prevalence": prevalence,
        "parameters": parameters,
        "r2cs": r2cs,
        "max_r2cs": mx,
        "sizes": sizes,
        "min_n": n,
        "min_events": math.ceil(events),
        "events_per_parameter": events / parameters,
    }


def expected_shrinkage(n: int, parameters: int, r2cs: float) -> float:
    """Expected uniform shrinkage factor at sample size ``n`` (inverts Riley criterion 1)."""
    return _shrinkage_solve(n, parameters, r2cs)


def _shrinkage_solve(n: int, parameters: int, r2cs: float) -> float:
    # Solve n = p / ((S - 1) ln(1 - R2/S)) for S in (R2, 1).
    def f(s):
        return parameters / ((s - 1) * math.log(1 - r2cs / s)) - n

    lo, hi = r2cs + 1e-9, 1 - 1e-12
    if f(lo) > 0 and f(hi) > 0:
        return float("nan")
    return optimize.brentq(f, lo, hi)


def design_effect(cluster_size: float, icc: float) -> float:
    """Kish design effect ``1 + (m - 1) * ICC`` for equal clusters of size m."""
    if cluster_size < 1:
        raise ValueError("cluster_size must be >= 1")
    if not 0 <= icc <= 1:
        raise ValueError("icc must lie in [0, 1]")
    return 1 + (cluster_size - 1) * icc


def effective_n(n: int, cluster_size: float, icc: float) -> float:
    """Effective number of independent observations."""
    return n / design_effect(cluster_size, icc)
