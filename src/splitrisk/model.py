"""Logistic risk models rebuilt from published summaries (odds ratios, nomogram examples).

A published nomogram usually reports odds ratios but not the intercept. The intercept can be
recovered from a worked example (a covariate profile with its predicted probability), and the
nomogram's point scale can be checked against the odds ratios.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np


def logit(p: float | np.ndarray) -> float | np.ndarray:
    """Log-odds of a probability (0 < p < 1)."""
    p_arr = np.asarray(p, dtype=float)
    if np.any((p_arr <= 0) | (p_arr >= 1)):
        raise ValueError("probabilities must lie strictly between 0 and 1")
    out = np.log(p_arr / (1 - p_arr))
    return float(out) if np.ndim(out) == 0 else out


def expit(x: float | np.ndarray) -> float | np.ndarray:
    """Inverse logit."""
    out = 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))
    return float(out) if np.ndim(out) == 0 else out


@dataclass
class LogisticModel:
    """A logistic model ``logit p = intercept + sum(coef_k * x_k)``.

    ``coefs`` maps predictor names to log-odds coefficients. Missing predictors in a profile are 0.
    """

    intercept: float
    coefs: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_odds_ratios(cls, odds_ratios: Mapping[str, float], intercept: float = 0.0) -> LogisticModel:
        for name, value in odds_ratios.items():
            if value <= 0:
                raise ValueError(f"odds ratio for {name!r} must be positive")
        return cls(intercept=intercept, coefs={k: math.log(v) for k, v in odds_ratios.items()})

    def linear_predictor(self, profile: Mapping[str, float]) -> float:
        unknown = set(profile) - set(self.coefs)
        if unknown:
            raise KeyError(f"unknown predictors: {sorted(unknown)}")
        return self.intercept + sum(self.coefs[k] * float(v) for k, v in profile.items())

    def predict(self, profile: Mapping[str, float]) -> float:
        """Predicted probability for one covariate profile."""
        return float(expit(self.linear_predictor(profile)))

    def predict_frame(self, X) -> np.ndarray:
        """Predicted probabilities for a DataFrame/dict of arrays with columns named like ``coefs``."""
        n = len(next(iter(X.values()))) if isinstance(X, dict) else len(X)
        lp = np.full(n, self.intercept, dtype=float)
        for k, b in self.coefs.items():
            lp = lp + b * np.asarray(X[k], dtype=float)
        return np.asarray(expit(lp), dtype=float)

    def with_intercept(self, intercept: float) -> LogisticModel:
        return LogisticModel(intercept=float(intercept), coefs=dict(self.coefs))


def intercept_from_example(coefs: Mapping[str, float], profile: Mapping[str, float], probability: float) -> float:
    """Intercept that makes ``profile`` have the stated ``probability`` under ``coefs`` (log-odds)."""
    lp = sum(coefs[k] * float(v) for k, v in profile.items())
    return float(logit(probability)) - lp


def intercept_for_mean_risk(model: LogisticModel, X, target: float, tol: float = 1e-10) -> float:
    """Intercept that makes the mean predicted risk over rows of ``X`` equal ``target`` (bisection)."""
    if not 0 < target < 1:
        raise ValueError("target must lie in (0, 1)")
    lo, hi = -30.0, 30.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        mean = float(np.mean(model.with_intercept(mid).predict_frame(X)))
        if mean < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def points_scale_from_example(coef: float, value: float, points: float) -> float:
    """Log-odds per nomogram point implied by one predictor's points (``coef * value / points``)."""
    if points <= 0:
        raise ValueError("points must be positive")
    return coef * value / points


def implied_coefs_from_points(points: Mapping[str, float], values: Mapping[str, float], logodds_per_point: float) -> dict[str, float]:
    """Log-odds coefficients implied by nomogram points for a worked example."""
    out = {}
    for k, pts in points.items():
        v = float(values[k])
        if v == 0:
            raise ValueError(f"value of {k!r} is 0: its points carry no slope information")
        out[k] = pts * logodds_per_point / v
    return out
