"""Synthetic split-mouth trials calibrated to the published summaries (Table 1), for checking
optimism, predictor-selection stability and the uncertainty of AUROC with ~51 events.

All data generated here are SYNTHETIC. Marginal frequencies come from Table 1 of the source paper;
the data-generating outcome model is the rebuilt published model plus a child-level random intercept.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .clustered import auroc
from .model import LogisticModel, expit

#: Feature columns offered to the Lasso (15 degrees of freedom, as in the paper's candidate list).
FEATURES = [
    "age",
    "boy",
    "d3mft5",
    "plaque",
    "grade12",
    "upper_jaw",
    "brush_lt2",
    "suppl_lt_daily",
    "no_toothpaste",
    "parents_help_lt_daily",
    "sugar_more",
    "county_ostfold",
    "county_oppland",
    "same_clinician",
    "varnish",
]
TRUE_PREDICTORS = ["d3mft5", "grade12", "varnish", "no_toothpaste"]


def _nb(rng, mean, sd, size, cap=20):
    var = sd**2
    k = mean**2 / (var - mean)
    p = k / (k + mean)
    return np.minimum(rng.negative_binomial(k, p, size), cap)


def generate_covariates(n_children: int, rng: np.random.Generator) -> pd.DataFrame:
    """Two teeth per child (contralateral first permanent molars), one per method, Table-1 frequencies."""
    n = n_children
    child = pd.DataFrame(
        {
            "child_id": np.arange(n),
            "age": np.clip(rng.normal(7.76, 1.05, n), 6.0, 10.99),
            "boy": rng.random(n) < 174 / 330,
            "d3mft5": _nb(rng, 2.32, 3.07, n),
            "brush_lt2": rng.random(n) < 49 / 326,
            "suppl_lt_daily": rng.random(n) < 188 / 323,
            "no_toothpaste": rng.random(n) < 17 / 325,
            "parents_help_lt_daily": rng.random(n) < 148 / 325,
            "sugar_more": rng.random(n) < 156 / 316,
            "upper_jaw": rng.random(n) < 379 / 660,
            "same_clinician": rng.random(n) < 122 / 329,
        }
    )
    county = rng.choice(3, n, p=[77 / 330, 75 / 330, 178 / 330])
    child["county_ostfold"] = county == 1
    child["county_oppland"] = county == 2
    teeth = child.loc[child.index.repeat(2)].reset_index(drop=True)
    teeth["varnish"] = np.tile([0, 1], n)
    teeth["grade12"] = rng.random(2 * n) < 116 / 660
    teeth["plaque"] = rng.random(2 * n) < 362 / 632
    return teeth.astype({c: float for c in FEATURES})


def calibrate_intercept(model: LogisticModel, sigma_u: float, target: float = 51 / 660, n_children: int = 200_000, seed: int = 99) -> float:
    """Intercept giving the target marginal event rate under the random-intercept model."""
    rng = np.random.default_rng(seed)
    X = generate_covariates(n_children, rng)
    u = np.repeat(rng.normal(0, sigma_u, n_children), 2) if sigma_u > 0 else 0.0
    lp0 = sum(b * X[k].to_numpy() for k, b in model.coefs.items()) + u
    lo, hi = -15.0, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if float(np.mean(expit(mid + lp0))) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def generate_trial(model: LogisticModel, n_children: int, sigma_u: float, rng: np.random.Generator) -> pd.DataFrame:
    """Synthetic split-mouth trial; returns tooth rows with features, outcome and the true risk
    (``true_risk`` includes the child random intercept; ``fixed_risk`` sets it to 0)."""
    if n_children < 1:
        raise ValueError("n_children must be >= 1")
    if sigma_u < 0:
        raise ValueError("sigma_u must be >= 0")
    X = generate_covariates(n_children, rng)
    u = np.repeat(rng.normal(0, sigma_u, n_children), 2) if sigma_u > 0 else np.zeros(2 * n_children)
    lp_fixed = model.intercept + sum(b * X[k].to_numpy() for k, b in model.coefs.items())
    p = np.asarray(expit(lp_fixed + u))
    X["fixed_risk"] = np.asarray(expit(lp_fixed))
    X["true_risk"] = p
    X["outcome"] = (rng.random(len(p)) < p).astype(int)
    return X


def lasso_refit(df: pd.DataFrame, seed: int = 0, cv: int = 10) -> dict:
    """Lasso logistic selection (CV on log-loss, standardised features, folds split by tooth as in a
    tooth-level analysis) then unpenalised refit on the selected features, mirroring the paper's
    two-step procedure. If nothing is selected the model is intercept-only."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold

    from .clustered import logistic_fit

    X = df[FEATURES].to_numpy(float)
    y = df["outcome"].to_numpy(int)
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1
    Xs = (X - mu) / sd
    folds = StratifiedKFold(cv, shuffle=True, random_state=seed)
    kw = {"Cs": np.logspace(-3, 1, 20), "solver": "saga", "cv": folds, "scoring": "neg_log_loss", "max_iter": 5000, "random_state": seed}
    kw.update(_l1_kwargs())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        las = LogisticRegressionCV(**kw).fit(Xs, y)
    sel = [f for f, b in zip(FEATURES, np.ravel(las.coef_), strict=True) if abs(b) > 1e-8]
    if sel:
        fit = logistic_fit(df[sel].to_numpy(float), y)
        coefs = dict(zip(sel, fit["coef"][1:].tolist(), strict=True))
        intercept = float(fit["coef"][0])
    else:
        coefs = {}
        intercept = float(np.log(y.mean() / (1 - y.mean())))
    return {"selected": sel, "model": LogisticModel(intercept=intercept, coefs=coefs)}


def _l1_kwargs() -> dict:
    """Pure-L1 arguments for LogisticRegressionCV across scikit-learn versions
    (``penalty`` deprecated in 1.8 and removed in 1.10 in favour of ``l1_ratios``)."""
    import inspect

    from sklearn.linear_model import LogisticRegressionCV

    params = inspect.signature(LogisticRegressionCV).parameters
    pen = params.get("penalty")
    if pen is None or pen.default == "deprecated":
        kw = {"l1_ratios": (1.0,)}
        if "use_legacy_attributes" in params:
            kw["use_legacy_attributes"] = False
        return kw
    return {"penalty": "l1"}


def replicate(model: LogisticModel, sigma_u: float, n_children: int, external: pd.DataFrame, seed: int) -> dict:
    """One development trial: Lasso + refit, apparent AUROC and AUROC in a large external sample."""
    rng = np.random.default_rng(seed)
    dev = generate_trial(model, n_children, sigma_u, rng)
    fit = lasso_refit(dev, seed=seed)
    m = fit["model"]
    pred_dev = m.predict_frame(dev) if m.coefs else np.full(len(dev), expit(m.intercept))
    pred_ext = m.predict_frame(external) if m.coefs else np.full(len(external), expit(m.intercept))
    return {
        "events": int(dev["outcome"].sum()),
        "selected": fit["selected"],
        "apparent_auroc": auroc(dev["outcome"], pred_dev),
        "external_auroc": auroc(external["outcome"], pred_ext),
        "true_model_auroc_dev": auroc(dev["outcome"], dev["true_risk"]),
        "fixed_part_auroc_dev": auroc(dev["outcome"], dev["fixed_risk"]),
        "varnish_or": float(np.exp(m.coefs["varnish"])) if "varnish" in m.coefs else None,
        "calibration_slope_ext": _cal_slope(external["outcome"].to_numpy(), pred_ext) if m.coefs else None,
        "max_abs_coef": max((abs(b) for b in m.coefs.values()), default=0.0),
    }


def _cal_slope(y: np.ndarray, p: np.ndarray) -> float:
    from .clustered import logistic_fit

    p = np.clip(p, 1e-12, 1 - 1e-12)
    lp = np.log(p / (1 - p))
    return float(logistic_fit(lp, y)["coef"][1])
