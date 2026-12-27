"""Evaluate a risk model on tooth-level split-mouth data (one row per tooth, two teeth per child)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .clustered import cluster_bootstrap_auroc, logistic_fit, pairwise_icc_binary
from .model import LogisticModel
from .paired import benefit_calibration, c_for_benefit, child_level_benefit, observed_net_benefit

DEFAULT_THRESHOLDS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]


def analyse_split_mouth(
    df: pd.DataFrame,
    model: LogisticModel,
    treatment: str = "varnish",
    child: str = "child_id",
    outcome: str = "outcome",
    n_boot: int = 2000,
    seed: int = 0,
    thresholds=DEFAULT_THRESHOLDS,
) -> dict:
    """Discrimination with child-level bootstrap, clustering, refitted coefficients with cluster-robust
    SEs, and treatment-benefit checks using the natural within-child pairs.

    Children with any missing value in the used columns are dropped whole (reported). c-for-benefit and
    benefit calibration use the pair-specific prediction p(varnish tooth | varnish) - p(sealant tooth |
    sealant); observed net benefit selects on the mean per-tooth predicted benefit."""
    missing = {child, treatment, outcome, *model.coefs} - set(df.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")
    cols = [child, treatment, outcome, *model.coefs]
    bad_children = df.loc[df[cols].isna().any(axis=1), child].dropna().unique()
    d = df[~df[child].isin(bad_children)].dropna(subset=cols).copy()
    dropped = {"rows": int(len(df) - len(d)), "children": int(len(bad_children))}
    if len(d) == 0:
        raise ValueError("no complete rows to analyse")
    for c in [outcome, treatment, *model.coefs]:
        if not pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]):
            raise ValueError(f"column {c!r} must be numeric")
    d[outcome] = d[outcome].astype(float)
    if not set(np.unique(d[outcome])) <= {0.0, 1.0}:
        raise ValueError("outcome must be 0/1")
    if not set(np.unique(d[treatment].astype(float))) <= {0.0, 1.0}:
        raise ValueError(f"treatment column {treatment!r} must be 0/1")
    y = d[outcome].to_numpy(int)
    d[outcome] = y
    p = model.predict_frame(d)
    disc = cluster_bootstrap_auroc(y, p, d[child].to_numpy(), n_boot=n_boot, seed=seed)
    names = list(model.coefs)
    fit = logistic_fit(d[names].to_numpy(float), y, d[child].to_numpy())
    refit = {
        name: {"or": float(np.exp(fit["coef"][i + 1])), "se_model": float(fit["se_model"][i + 1]), "se_cluster": float(fit["se_cluster"][i + 1])}
        for i, name in enumerate(names)
    }
    out = {
        "n_teeth": int(len(d)),
        "n_children": int(d[child].nunique()),
        "dropped_incomplete": dropped,
        "events": int(y.sum()),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(y.mean()),
        "discrimination": disc,
        "refit": refit,
        "refit_converged": fit["converged"],
    }
    sizes = d.groupby(child).size()
    if treatment not in model.coefs:
        out["benefit"] = {"skipped": f"model has no treatment term {treatment!r}"}
    elif (sizes == 2).all():
        out["icc_outcome"] = pairwise_icc_binary(y, d[child].to_numpy())
        try:
            cb = child_level_benefit(d, model, treatment=treatment, child=child, outcome=outcome)
        except ValueError as exc:
            out["benefit"] = {"skipped": str(exc)}
        else:
            out["benefit"] = {
                "observed_counts": {str(k): int(v) for k, v in cb["obs_benefit"].value_counts().sort_index().items()},
                "mean_observed_benefit": float(cb["obs_benefit"].mean()),
                "mean_predicted_benefit": float(cb["pred_benefit"].mean()),
                "c_for_benefit": c_for_benefit(cb["pred_benefit"], cb["obs_benefit"]),
                "calibration_for_benefit": benefit_calibration(cb["pred_benefit"], cb["obs_benefit"]).to_dict(orient="records"),
                "net_benefit_observed": observed_net_benefit(cb["mean_tooth_benefit"], cb["obs_benefit"], thresholds).to_dict(orient="records"),
            }
    else:
        out["benefit"] = {"skipped": "not every child has exactly two teeth"}
    return out
