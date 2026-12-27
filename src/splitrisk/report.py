"""Summary-level checks of the published nomogram (no individual data needed)."""

from __future__ import annotations

import math

import numpy as np

from . import paper as P
from .model import LogisticModel, expit, implied_coefs_from_points, intercept_from_example, logit, points_scale_from_example
from .paired import benefit_interval, expected_net_benefit, mcnemar_bounds, paired_risks, paired_table_from_children
from .samplesize import design_effect, expected_shrinkage, r2cs_from_cstat, riley_binary
from .simulate import calibrate_intercept, generate_covariates

THRESHOLDS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]


def rebuild() -> dict:
    """Rebuild the published model: coefficients from Table 2, intercept from Textbox 1 (two ways)
    and from the overall event rate (7.7%) under Table-1 covariate frequencies."""
    coefs = {k: math.log(v) for k, v in P.ODDS_RATIOS.items()}
    a_or = intercept_from_example(coefs, P.TEXTBOX_PROFILE, P.TEXTBOX_PROBABILITY)
    lpp = points_scale_from_example(coefs["d3mft5"], P.TEXTBOX_PROFILE["d3mft5"], P.TEXTBOX_POINTS["d3mft5"])
    implied = implied_coefs_from_points(P.TEXTBOX_POINTS, P.TEXTBOX_PROFILE, lpp)
    a_points = float(logit(P.TEXTBOX_PROBABILITY)) - P.TEXTBOX_TOTAL_POINTS * lpp
    base = LogisticModel(intercept=0.0, coefs=coefs)
    a_rate = calibrate_intercept(base, sigma_u=0.0)
    X = generate_covariates(200_000, np.random.default_rng(7))
    mean_risk_textbox = float(np.mean(base.with_intercept(a_or).predict_frame(X)))
    mean_risk_points = float(np.mean(base.with_intercept(a_points).predict_frame(X)))
    lp_text = sum(coefs[k] * v for k, v in P.TEXTBOX_PROFILE.items())
    points_from_or = {k: coefs[k] * P.TEXTBOX_PROFILE[k] / lpp for k in coefs}
    return {
        "coefs_logodds": coefs,
        "intercept_from_textbox_odds_ratios": a_or,
        "intercept_from_textbox_points": a_points,
        "intercept_for_overall_rate_7.7pct": a_rate,
        "logodds_per_point": lpp,
        "points_per_unit_logodds": 1 / lpp,
        "textbox_points": P.TEXTBOX_POINTS,
        "points_implied_by_table2": points_from_or,
        "total_points_implied_by_table2": float(sum(points_from_or.values())),
        "odds_ratios_implied_by_textbox_points": {k: math.exp(v) for k, v in implied.items()},
        "textbox_probability_with_table2_and_points_intercept": float(expit(a_points + sum(coefs[k] * v for k, v in P.TEXTBOX_PROFILE.items()))),
        "mean_predicted_risk_with_textbox_intercept": mean_risk_textbox,
        "mean_predicted_risk_with_points_intercept": mean_risk_points,
        "textbox_probability_implied_by_table2_and_7.7pct": float(expit(a_rate + lp_text)),
        "observed_event_rate": P.N_EVENTS / P.N_TEETH,
        "note": (
            "Covariate frequencies for the mean-risk checks are synthetic draws matching Table 1 marginals (independence assumed, "
            "negative-binomial d3mft). Textbox 1 (approximate points), Table 2 (rounded ORs) and the 7.7% event rate cannot all hold "
            "exactly under these assumptions; this is an inconsistency between rounded published summaries, not evidence about the model."
        ),
    }


def paired_grid(intercept: float, d3mft_values=range(0, 11)) -> list[dict]:
    model = LogisticModel(intercept=intercept, coefs={k: math.log(v) for k, v in P.ODDS_RATIOS.items()})
    rows = []
    for grade in (0, 1):
        for tp in (0, 1):
            for d in d3mft_values:
                r = paired_risks(model, {"d3mft5": d, "grade12": grade, "no_toothpaste": tp})
                lo, hi = benefit_interval(r["risk_reference"], *P.OR_CI["varnish"])
                rows.append({"d3mft5": d, "grade12": grade, "no_toothpaste": tp, **r, "risk_difference_or_ci": [lo, hi]})
    return rows


def expected_decision(intercept: float, n_children: int = 100_000, seed: int = 11) -> dict:
    """Net benefit of sealing vs varnish assuming the rebuilt model is correct, over synthetic children
    with Table-1 covariate frequencies."""
    model = LogisticModel(intercept=intercept, coefs={k: math.log(v) for k, v in P.ODDS_RATIOS.items()})
    X = generate_covariates(n_children, np.random.default_rng(seed))
    X = X[X["varnish"] == 0]  # one row per tooth profile
    cols = {k: X[k].to_numpy() for k in ("d3mft5", "grade12", "no_toothpaste")}
    p0 = model.predict_frame({**cols, "varnish": np.zeros(len(X))})
    p1 = model.predict_frame({**cols, "varnish": np.ones(len(X))})
    ben = p1 - p0
    nb = expected_net_benefit(p0, p1, THRESHOLDS)
    return {
        "mean_benefit": float(ben.mean()),
        "benefit_quantiles": {q: float(np.quantile(ben, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "share_benefit_above": {t: float(np.mean(ben > t)) for t in THRESHOLDS},
        "net_benefit": nb.to_dict(orient="records"),
    }


def sample_size(cstat: float = P.AUROC[0], prevalence: float = P.N_EVENTS / P.N_TEETH, icc: float | None = None) -> dict:
    r2 = r2cs_from_cstat(cstat, prevalence)
    out = {"cstat": cstat, "prevalence": prevalence, "r2cs_from_cstat": r2}
    if icc is not None:
        out["icc_identified"] = icc
        out["design_effect_identified"] = design_effect(2, icc)
        out["effective_n_identified"] = P.N_TEETH / design_effect(2, icc)
        for params in (P.candidate_df(), 4):
            out[f"min_n_clustered_parameters_{params}"] = math.ceil(riley_binary(prevalence, params, r2)["min_n"] * design_effect(2, icc))
    for params in (P.candidate_df(), 4):
        out[f"parameters_{params}"] = riley_binary(prevalence, params, r2)
    out["events_per_candidate_parameter"] = P.N_EVENTS / P.candidate_df()
    out["expected_shrinkage_at_n660"] = {str(p): expected_shrinkage(P.N_TEETH, p, r2) for p in (P.candidate_df(), 4)}
    out["design_effect_two_teeth"] = {str(icc): design_effect(2, icc) for icc in (0.0, 0.1, 0.3, 0.5)}
    out["effective_n_660_teeth"] = {str(icc): P.N_TEETH / design_effect(2, icc) for icc in (0.0, 0.1, 0.3, 0.5)}
    return out


def paper_report() -> dict:
    rb = rebuild()
    a_or = rb["intercept_from_textbox_odds_ratios"]
    a_rate = rb["intercept_for_overall_rate_7.7pct"]
    mc = mcnemar_bounds(P.EVENTS_BY_METHOD["sealant"], P.EVENTS_BY_METHOD["varnish"], P.N_CHILDREN)
    ident = paired_table_from_children(P.EVENTS_BY_METHOD["sealant"], P.EVENTS_BY_METHOD["varnish"], P.N_CHILDREN, P.CHILDREN_WITH_EVENT)
    finite = mc["conditional_or"].replace(np.inf, np.nan)
    marginal_or = (P.EVENTS_BY_METHOD["varnish"] / (330 - P.EVENTS_BY_METHOD["varnish"])) / (P.EVENTS_BY_METHOD["sealant"] / (330 - P.EVENTS_BY_METHOD["sealant"]))
    return {
        "source_doi": P.SOURCE_DOI,
        "rebuild": rb,
        "paired_grid_textbox_intercept": paired_grid(a_or),
        "paired_grid_rate_intercept": paired_grid(a_rate),
        "decision_textbox_intercept": expected_decision(a_or),
        "decision_rate_intercept": expected_decision(a_rate),
        "paired_trial_effect": {
            "marginal_or_table1": marginal_or,
            "identified_from_children_with_event": ident,
            "identification_note": (
                "46 children with >=1 affected tooth (all patient-level rows of Table 1) -> 51 - 46 = 5 children with both teeth affected; "
                "assumes patient-level caries means at least one affected tooth."
            ),
            "conditional_or_range_all_compatible": [float(finite.min()), float(finite.max())],
            "conditional_or_unbounded_possible": bool(np.isinf(mc["conditional_or"]).any()),
            "mcnemar_p_range": [float(mc["mcnemar_exact_p"].min()), float(mc["mcnemar_exact_p"].max())],
            "table": mc.to_dict(orient="records"),
        },
        "sample_size": sample_size(icc=ident["icc_outcome"]),
        "sample_size_cstat_0.67": sample_size(cstat=P.CINDEX_VALID[0], icc=ident["icc_outcome"]),
    }
