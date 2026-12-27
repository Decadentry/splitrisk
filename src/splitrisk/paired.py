"""Paired (split-mouth) treatment-benefit tools.

In a split-mouth trial each child receives both caries-control methods on contralateral teeth, so the
benefit of one method over the other is observed within the child: ``y_varnish_tooth - y_sealant_tooth``
in {-1, 0, 1}. That makes three checks possible that a parallel-group trial cannot do directly:
paired risks per profile, decision analysis on observed within-child benefit, and a concordance
statistic for benefit with natural (within-child) pairs (an adaptation of van Klaveren et al. 2018).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .model import LogisticModel


def paired_risks(model: LogisticModel, profile: Mapping[str, float], treatment: str = "varnish") -> dict:
    """Risks for the same tooth profile under reference (treatment=0) and treatment (=1)."""
    if treatment not in model.coefs:
        raise KeyError(f"model has no treatment coefficient {treatment!r}")
    base = {k: v for k, v in profile.items() if k != treatment}
    p0 = model.predict({**base, treatment: 0})
    p1 = model.predict({**base, treatment: 1})
    ard = p1 - p0
    return {"risk_reference": p0, "risk_treatment": p1, "risk_difference": ard, "nnt": (1 / ard) if ard > 0 else float("inf")}


def expected_net_benefit(p_ref: np.ndarray, p_trt: np.ndarray, thresholds: Sequence[float]) -> pd.DataFrame:
    """Net benefit of giving the REFERENCE method (e.g. sealant) instead of the treatment (varnish),
    assuming the model's risks are correct.

    Benefit per tooth = risk under varnish - risk under sealant (lesions prevented). The threshold ``t``
    is the smallest prevented risk that makes the extra burden of a sealant worthwhile. Strategies:
    ``all_varnish`` (reference, 0), ``all_sealant`` (mean(benefit) - t), ``model_guided`` (seal when
    predicted benefit > t). Units: lesions prevented per tooth, net of burden.
    """
    b = np.asarray(p_trt, float) - np.asarray(p_ref, float)
    rows = []
    for t in thresholds:
        sel = b > t
        rows.append(
            {
                "threshold": float(t),
                "all_varnish": 0.0,
                "all_sealant": float(np.mean(b - t)),
                "model_guided": float(np.mean(np.where(sel, b - t, 0.0))),
                "share_sealed": float(np.mean(sel)),
            }
        )
    return pd.DataFrame(rows)


def observed_net_benefit(pred_benefit: np.ndarray, obs_benefit: np.ndarray, thresholds: Sequence[float]) -> pd.DataFrame:
    """Net benefit on OBSERVED within-child benefit (split-mouth data).

    ``obs_benefit`` = outcome on the varnish tooth minus outcome on the sealant tooth (-1, 0 or 1).
    """
    pb = np.asarray(pred_benefit, float)
    ob = np.asarray(obs_benefit, float)
    if pb.shape != ob.shape:
        raise ValueError("pred_benefit and obs_benefit must have the same length")
    if not np.all(np.isin(ob, (-1, 0, 1))):
        raise ValueError("obs_benefit must be -1, 0 or 1")
    rows = []
    for t in thresholds:
        sel = pb > t
        rows.append(
            {
                "threshold": float(t),
                "all_varnish": 0.0,
                "all_sealant": float(np.mean(ob - t)),
                "model_guided": float(np.mean(np.where(sel, ob - t, 0.0))),
                "share_sealed": float(np.mean(sel)),
            }
        )
    return pd.DataFrame(rows)


def c_for_benefit(pred_benefit: np.ndarray, obs_benefit: np.ndarray) -> float:
    """Concordance between predicted and observed within-child benefit.

    Over all pairs of children whose observed benefit differs, the share in which the child with the
    larger observed benefit also has the larger predicted benefit (ties in prediction count 1/2).
    0.5 = no ability to rank benefit. Adapted from van Klaveren et al. (2018): in a split-mouth trial
    each child is a natural matched pair, so no matching on predicted benefit is needed.
    """
    pb = np.asarray(pred_benefit, float)
    ob = np.asarray(obs_benefit, float)
    if pb.shape != ob.shape:
        raise ValueError("pred_benefit and obs_benefit must have the same length")
    num = 0.0
    den = 0.0
    levels = np.unique(ob)
    for i, lo in enumerate(levels):
        for hi in levels[i + 1 :]:
            a = pb[ob == lo]
            b = pb[ob == hi]
            if len(a) == 0 or len(b) == 0:
                continue
            # count pairs with b > a, ties 1/2, via ranks
            allv = np.concatenate([a, b])
            ranks = stats.rankdata(allv)
            rb = ranks[len(a) :].sum() - len(b) * (len(b) + 1) / 2
            num += rb
            den += len(a) * len(b)
    if den == 0:
        return float("nan")
    return float(num / den)


def benefit_calibration(pred_benefit: np.ndarray, obs_benefit: np.ndarray, groups: int = 4) -> pd.DataFrame:
    """Mean predicted vs mean observed benefit by quantile groups of predicted benefit."""
    pb = np.asarray(pred_benefit, float)
    ob = np.asarray(obs_benefit, float)
    q = pd.qcut(pd.Series(pb).rank(method="first"), groups, labels=False)
    df = pd.DataFrame({"group": q, "pred": pb, "obs": ob})
    out = df.groupby("group").agg(n=("obs", "size"), mean_predicted=("pred", "mean"), mean_observed=("obs", "mean")).reset_index()
    return out


def child_level_benefit(df: pd.DataFrame, model: LogisticModel, treatment: str = "varnish", child: str = "child_id", outcome: str = "outcome") -> pd.DataFrame:
    """Per-child predicted and observed benefit from tooth-level split-mouth data.

    ``df`` has one row per tooth with the child id, the treatment indicator (1 = varnish), the outcome
    (0/1) and the model's predictors. Children must have exactly one tooth per arm.
    Two predictions are returned:
    ``pred_benefit`` = p(varnish tooth | varnish) - p(sealant tooth | sealant), the expectation of the
    observed within-child difference (used for c-for-benefit and calibration); and
    ``mean_tooth_benefit`` = mean over the child's two teeth of p(tooth | varnish) - p(tooth | sealant)
    (the benefit of sealing rather than varnishing a tooth, used for decisions).
    """
    need = {child, treatment, outcome, *model.coefs}
    missing = need - set(df.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")
    d = df.copy()
    p1 = model.predict_frame({k: (np.ones(len(d)) if k == treatment else d[k].to_numpy()) for k in model.coefs})
    p0 = model.predict_frame({k: (np.zeros(len(d)) if k == treatment else d[k].to_numpy()) for k in model.coefs})
    d["_ben"] = p1 - p0
    d["_p_obs_arm"] = np.where(d[treatment].to_numpy() == 1, p1, p0)
    counts = d.groupby(child)[treatment].agg(["sum", "size"])
    bad = counts[(counts["sum"] != 1) | (counts["size"] != 2)]
    if len(bad):
        raise ValueError(f"{len(bad)} children do not have exactly one tooth per arm")
    yv = d[d[treatment] == 1].set_index(child)[outcome]
    ys = d[d[treatment] == 0].set_index(child)[outcome]
    mean_ben = d.groupby(child)["_ben"].mean()
    pv = d[d[treatment] == 1].set_index(child)["_p_obs_arm"]
    ps = d[d[treatment] == 0].set_index(child)["_p_obs_arm"]
    out = pd.DataFrame({"pred_benefit": (pv - ps).reindex(mean_ben.index), "mean_tooth_benefit": mean_ben, "obs_benefit": (yv - ys).reindex(mean_ben.index)})
    return out.reset_index()


def mcnemar_bounds(events_ref: int, events_trt: int, n_pairs: int) -> pd.DataFrame:
    """All paired 2x2 tables compatible with reported marginal event counts.

    For each possible number of pairs with events on both teeth, returns the discordant counts
    (``ref_only``: event only on the reference tooth, e.g. sealant; ``trt_only``: only on the treatment
    tooth, e.g. varnish), the within-child (conditional) odds ratio ``trt_only / ref_only`` (inf if only
    the denominator is 0, NaN if both are) and the exact McNemar p-value.
    """
    if not (0 <= events_ref <= n_pairs and 0 <= events_trt <= n_pairs):
        raise ValueError("event counts must lie between 0 and n_pairs")
    rows = []
    lo = max(0, events_ref + events_trt - n_pairs)
    for both in range(lo, min(events_ref, events_trt) + 1):
        ref_only = events_ref - both
        trt_only = events_trt - both
        disc = ref_only + trt_only
        p = float(stats.binomtest(trt_only, disc, 0.5).pvalue) if disc > 0 else 1.0
        cor = (trt_only / ref_only) if ref_only > 0 else (float("inf") if trt_only > 0 else float("nan"))
        rows.append({"both": both, "ref_only": ref_only, "trt_only": trt_only, "conditional_or": cor, "mcnemar_exact_p": p})
    return pd.DataFrame(rows)


def paired_table_from_children(events_ref: int, events_trt: int, n_pairs: int, children_with_event: int) -> dict:
    """Point-identified paired table when the number of children with at least one affected tooth is
    known: pairs with events on both teeth = total tooth events - children with an event."""
    both = events_ref + events_trt - children_with_event
    if both < 0 or both > min(events_ref, events_trt):
        raise ValueError("counts are not compatible")
    t = mcnemar_bounds(events_ref, events_trt, n_pairs)
    row = t[t["both"] == both].iloc[0].to_dict()
    n11, n10, n01 = both, events_ref - both, events_trt - both
    n00 = n_pairs - n11 - n10 - n01
    # pairwise (ANOVA) ICC of the binary outcome for pairs
    y_mean = (events_ref + events_trt) / (2 * n_pairs)
    k = n_pairs
    msb = 2 * (n11 * (1 - y_mean) ** 2 + (n10 + n01) * (0.5 - y_mean) ** 2 + n00 * y_mean**2) / (k - 1)
    msw = (n10 + n01) * 0.5 / k
    row["icc_outcome"] = float((msb - msw) / (msb + msw))
    row["neither"] = n00
    return row


def benefit_interval(p_ref: float, or_low: float, or_high: float) -> tuple[float, float]:
    """Absolute risk difference implied by the ends of a treatment odds-ratio CI at a fixed reference risk."""
    lo = 1 / (1 + np.exp(-(np.log(p_ref / (1 - p_ref)) + np.log(or_low))))
    hi = 1 / (1 + np.exp(-(np.log(p_ref / (1 - p_ref)) + np.log(or_high))))
    return float(lo - p_ref), float(hi - p_ref)
