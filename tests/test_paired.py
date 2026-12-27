import numpy as np
import pandas as pd
import pytest

from splitrisk.model import LogisticModel
from splitrisk.paired import benefit_calibration, c_for_benefit, child_level_benefit, expected_net_benefit, mcnemar_bounds, observed_net_benefit, paired_risks


def test_paired_risks_or():
    m = LogisticModel.from_odds_ratios({"varnish": 2.0, "x": 1.5}, intercept=-3)
    r = paired_risks(m, {"x": 1})
    odds = lambda p: p / (1 - p)  # noqa: E731
    assert odds(r["risk_treatment"]) / odds(r["risk_reference"]) == pytest.approx(2.0)
    assert r["nnt"] == pytest.approx(1 / r["risk_difference"])
    with pytest.raises(KeyError):
        paired_risks(m, {"x": 1}, treatment="sealant")


def test_net_benefit_definitions():
    p0 = np.array([0.1, 0.2])
    p1 = np.array([0.15, 0.4])
    nb = expected_net_benefit(p0, p1, [0.1]).iloc[0]
    assert nb["all_sealant"] == pytest.approx(np.mean([0.05, 0.2]) - 0.1)
    assert nb["model_guided"] == pytest.approx((0.2 - 0.1) / 2)
    ob = observed_net_benefit(np.array([0.3, 0.0]), np.array([1, -1]), [0.1]).iloc[0]
    assert ob["model_guided"] == pytest.approx((1 - 0.1) / 2)
    with pytest.raises(ValueError):
        observed_net_benefit(np.array([0.1]), np.array([2]), [0.1])


def test_c_for_benefit_perfect_and_null():
    obs = np.array([-1, 0, 0, 1, 1])
    assert c_for_benefit(obs.astype(float), obs) == pytest.approx(1.0)
    assert c_for_benefit(-obs.astype(float), obs) == pytest.approx(0.0)
    assert c_for_benefit(np.zeros(5), obs) == pytest.approx(0.5)
    # brute force on random data
    rng = np.random.default_rng(3)
    pb = rng.normal(size=60)
    ob = rng.choice([-1, 0, 1], 60)
    num = den = 0
    for i in range(60):
        for j in range(60):
            if ob[i] < ob[j]:
                den += 1
                num += 1.0 if pb[j] > pb[i] else 0.5 if pb[j] == pb[i] else 0.0
    assert c_for_benefit(pb, ob) == pytest.approx(num / den)


def test_child_level_benefit_and_errors():
    m = LogisticModel.from_odds_ratios({"varnish": 2.0, "x": 1.5}, intercept=-2)
    df = pd.DataFrame({"child_id": [1, 1, 2, 2], "varnish": [0, 1, 0, 1], "outcome": [0, 1, 1, 1], "x": [0, 1, 2, 2]})
    cb = child_level_benefit(df, m)
    assert list(cb["obs_benefit"]) == [1, 0]
    assert (cb["pred_benefit"] > 0).all()
    bad = df.copy()
    bad.loc[1, "varnish"] = 0
    with pytest.raises(ValueError):
        child_level_benefit(bad, m)
    with pytest.raises(KeyError):
        child_level_benefit(df.drop(columns="x"), m)
    cal = benefit_calibration(np.arange(8.0), np.array([0, 0, 1, 0, 1, 1, 1, 0]), groups=2)
    assert list(cal["n"]) == [4, 4]


def test_mcnemar_bounds_paper_margins():
    t = mcnemar_bounds(17, 34, 330)
    assert len(t) == 18
    assert (t["trt_only"] - t["ref_only"] == 17).all()
    assert t["conditional_or"].iloc[0] == pytest.approx(2.0)
    assert np.isinf(t["conditional_or"].iloc[-1])
    assert (t["mcnemar_exact_p"] < 0.05).all()


def test_identified_table_and_interval():
    from splitrisk.paired import benefit_interval, paired_table_from_children

    r = paired_table_from_children(17, 34, 330, 46)
    assert (r["both"], r["ref_only"], r["trt_only"]) == (5, 12, 29)
    assert r["conditional_or"] == pytest.approx(29 / 12)
    assert r["mcnemar_exact_p"] == pytest.approx(0.0115, abs=0.0005)
    # ICC agrees with the generic estimator on the expanded data
    from splitrisk.clustered import pairwise_icc_binary

    pairs = [(1, 1)] * 5 + [(1, 0)] * 12 + [(0, 1)] * 29 + [(0, 0)] * (330 - 46)
    y = np.array([v for p in pairs for v in p])
    assert r["icc_outcome"] == pytest.approx(pairwise_icc_binary(y, np.arange(660) // 2))
    lo, hi = benefit_interval(0.1, 1.25, 4.35)
    assert 0 < lo < hi
    assert np.isnan(mcnemar_bounds(0, 0, 10)["conditional_or"].iloc[0])
