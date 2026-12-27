import math

import numpy as np
import pytest

from splitrisk import paper as P
from splitrisk.model import LogisticModel, expit, implied_coefs_from_points, intercept_for_mean_risk, intercept_from_example, logit, points_scale_from_example
from splitrisk.report import rebuild


def test_logit_expit_roundtrip():
    for p in (0.01, 0.22, 0.5, 0.97):
        assert expit(logit(p)) == pytest.approx(p)
    with pytest.raises(ValueError):
        logit(1.0)


def test_textbox_example_reproduced():
    coefs = {k: math.log(v) for k, v in P.ODDS_RATIOS.items()}
    a = intercept_from_example(coefs, P.TEXTBOX_PROFILE, P.TEXTBOX_PROBABILITY)
    m = LogisticModel(intercept=a, coefs=coefs)
    assert m.predict(P.TEXTBOX_PROFILE) == pytest.approx(0.22)
    # hand calculation: logit(0.22) - (5 ln1.09 + ln2.22 + ln2.33 + ln1.44)
    hand = math.log(0.22 / 0.78) - (5 * math.log(1.09) + math.log(2.22) + math.log(2.33) + math.log(1.44))
    assert a == pytest.approx(hand)


def test_points_scale_and_implied_or():
    lpp = points_scale_from_example(math.log(1.09), 5, 2.5)
    assert lpp == pytest.approx(math.log(1.09) / 0.5)
    imp = implied_coefs_from_points({"d3mft5": 2.5}, {"d3mft5": 5}, lpp)
    assert math.exp(imp["d3mft5"]) == pytest.approx(1.09)
    with pytest.raises(ValueError):
        implied_coefs_from_points({"x": 1.0}, {"x": 0}, lpp)


def test_rebuild_consistency():
    rb = rebuild()
    assert rb["points_implied_by_table2"]["d3mft5"] == pytest.approx(2.5)
    # textbox varnish points (4.25) imply a smaller OR than Table 2 (2.33)
    assert rb["odds_ratios_implied_by_textbox_points"]["varnish"] < 2.33
    assert rb["intercept_from_textbox_odds_ratios"] < rb["intercept_from_textbox_points"]
    assert 0.0 < rb["mean_predicted_risk_with_textbox_intercept"] < rb["observed_event_rate"]


def test_intercept_for_mean_risk():
    rng = np.random.default_rng(0)
    X = {"x": rng.normal(size=5000)}
    m = LogisticModel(intercept=0.0, coefs={"x": 1.0})
    a = intercept_for_mean_risk(m, X, 0.1)
    assert np.mean(m.with_intercept(a).predict_frame(X)) == pytest.approx(0.1, abs=1e-6)


def test_unknown_predictor_and_bad_or():
    m = LogisticModel.from_odds_ratios({"a": 2.0})
    with pytest.raises(KeyError):
        m.predict({"b": 1})
    with pytest.raises(ValueError):
        LogisticModel.from_odds_ratios({"a": 0.0})
