import numpy as np
import pytest

from splitrisk.clustered import auroc, cluster_bootstrap_auroc, logistic_fit, pairwise_icc_binary
from splitrisk.samplesize import design_effect, effective_n, expected_shrinkage, max_r2_cs, r2cs_from_cstat, riley_binary


def test_riley_bmj_example():
    # prevalence 0.174, 24 parameters, R2_CS 0.288: values cross-checked against the pmsampsize
    # Python package (criteria 623 / 662 / 221, max R2_CS 0.603)
    r = riley_binary(0.174, 24, 0.288)
    assert r["max_r2cs"] == pytest.approx(0.6032, abs=0.0005)
    assert r["sizes"] == {"criterion1_shrinkage": 623, "criterion2_optimism": 662, "criterion3_intercept": 221}
    assert r["min_n"] == 662


def test_expected_shrinkage_inverts_criterion1():
    r = riley_binary(0.1, 10, 0.05)
    s = expected_shrinkage(r["sizes"]["criterion1_shrinkage"], 10, 0.05)
    assert s == pytest.approx(0.9, abs=0.002)


def test_r2cs_from_cstat_monotone():
    a = r2cs_from_cstat(0.65, 0.1, n_sim=200_000)
    b = r2cs_from_cstat(0.75, 0.1, n_sim=200_000)
    assert 0 < a < b < max_r2_cs(0.1)
    with pytest.raises(ValueError):
        r2cs_from_cstat(0.4, 0.1)


def test_design_effect():
    assert design_effect(2, 0.3) == pytest.approx(1.3)
    assert effective_n(660, 2, 0.5) == pytest.approx(440)
    with pytest.raises(ValueError):
        design_effect(2, 1.5)


def test_auroc_ties_and_degenerate():
    assert auroc([0, 1], [0.2, 0.8]) == 1.0
    assert auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert np.isnan(auroc([1, 1], [0.1, 0.2]))


def test_logistic_fit_matches_known_and_cluster_se():
    rng = np.random.default_rng(1)
    n = 4000
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1 + 0.8 * x)))).astype(int)
    f = logistic_fit(x, y, np.arange(n) // 2)
    assert f["coef"][0] == pytest.approx(-1, abs=0.15)
    assert f["coef"][1] == pytest.approx(0.8, abs=0.15)
    assert f["se_cluster"][1] == pytest.approx(f["se_model"][1], rel=0.2)


def test_cluster_bootstrap_and_icc():
    rng = np.random.default_rng(2)
    u = np.repeat(rng.normal(0, 2, 400), 2)
    y = (rng.random(800) < 1 / (1 + np.exp(-(u - 1)))).astype(int)
    s = rng.normal(size=800) + u
    r = cluster_bootstrap_auroc(y, s, np.arange(800) // 2, n_boot=300, seed=0)
    assert r["cluster_ci"][0] < r["auroc"] < r["cluster_ci"][1]
    assert pairwise_icc_binary(y, np.arange(800) // 2) > 0.1
    with pytest.raises(ValueError):
        pairwise_icc_binary(y[:3], np.array([0, 0, 0]))
