import json

import numpy as np
import pandas as pd
import pytest

from splitrisk import paper as P
from splitrisk import simulate as S
from splitrisk.analyse import analyse_split_mouth
from splitrisk.cli import main
from splitrisk.model import LogisticModel


def test_generate_trial_shape_and_rate():
    base = LogisticModel.from_odds_ratios(P.ODDS_RATIOS)
    m = base.with_intercept(S.calibrate_intercept(base, 0.0, n_children=50_000))
    d = S.generate_trial(m, 20_000, 0.0, np.random.default_rng(0))
    assert len(d) == 40_000
    assert (d.groupby("child_id")["varnish"].sum() == 1).all()
    assert d["outcome"].mean() == pytest.approx(51 / 660, abs=0.006)
    assert d["grade12"].mean() == pytest.approx(116 / 660, abs=0.01)


def test_lasso_refit_runs():
    base = LogisticModel.from_odds_ratios(P.ODDS_RATIOS)
    m = base.with_intercept(-3.4)
    d = S.generate_trial(m, 330, 0.0, np.random.default_rng(1))
    fit = S.lasso_refit(d, seed=0, cv=5)
    assert set(fit["selected"]) <= set(S.FEATURES)


def test_cli_predict(capsys):
    assert main(["predict", "--d3mft5", "5", "--grade12", "1", "--no-toothpaste", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["risk_treatment"] == pytest.approx(0.22)
    assert main(["predict", "--d3mft5", "25"]) == 2


def test_cli_simulate_and_analyse(tmp_path, capsys):
    f = tmp_path / "t.csv"
    assert main(["simulate", "--children", "200", "--out", str(f)]) == 0
    o = tmp_path / "r.json"
    assert main(["analyse", str(f), "--n-boot", "100", "--out", str(o)]) == 0
    r = json.loads(o.read_text())
    assert r["n_children"] == 200 and "c_for_benefit" in r["benefit"]
    assert main(["analyse", str(tmp_path / "missing.csv")]) == 2


def test_analyse_rejects_bad_input():
    m = LogisticModel.from_odds_ratios(P.ODDS_RATIOS)
    df = pd.DataFrame({"child_id": [1, 1], "varnish": [0, 1], "outcome": [0, 2], "d3mft5": [1, 1], "grade12": [0, 0], "no_toothpaste": [0, 0]})
    with pytest.raises(ValueError):
        analyse_split_mouth(df, m, n_boot=10)
    with pytest.raises(KeyError):
        analyse_split_mouth(df.drop(columns="grade12"), m, n_boot=10)


def test_cli_samplesize(capsys):
    assert main(["samplesize", "--prevalence", "0.0773", "--cstat", "0.69", "--parameters", "4"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["min_n"] > 660


def test_strict_json_and_input_errors(tmp_path, capsys):
    from splitrisk.cli import _clean

    assert _clean({"a": float("nan"), "b": [float("inf"), 1.0]}) == {"a": None, "b": [None, 1.0]}
    f = tmp_path / "t.csv"
    assert main(["simulate", "--children", "150", "--seed", "3", "--out", str(f)]) == 0
    capsys.readouterr()
    assert main(["analyse", str(f), "--n-boot", "0"]) == 2
    assert main(["analyse", str(f), "--coefs", "[1]"]) == 2
    assert main(["simulate", "--children", "0", "--out", str(tmp_path / "e.csv")]) == 2
    assert main(["simulate", "--out", str(tmp_path / "no" / "x.csv")]) == 2


def test_analyse_nan_child_dropped_and_no_treatment_term():
    m = LogisticModel.from_odds_ratios(P.ODDS_RATIOS, intercept=-3.4)
    d = S.generate_trial(m, 300, 0.0, np.random.default_rng(4))
    d.loc[0, "d3mft5"] = np.nan
    d["outcome"] = d["outcome"].astype(bool)
    r = analyse_split_mouth(d, m, n_boot=50)
    assert r["dropped_incomplete"] == {"rows": 2, "children": 1}
    assert "c_for_benefit" in r["benefit"]
    m2 = LogisticModel(intercept=-3.4, coefs={"d3mft5": 0.08, "grade12": 0.8})
    r2 = analyse_split_mouth(d, m2, n_boot=50)
    assert "skipped" in r2["benefit"]
