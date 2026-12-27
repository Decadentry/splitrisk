"""Command line interface: ``splitrisk paper|predict|samplesize|analyse|simulate``."""

from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import pandas as pd

from . import paper as P
from .model import LogisticModel


def _model(intercept: str | float) -> LogisticModel:
    from .report import rebuild

    if isinstance(intercept, str):
        rb = rebuild()
        key = {"textbox": "intercept_from_textbox_odds_ratios", "points": "intercept_from_textbox_points", "rate": "intercept_for_overall_rate_7.7pct"}[intercept]
        intercept = rb[key]
    return LogisticModel(intercept=float(intercept), coefs={k: math.log(v) for k, v in P.ODDS_RATIOS.items()})


def _intercept_arg(value: str):
    if value in ("textbox", "points", "rate"):
        return value
    try:
        v = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("intercept must be textbox, points, rate or a number") from exc
    if not math.isfinite(v):
        raise argparse.ArgumentTypeError("intercept must be finite")
    return v


def _clean(obj):
    """Recursively replace non-finite floats with None so the output is strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _dump(obj, path: str | None) -> None:
    text = json.dumps(_clean(obj), indent=1, allow_nan=False, default=str)
    if path:
        with open(path, "w") as fh:
            fh.write(text)
        print(f"wrote {path}")
    else:
        print(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splitrisk", description="Checks for caries risk models built on split-mouth trials. Research and education use only; not a medical device.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("paper", help="summary-level checks of the published nomogram (Stangvaltaite-Mouhat et al. 2026)")
    s.add_argument("--out", help="write JSON here")

    s = sub.add_parser("predict", help="paired risks (sealant vs varnish) for one tooth profile")
    s.add_argument("--d3mft5", type=float, required=True, help="d3mft at age 5 years (0-20)")
    s.add_argument("--grade12", type=int, choices=(0, 1), default=0, help="1 = initial caries (grade 1-2) at baseline")
    s.add_argument("--no-toothpaste", type=int, choices=(0, 1), default=0, help="1 = fluoride toothpaste not usually used")
    s.add_argument("--intercept", type=_intercept_arg, default="textbox", help="textbox | points | rate | number (default textbox: reproduces Textbox 1)")

    s = sub.add_parser("samplesize", help="Riley et al. minimum sample size for a binary-outcome model")
    s.add_argument("--prevalence", type=float, required=True)
    s.add_argument("--cstat", type=float, required=True)
    s.add_argument("--parameters", type=int, required=True)
    s.add_argument("--cluster-size", type=float, default=1.0)
    s.add_argument("--icc", type=float, default=0.0)

    s = sub.add_parser("analyse", help="evaluate the rebuilt (or your) model on tooth-level split-mouth CSV data")
    s.add_argument("csv")
    s.add_argument("--intercept", type=_intercept_arg, default="rate", help="textbox | points | rate | number (default rate: matches the 7.7%% event rate)")
    s.add_argument("--coefs", help='JSON of log-odds coefficients, e.g. {"d3mft5":0.086,...}; default: the published model')
    s.add_argument("--child", default="child_id")
    s.add_argument("--outcome", default="outcome")
    s.add_argument("--treatment", default="varnish")
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--out")

    s = sub.add_parser("simulate", help="write one synthetic split-mouth trial calibrated to the paper (CSV)")
    s.add_argument("--children", type=int, default=P.N_CHILDREN)
    s.add_argument("--sigma-u", type=float, default=1.0, help="SD of the child random intercept (log-odds)")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    try:
        if a.cmd == "paper":
            from .report import paper_report

            _dump(paper_report(), a.out)
        elif a.cmd == "predict":
            from .paired import paired_risks

            if not 0 <= a.d3mft5 <= 20:
                raise ValueError("--d3mft5 must lie in 0-20 (the nomogram's range)")
            m = _model(a.intercept)
            r = paired_risks(m, {"d3mft5": a.d3mft5, "grade12": a.grade12, "no_toothpaste": a.no_toothpaste})
            from .paired import benefit_interval

            lo, hi = benefit_interval(r["risk_reference"], *P.OR_CI["varnish"])
            note = ("36-month risk of occlusal dentin caries on one first permanent molar under each method (rebuilt published model; assumes a constant varnish OR, "
                    "no interaction estimated). risk_difference_or_ci varies only the varnish OR over its published 95% CI. Research and education use only.")
            _dump({"intercept": m.intercept, **r, "risk_difference_or_ci": [lo, hi], "note": note}, None)
        elif a.cmd == "samplesize":
            from .samplesize import design_effect, r2cs_from_cstat, riley_binary

            if not 0 < a.prevalence < 1:
                raise ValueError("--prevalence must lie in (0, 1)")

            r2 = r2cs_from_cstat(a.cstat, a.prevalence)
            res = riley_binary(a.prevalence, a.parameters, r2)
            de = design_effect(a.cluster_size, a.icc)
            res["design_effect"] = de
            res["min_n_clustered"] = math.ceil(res["min_n"] * de)
            _dump(res, None)
        elif a.cmd == "analyse":
            from .analyse import analyse_split_mouth

            df = pd.read_csv(a.csv)
            m = _model(a.intercept)
            if a.coefs:
                try:
                    raw = json.loads(a.coefs)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"--coefs is not valid JSON: {exc}") from exc
                if not isinstance(raw, dict) or not raw:
                    raise ValueError("--coefs must be a JSON object of name: log-odds coefficient")
                m = LogisticModel(intercept=m.intercept, coefs={str(k): float(v) for k, v in raw.items()})
            _dump(analyse_split_mouth(df, m, treatment=a.treatment, child=a.child, outcome=a.outcome, n_boot=a.n_boot), a.out)
        elif a.cmd == "simulate":
            from .simulate import calibrate_intercept, generate_trial

            base = LogisticModel.from_odds_ratios(P.ODDS_RATIOS)
            m = base.with_intercept(calibrate_intercept(base, a.sigma_u))
            df = generate_trial(m, a.children, a.sigma_u, np.random.default_rng(a.seed))
            df.to_csv(a.out, index=False)
            print(f"wrote {a.out} ({len(df)} teeth, {int(df['outcome'].sum())} events; SYNTHETIC)")
    except KeyError as exc:
        print(f"splitrisk: error: {exc.args[0] if exc.args else exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        print(f"splitrisk: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
