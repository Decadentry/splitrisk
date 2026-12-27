"""E2: synthetic split-mouth trials calibrated to Table 1 (330 children, ~51 events): Lasso + refit
optimism, selection stability, AUROC spread -> results/sim.json. Synthetic data only.

'optimism' = apparent AUROC minus AUROC of the same fitted model in a large new synthetic sample (the
true optimism, not a bootstrap estimate). Replicates where the Lasso selects nothing give an
intercept-only model (AUROC 0.5); summaries are given for all replicates and for non-empty selections.
With sigma_u > 0 the Table 2 ORs act as child-conditional effects."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splitrisk import paper as P  # noqa: E402
from splitrisk import simulate as S  # noqa: E402
from splitrisk.clustered import auroc  # noqa: E402
from splitrisk.model import LogisticModel  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
N_EXT = 20000


def q(x, qs=(0.025, 0.5, 0.975)):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return {str(k): float(np.quantile(x, k)) for k in qs} | {"n": int(len(x))}


base = LogisticModel.from_odds_ratios(P.ODDS_RATIOS)
res = {"reps": REPS, "n_children": P.N_CHILDREN, "n_external_children": N_EXT, "scenarios": {}}
for sigma in (0.0, 1.0):
    t0 = time.time()
    model = base.with_intercept(S.calibrate_intercept(base, sigma))
    ext = S.generate_trial(model, N_EXT, sigma, np.random.default_rng(12345))
    reps = [S.replicate(model, sigma, P.N_CHILDREN, ext, 1000 + r) for r in range(REPS)]
    sel = Counter(f for r in reps for f in r["selected"])
    exact4 = sum(set(r["selected"]) == set(S.TRUE_PREDICTORS) for r in reps)
    has4 = sum(set(S.TRUE_PREDICTORS) <= set(r["selected"]) for r in reps)
    res["scenarios"][f"sigma_u={sigma}"] = {
        "intercept": model.intercept,
        "external_event_rate": float(ext["outcome"].mean()),
        "true_risk_external_auroc_incl_child_effect": auroc(ext["outcome"], ext["true_risk"]),
        "fixed_part_external_auroc": auroc(ext["outcome"], ext["fixed_risk"]),
        "events": q([r["events"] for r in reps]),
        "selection_frequency": {f: sel.get(f, 0) / REPS for f in S.FEATURES},
        "share_selected_exactly_true4": exact4 / REPS,
        "share_selected_all_true4": has4 / REPS,
        "n_selected": q([len(r["selected"]) for r in reps]),
        "apparent_auroc": q([r["apparent_auroc"] for r in reps]),
        "external_auroc": q([r["external_auroc"] for r in reps]),
        "optimism": q([r["apparent_auroc"] - r["external_auroc"] for r in reps]),
        "true_model_auroc_in_dev_sample": q([r["true_model_auroc_dev"] for r in reps]),
        "share_empty_selection": sum(len(r["selected"]) == 0 for r in reps) / REPS,
        "nonempty_apparent_auroc": q([r["apparent_auroc"] for r in reps if r["selected"]]),
        "nonempty_external_auroc": q([r["external_auroc"] for r in reps if r["selected"]]),
        "nonempty_optimism": q([r["apparent_auroc"] - r["external_auroc"] for r in reps if r["selected"]]),
        "fixed_part_auroc_in_dev_sample": q([r["fixed_part_auroc_dev"] for r in reps]),
        "varnish_or": q([r["varnish_or"] for r in reps]),
        "varnish_selected": sum(r["varnish_or"] is not None for r in reps) / REPS,
        "calibration_slope_external": q([r["calibration_slope_ext"] for r in reps]),
        "share_separation_abs_coef_gt_8": sum(r["max_abs_coef"] > 8 for r in reps) / REPS,
        "seconds": time.time() - t0,
    }
    print(sigma, json.dumps(res["scenarios"][f"sigma_u={sigma}"]["external_auroc"]), time.time() - t0, flush=True)
out = Path(__file__).resolve().parents[1] / "results" / "sim.json"
out.write_text(json.dumps(res, indent=1))
print("wrote", out)
