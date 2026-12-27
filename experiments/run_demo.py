"""E3: split-mouth evaluation on synthetic trials -> results/demo.json. SYNTHETIC data only.

Data: generated with the published ORs as child-conditional effects plus a child random intercept
(SD 1 on the log-odds scale); intercept set so that the marginal event rate is 7.7%.
Model evaluated: the published ORs with the intercept matched to the 7.7% rate (no child effect), i.e.
a covariate-only model that is close to, but not exactly, the marginal data-generating model.

(a) one full analysis of examples/synthetic_trial.csv (child-level bootstrap, cluster-robust SEs,
    c-for-benefit with within-child pairs, observed net benefit);
(b) 500 synthetic trials of 330 children: how far c-for-benefit and the observed net benefit of
    model-guided sealing scatter when the model has the right covariate effects;
(c) the same quantities in one very large synthetic trial (population values)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splitrisk import paper as P  # noqa: E402
from splitrisk.analyse import analyse_split_mouth  # noqa: E402
from splitrisk.clustered import auroc  # noqa: E402
from splitrisk.model import LogisticModel  # noqa: E402
from splitrisk.paired import c_for_benefit, child_level_benefit, observed_net_benefit  # noqa: E402
from splitrisk.simulate import calibrate_intercept, generate_trial  # noqa: E402

SIGMA = 1.0
base = LogisticModel.from_odds_ratios(P.ODDS_RATIOS)
gen = base.with_intercept(calibrate_intercept(base, SIGMA))
model = base.with_intercept(calibrate_intercept(base, 0.0))
TH = [0.02, 0.04, 0.06, 0.08]


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"2.5%": float(np.quantile(x, 0.025)), "50%": float(np.quantile(x, 0.5)), "97.5%": float(np.quantile(x, 0.975)), "n": int(len(x))}


res = {"sigma_u": SIGMA, "generating_intercept": gen.intercept, "model_intercept": model.intercept, "data": "synthetic"}
df = pd.read_csv(ROOT / "examples" / "synthetic_trial.csv")
res["example_analysis"] = analyse_split_mouth(df, model, n_boot=2000, seed=0)

nobenefit = LogisticModel(intercept=model.intercept, coefs={k: v for k, v in model.coefs.items() if k != "varnish"} | {"varnish": 0.0})


def oracle_cfb(d):
    """c-for-benefit of the data-generating risks (incl. the child effect): p(varnish tooth) - p(sealant tooth)."""
    v = d[d.varnish == 1].set_index("child_id")
    s0 = d[d.varnish == 0].set_index("child_id")
    return c_for_benefit((v.true_risk - s0.true_risk).to_numpy(), (v.outcome - s0.outcome).to_numpy())


rng = np.random.default_rng(2026)
cfb_null, cfb_oracle = [], []
cfb, auc, gain, obs_mean, pred_mean = [], [], {t: [] for t in TH}, [], []
for _ in range(500):
    d = generate_trial(gen, P.N_CHILDREN, SIGMA, rng)
    cb = child_level_benefit(d, model)
    cfb.append(c_for_benefit(cb.pred_benefit, cb.obs_benefit))
    cbn = child_level_benefit(d, nobenefit)
    cfb_null.append(c_for_benefit(cbn.pred_benefit, cbn.obs_benefit))
    cfb_oracle.append(oracle_cfb(d))
    auc.append(auroc(d.outcome, model.predict_frame(d)))
    nb = observed_net_benefit(cb.mean_tooth_benefit, cb.obs_benefit, TH).set_index("threshold")
    for t in TH:
        gain[t].append(nb.loc[t, "model_guided"] - max(nb.loc[t, "all_sealant"], 0.0))
    obs_mean.append(cb.obs_benefit.mean())
    pred_mean.append(cb.pred_benefit.mean())
res["trials_330"] = {
    "reps": 500,
    "auroc": q(auc),
    "c_for_benefit": q(cfb),
    "share_c_for_benefit_below_0.5": float(np.mean(np.asarray(cfb) < 0.5)),
    "c_for_benefit_no_treatment_term_benchmark": q(cfb_null),
    "c_for_benefit_oracle_true_risks_benchmark": q(cfb_oracle),
    "mean_observed_benefit": q(obs_mean),
    "mean_predicted_benefit": q(pred_mean),
    "observed_gain_of_guided_over_best_default": {str(t): q(v) for t, v in gain.items()},
    "share_guided_better_than_best_default": {str(t): float(np.mean(np.asarray(v) > 0)) for t, v in gain.items()},
}
big = generate_trial(gen, 200_000, SIGMA, np.random.default_rng(7))
cb = child_level_benefit(big, model)
nb = observed_net_benefit(cb.mean_tooth_benefit, cb.obs_benefit, TH)
res["population"] = {
    "children": 200_000,
    "auroc": auroc(big.outcome, model.predict_frame(big)),
    "c_for_benefit": c_for_benefit(cb.pred_benefit.to_numpy(), cb.obs_benefit.to_numpy()),
    "c_for_benefit_no_treatment_term_benchmark": (lambda c: c_for_benefit(c.pred_benefit.to_numpy(), c.obs_benefit.to_numpy()))(child_level_benefit(big, nobenefit)),
    "c_for_benefit_oracle_true_risks_benchmark": oracle_cfb(big),
    "mean_observed_benefit": float(cb.obs_benefit.mean()),
    "mean_predicted_benefit": float(cb.pred_benefit.mean()),
    "mean_predicted_risk": float(model.predict_frame(big).mean()),
    "observed_rate": float(big.outcome.mean()),
    "net_benefit_observed": nb.to_dict(orient="records"),
}
(ROOT / "results" / "demo.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("trials_330", "population")}, indent=1))
