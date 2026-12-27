# splitrisk

[![tests](https://github.com/Decadentry/splitrisk/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/splitrisk/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25695916.svg)](https://doi.org/10.5281/zenodo.25695916)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](pyproject.toml)

**Checks for caries risk models built on split-mouth trials.** In a split-mouth trial one first permanent molar
is sealed and the contralateral molar gets fluoride varnish. The caries-control method is then randomised
within the mouth *and* can enter the risk model as a predictor, so the model gives every tooth two risks, one
under each method. `splitrisk` makes that pairing explicit and uses it.

> Research and education use only. Not a medical device, not for clinical decisions.

## Source paper

Stangvaltaite-Mouhat L, Mdala I, Klepaker IV, Wigen TI, Uhlen-Strand MM, Skudutyte-Rysstad R.
*Development of a nomogram for prediction of occlusal dentin caries in Norwegian children at risk: a 36-month
follow-up study.* BMC Oral Health 2026;26. [doi:10.1186/s12903-026-09819-w](https://doi.org/10.1186/s12903-026-09819-w)
(open access).

Children aged 6-10 years at caries risk in the Norwegian Public Dental Service took part in a practice-based
split-mouth randomised trial (NCT03315312) of sealant versus varnish. The analysis covered 330 children, 660
molars and 51 teeth with occlusal dentin caries or a restoration within 36 months. A Lasso logistic regression
picked four predictors from 15 candidate degrees of freedom: d3mft at age 5 (OR 1.09 per unit), varnish
instead of sealant (OR 2.33), initial caries grade 1-2 at baseline (OR 2.22) and fluoride toothpaste not
usually used (OR 1.44). These were combined into a nomogram and an online calculator. Reported AUROC was 0.69
(0.62-0.77), and the calibration belt showed no significant miscalibration.

Individual data are not public, so this tool works from the published summaries plus **synthetic** data
calibrated to them. It is independent code: no code from the authors was used. The authors have not reviewed
or endorsed it.

## What it does

| Module | What |
|---|---|
| `report` / `splitrisk paper` | Rebuilds the published model from Table 2 and Textbox 1. Gives the intercept three ways, checks the nomogram point scale and checks the mean risk. Also produces the paired risk grid with the risk difference over the varnish-OR CI, the expected decision analysis, the paired 2x2 table and the sample size. |
| `paired` | Paired risks, absolute benefit and NNT. Expected and observed net benefit of sealing versus varnish. **c-for-benefit with natural within-child pairs** (adapted from van Klaveren et al. 2018). Benefit calibration. McNemar tables compatible with reported counts. |
| `clustered` | AUROC (equal to the C-index for a binary outcome). Child-level versus tooth-level bootstrap CIs. Logistic fit with cluster-robust (sandwich) SEs and a separation warning. Pairwise ICC. |
| `samplesize` | Riley et al. (BMJ 2020) criteria 1-3, cross-checked against the `pmsampsize` package. C-statistic to Cox-Snell R² conversion as in Riley et al. (Stat Med 2021). Design effect for two teeth per child. |
| `simulate` | Synthetic split-mouth trials with Table-1 frequencies and an optional child random intercept. Lasso selection (CV log-loss) followed by an unpenalised refit, as in the paper. |
| `analyse` / `splitrisk analyse` | Full evaluation of a model on your own tooth-level split-mouth CSV. |

## Quickstart

```bash
pip install git+https://github.com/Decadentry/splitrisk
splitrisk predict --d3mft5 5 --grade12 1 --no-toothpaste 1   # Textbox 1 tooth: 0.22 with varnish, 0.11 with sealant
splitrisk paper --out paper.json                              # all summary-level checks
splitrisk samplesize --prevalence 0.0773 --cstat 0.69 --parameters 15 --cluster-size 2 --icc 0.13
splitrisk simulate --out trial.csv                            # one SYNTHETIC split-mouth trial (330 children)
splitrisk analyse trial.csv --out report.json                 # child bootstrap, cluster SEs, c-for-benefit, net benefit
```

`analyse` needs one row per tooth with `child_id`, `varnish` (1 = varnish, 0 = sealant), `outcome` (0/1) and
the model's predictors (`d3mft5`, `grade12`, `no_toothpaste`). You can pass your own coefficients with
`--coefs '{"d3mft5":0.09,...}'`. Children with any missing value are dropped whole, and the output reports
how many.

Reproduce everything: `pip install -e ".[dev,experiments]"`, then `python experiments/run_paper.py`,
`python experiments/run_sim.py 300` (about 4 min), `python experiments/run_demo.py`, and
`python experiments/make_figures.py`.

## Results

All numbers come from `results/paper.json` (E1, summaries only), `results/sim.json` (E2, synthetic) and
`results/demo.json` (E3, synthetic).

### E1. Rebuilding the published model

- **Intercept.** Textbox 1 (d3mft 5, grade 1-2, varnish, toothpaste not usually, probability 0.22) with the
  Table 2 ORs gives an intercept of **-3.70**. `splitrisk predict` reproduces 0.22 exactly.
- **Point scale.** The d3mft row (5 units = 2.5 points) implies 0.172 log-odds per point. On that scale Table 2
  implies 4.6 points for grade 1-2 (textbox 4.5), 4.9 for varnish (textbox **4.25**) and 2.1 for toothpaste
  (textbox 2.0). The varnish points therefore correspond to an OR of about 2.08, not 2.33. The paper labels
  textbox points as approximate. Converting 13.25 points through the same scale gives an intercept of -3.55.
- **Mean risk.** These checks use synthetic children drawn independently from the Table 1 margins. The
  intercept from the odds ratios gives a mean predicted risk of **5.9%**, and the points intercept gives 6.8%,
  against 7.7% observed. Matching 7.7% needs an intercept of -3.41, which would put the textbox tooth at 0.27.
  So Textbox 1, the rounded Table 2 ORs and the 7.7% event rate cannot all hold exactly under these
  assumptions. This is an inconsistency between rounded published summaries, not evidence against the model.
  The authors' online calculator is the reference for the exact intercept.

### E1. Same tooth, two methods

Figure: [docs/figures/paired_risk.png](docs/figures/paired_risk.png). The table uses the intercept from the
odds ratios (-3.70), with fluoride toothpaste usually used.

| d3mft at 5 | baseline | risk, sealant | risk, varnish | difference (varnish OR 1.25-4.35) | NNT |
|---|---|---|---|---|---|
| 0 | sound | 0.024 | 0.054 | 0.030 (0.006-0.073) | 33 |
| 5 | sound | 0.036 | 0.081 | 0.045 (0.009-0.105) | 22 |
| 10 | sound | 0.055 | 0.120 | 0.064 (0.013-0.147) | 16 |
| 0 | grade 1-2 | 0.052 | 0.113 | 0.061 (0.012-0.140) | 16 |
| 5 | grade 1-2 | 0.078 | 0.164 | 0.086 (0.018-0.190) | 12 |
| Textbox 1 tooth | grade 1-2, toothpaste not usually | 0.108 | 0.220 | 0.112 (0.023-0.237) | 9 |

In this model the absolute benefit of a sealant grows with baseline risk **only because the varnish OR is
constant on the logit scale**. No treatment-by-covariate interaction was estimated, so ranking teeth by
benefit is ranking them by baseline risk. The interval varies only the varnish OR over its published 95% CI.
Reading the varnish coefficient as the effect of the method relies on within-mouth randomisation. Three
things weaken that reading:

- the analysed set (330 of 409 children) was limited to children who received both methods and all three
  varnish applications;
- outcome assessment was not blinded;
- the outcome includes restorations, and the paper itself discusses a possibly lower threshold for
  restoring varnished surfaces.

### E1. Paired trial effect from the reported counts

Every patient-level row of Table 1 adds up to **46 children** with an affected tooth. With 51 affected teeth,
5 children had both teeth affected. That fixes the paired table: sealant only 12, varnish only 29, both 5,
neither 284. The within-child (conditional) odds ratio is **29/12 = 2.42**, exact McNemar p = **0.012**, and
the outcome ICC between the two teeth is 0.13. This assumes "patient level" means at least one affected tooth.
Across all 18 paired tables compatible with 17/330 and 34/330, the conditional OR ranges from 2.0 upward (it
is unbounded when no child has only a sealant-tooth lesion) and p stays below 0.025.

### E1. Decision analysis (expected, model assumed correct)

Figure: [docs/figures/decision_curve.png](docs/figures/decision_curve.png). The threshold *t* is the smallest
prevented 36-month risk that makes a sealant worth its extra burden, and net benefit is counted in lesions
prevented per tooth. The figures below use the intercept from the odds ratios, over synthetic children with
Table-1 frequencies:

- Predicted benefit is at least 0.030 for every tooth (median 0.035), so for *t* up to 0.03 "seal all" and
  "seal if predicted benefit > *t*" are the same strategy.
- At *t* = 0.05, "seal all" has net benefit -0.006, while model-guided sealing (26% of teeth) has +0.006.
- With the rate-matched intercept, benefits are larger: mean 0.057, and "seal all" stays positive up to
  *t* = 0.05.

### E1. Sample size

Using the reported C of 0.69 and 7.7% prevalence, the C-to-R² conversion gives R²_CS = 0.033.

- With 15 candidate parameters, Riley criterion 1 (shrinkage 0.9) needs **4,003 teeth (310 events)**. Times
  the two-teeth design effect (ICC 0.13, factor 1.13), that is 4,525.
- For the 4 final predictors alone, it needs 1,068 teeth (83 events).
- The study had 660 teeth with 51 events: 3.4 events per candidate parameter. The expected uniform shrinkage
  at n = 660 is 0.60 for 15 parameters and 0.85 for 4.
- With the validation C-index of 0.67, the requirements rise to 5,080 and 1,355.

### E2. What 330 children can show (synthetic)

Each scenario ran 300 trials. Each trial had 330 children, about 51 events and 15 candidate features, with
data generated from the rebuilt model. Each trial went through Lasso (10-fold CV on log-loss) and a refit.
See [docs/figures/simulation.png](docs/figures/simulation.png).

| | no child effect | child random intercept SD 1 |
|---|---|---|
| Lasso selected nothing | 12% | 14% |
| all 4 true predictors selected | 28% | 23% |
| exactly the 4 true predictors | 0.3% | 0.3% |
| varnish selected | 83% | 81% |
| apparent AUROC, median (95% range)* | 0.72 (0.63-0.79) | 0.71 (0.61-0.78) |
| AUROC of the fitted model in new data* | 0.62 (0.56-0.65) | 0.61 (0.55-0.65) |
| AUROC of the true covariate model in new data | 0.66 | 0.66 |
| optimism (apparent - new data)* | 0.10 (0.01-0.18) | 0.10 (0.01-0.18) |
| true model's AUROC within one 330-child sample | 0.66 (0.58-0.73) | 0.65 (0.57-0.73) |

\* Among trials where Lasso selected at least one feature.

Even the true model's AUROC moves between 0.58 and 0.73 from one sample of this size to another, which is
about the width of the paper's CI. The optimism implied by the paper (0.69 apparent vs 0.67 validated, about 0.02) is much smaller than the
true optimism simulated here (0.10). This suggests, but does not show, that the Lasso
selection was not repeated inside each bootstrap sample. In the simulation, CV folds are split by tooth.

### E3. Split-mouth evaluation (synthetic)

The data were generated with a child random intercept (SD 1). The model evaluated is the published ORs with
the intercept matched to 7.7%; it predicts a mean risk of 0.0775 against an observed 0.0773 in a population of
200,000 synthetic children.

- **c-for-benefit.** Using the natural pairs, with prediction p(varnish tooth | varnish) - p(sealant tooth |
  sealant), c-for-benefit is 0.57 in the large population. In trials of 330 children the median is 0.58
  (95% range 0.47-0.67), and 7% of trials fall below 0.5. Benchmarks: the same model *without* its
  treatment term reaches 0.56 (trials 0.48-0.64), and the data-generating risks including the child
  effect reach 0.62 (0.51-0.71). Most of the statistic therefore comes from predicting *which* of the two
  teeth develops caries (they can differ in baseline grade), not from benefit heterogeneity.
- **Net benefit.** In the large population, observed within-child net benefit at *t* = 0.06 is -0.006 for
  "seal all" and +0.004 for model-guided sealing. In single 330-child trials, model-guided sealing beat the
  better default strategy in only 40-46% of trials at *t* 0.04-0.08.

## Limitations

- No individual data. The rebuild depends on rounded ORs and an approximate textbox example. The covariate
  joint distribution is synthetic: margins come from Table 1 and are assumed independent, with a
  negative-binomial d3mft.
- The simulation treats the Table 2 ORs as the true effects (child-conditional when SD u > 0). Real predictor
  effects, correlations and missing-data patterns are unknown.
- Benefit heterogeneity in the rebuilt model is a consequence of the constant-OR assumption. Real
  heterogeneity needs interaction terms or the PATH approaches (Kent et al. 2020).
- Not a reproduction of the paper's Stata analysis. The tool does not use the calibration belt or a robust
  variance estimator for the nomogram.

## Intended use

Teaching and methods research on risk models from split-mouth or other paired designs, and planning the
sample size of new caries prediction studies. Not for treatment decisions on individual children.

## How to cite

Boustani Hezarani H. *splitrisk: checks for caries risk models built on split-mouth trials* (v1.0.0). Decadentry, 2026.
Software [doi:10.5281/zenodo.25695916](https://doi.org/10.5281/zenodo.25695916) (all versions: 10.5281/zenodo.25695915);
technical note [doi:10.5281/zenodo.25695932](https://doi.org/10.5281/zenodo.25695932). Please also cite the source paper
(doi:10.1186/s12903-026-09819-w).

## References

- Stangvaltaite-Mouhat L et al. BMC Oral Health 2026. doi:10.1186/s12903-026-09819-w
- Riley RD et al. Calculating the sample size required for developing a clinical prediction model. BMJ 2020;368:m441. doi:10.1136/bmj.m441
- Riley RD, Van Calster B, Collins GS. A note on estimating the Cox-Snell R² from a reported C statistic (AUROC). Stat Med 2021. doi:10.1002/sim.8806
- van Klaveren D et al. The proposed 'concordance-statistic for benefit'. J Clin Epidemiol 2018. doi:10.1016/j.jclinepi.2017.10.021
- Vickers AJ, Elkin EB. Decision curve analysis. Med Decis Making 2006. doi:10.1177/0272989X06295361
- Vickers AJ, Kattan MW, Sargent DJ. Method for evaluating prediction models that apply the results of randomized trials to individual patients. Trials 2007. doi:10.1186/1745-6215-8-14
- Kent DM et al. The PATH statement. Ann Intern Med 2020. doi:10.7326/M18-3667
- Tibshirani R. Regression shrinkage and selection via the lasso. J R Stat Soc B 1996. doi:10.1111/j.2517-6161.1996.tb02080.x
- Steyerberg EW et al. Prognostic modelling with logistic regression analysis in small data sets. Stat Med 2000. doi:10.1002/(SICI)1097-0258(20000430)19:8<1059::AID-SIM412>3.0.CO;2-0

## Acknowledgement

Built on the open-access work of Stangvaltaite-Mouhat and colleagues (Oral Health Centre of Expertise in
Eastern Norway, University of Oslo). Code licence MIT, © Hossein Boustani Hezarani / Decadentry.
