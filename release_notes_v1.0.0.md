splitrisk v1.0.0 - first public release.

Checks for caries risk models built on split-mouth trials (one molar sealed, the contralateral molar varnished).

- `report` / `splitrisk paper`: rebuild of the published nomogram of Stangvaltaite-Mouhat et al. (BMC Oral Health 2026, doi:10.1186/s12903-026-09819-w) from Table 2 and Textbox 1; point-scale and mean-risk checks; paired risk grid; expected decision analysis; paired 2x2 table identified from Table 1 counts (conditional OR 29/12 = 2.42, exact McNemar p = 0.012); Riley sample size
- `paired`: paired risks, absolute benefit, NNT, expected and observed net benefit, c-for-benefit with natural within-child pairs, benefit calibration
- `clustered`: child-level bootstrap AUROC, cluster-robust logistic SEs, pairwise ICC
- `samplesize`: Riley et al. criteria (cross-checked with pmsampsize) and C-to-R2 conversion
- `simulate`: Table-1-calibrated synthetic split-mouth trials with Lasso + refit
- CLI: `splitrisk paper | predict | samplesize | analyse | simulate`
- 27 tests; technical note attached (docs/technical_note.pdf)

No patient data; synthetic data only. Research and education use only; not a medical device.
