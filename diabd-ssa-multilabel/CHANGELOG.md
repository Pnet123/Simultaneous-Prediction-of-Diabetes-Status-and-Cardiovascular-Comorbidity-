# Changelog

## 1.1.0 (revision)
- `random_search` experiment: untuned vs matched random search vs SSA (30 evaluations, 3 search seeds per fold),
  with paired tests, tuned-vs-untuned comparisons, seed variability and convergence curves (Tables 32–34, Figure 10).
- `ablation_5x5` experiment: the component ablation under repeated 5 × 5 cross-validation (Table 30).
- `power.py`: power and minimum detectable difference of the corrected paired t-test (Table 31, Figure 9).
- `discrimination.py`: out-of-fold AUROC and average precision with patient-level bootstrap CIs; calibration slope,
  calibration-in-the-large and reliability bins with Wilson intervals (Figures 6–8).
- `figures.py` and `scripts/make_figures.py`: Figures 2 and 6–10.
- Table 24 (outcome-label characteristics), Tables 17–18; table files renamed to the revised manuscript numbering.
- Cache keys of version 1.0.0 remain valid.

## 1.0.0
- SSA-SMOTE pipeline, ablation, main comparison, budget and sensitivity experiments; main and supplementary tables;
  patient-level bootstrap intervals for disease-specific F1.
