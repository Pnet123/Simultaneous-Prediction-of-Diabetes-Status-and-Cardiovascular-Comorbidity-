# SSA-SMOTE multi-label classification of recorded diabetes status and cardiovascular comorbidity (DiaBD_A)

Source code for the manuscript

> **SSA-Optimized Machine Learning for Simultaneous Classification of Recorded Diabetes Status and Cardiovascular Comorbidity Flags with a Conceptual Cloud-Based IoMT Architecture**
> Abikoye O. C., Awotunde J. B., Folorunso S. O., Usman-Hamza F. E., Abdulraheem M., Adebayo P. O., Oladipo I. D., Olarinoye J. K.

The code implements the leakage-controlled evaluation framework of the paper:
- Salp Swarm Algorithm (SSA) for joint feature selection and hyperparameter optimisation.
- Training-only SMOTE.
- Five multi-label strategies (BR, CBR, CC, LP, ECC) with SVM, k-NN and Random Forest.
- Independent sigmoid calibration and disease-specific threshold selection.
- Repeated stratified cross-validation, with Nadeau–Bengio corrected statistics and Holm–Bonferroni adjustment.

It also implements every analysis added in the revision:
- The ablation under repeated 5 × 5 cross-validation and the power (minimum detectable difference) analysis.
- A matched random-search baseline with three search seeds per fold.
- Out-of-fold AUROC and average precision with patient-level bootstrap intervals.
- Per-label calibration (Brier score, calibration slope, calibration-in-the-large, reliability plots).
- The sensitivity analysis excluding glucose, hypertension and stroke.

The conceptual IoMT architecture described in the paper is not implemented here. All experiments use static records.

## Repository layout

```
src/diabd_ssa/
  config.py          constants: seeds, designs, partitions, SSA budget, grids (Table 4)
  data.py            loading DiaBD_A, outer folds, inner partitions
  models.py          SVM / k-NN / RF, SSA search spaces, conventional defaults
  strategies.py      BR, CBR, CC, LP, ECC (+ training-only SMOTE)
  ssa.py             Salp Swarm Algorithm, matched random search, feature-mask decoding
  pipeline.py        one outer fold: inner split -> search -> refit -> calibration -> thresholds -> metrics
  metrics.py         multi-label metrics, Brier score, search fitness (Macro-AP)
  stats.py           Nadeau–Bengio CI and corrected t-test, Holm, label dependence, relative change
  bootstrap.py       patient-level bootstrap intervals for disease-specific F1 (Table 20)
  discrimination.py  out-of-fold AUROC / AP with bootstrap CIs; calibration slope, CITL, reliability bins
  power.py           power and minimum detectable difference of the corrected paired t-test
  experiments.py     experiment definitions, parallel and resumable runner with a shared cache
  tables.py          main and supplementary tables (CSV + Markdown)
  analysis.py        revision tables: 5 x 5 ablation, design sensitivity, random search, AUROC/AP, calibration
  figures.py         Figures 2 and 6-10 (PNG, 400 dpi)
scripts/
  run_experiments.py   run the experiments
  make_tables.py       build all tables from results/
  make_figures.py      draw the figures from results/ and results/tables/
  run_all.sh           all three steps
tests/test_pipeline.py fast checks (pytest)
data/                  place DiaBD_A.csv here (not redistributed, see data/README.md)
results/               created by the scripts (git-ignored)
```

## Installation

Python ≥ 3.10.

```bash
git clone [GitHub URL] && cd diabd-ssa-multilabel
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                          # optional: makes `import diabd_ssa` available everywhere
pytest -q                                                 # about 30 s
```

## Data

Download *DiaBD: A Diabetes Dataset for Enhanced Risk Analysis and Research in Bangladesh* from Mendeley Data
(DOI [10.17632/m8cgwxs9s6](https://data.mendeley.com/datasets/m8cgwxs9s6/2)) and save the CSV as
`data/DiaBD_A.csv`. See `data/README.md` for the expected columns and checks.

## Reproducing the results

```bash
python scripts/run_experiments.py --data data/DiaBD_A.csv --experiments all --quick   # smoke test (2 x 2 search)
bash scripts/run_all.sh data/DiaBD_A.csv -1                                          # full reproduction
```

`--experiments` accepts any of `ablation ablation_5x5 main budget sensitivity random_search` (default `all`), and
`--n-jobs` sets the number of parallel workers. Each (configuration, predictor set, design, fold) result is cached in
`results/_cache/` as two files:
- JSON: metrics, selected features, hyperparameters, thresholds, partition sizes, search and seed.
- NPZ: test-fold labels, calibrated and raw probabilities, and the search's best-so-far fitness history.

Interrupted runs resume, and configurations shared between experiments are computed once.

| Experiment | Configurations | Outer folds | Candidate evaluations |
|---|---|---|---|
| `ablation` | 3 classifiers × {conventional, SSA, SMOTE, SSA-SMOTE}, BR | 6 (3 × 2) | 36 searches × 30 |
| `ablation_5x5` | the same 12 configurations | 25 (5 × 5) | 150 searches × 30 |
| `main` | 3 classifiers × 5 strategies, SSA-SMOTE | 6 | 90 searches × 30 |
| `budget` | `main` with 12 (4 × 3) and 30 (6 × 5) candidates | 6 | adds 90 × 12 |
| `sensitivity` | SSA-SVM-CC and SSA-RF-BR × 4 predictor sets | 6 | 48 searches × 30 |
| `random_search` | SVM-CC, RF-BR, SVM-BR, k-NN-BR × {untuned, SSA, random search}, SMOTE; 3 search seeds | 6 | 144 searches × 30 |

On a two-core machine, the full `all` run takes several hours. `ablation_5x5` and `random_search` account for most of the time.

## Tables (`results/tables/`, CSV + Markdown)

| File | Manuscript |
|---|---|
| `table05_label_dependence` | Table 5: Pearson/phi, χ² (uncorrected), Cramér's V, mutual information |
| `table06_ablation_aggregate` | Table 6: conventional, SSA, SMOTE and SSA-SMOTE classifiers vs all-negative baseline |
| `table07-12_relative_changes` | Tables 7–12: percentage changes for the four component contrasts |
| `table13_strategies_threshold_metrics` | Table 13: five strategies, subset accuracy … micro-recall |
| `table14_balanced_accuracy_ap_mcc` | Table 14: macro balanced accuracy, Macro-AP, macro MCC |
| `table16_fixed_vs_optimised_thresholds` | Table 16: Micro-F1 at 0.5 vs optimised thresholds |
| `table17_aggregate_performance`, `table18_additional_metrics` | Tables 17–18 |
| `table19_micro_f1_corrected_ci` | Table 19: Micro-F1 with Nadeau–Bengio corrected 95% CI |
| `table20_disease_specific_f1`, `table20b_f1_bootstrap_intervals` | Table 20: diabetes and CVD F1, unclipped corrected and patient-level bootstrap CIs |
| `table21_budget_12_vs_30` | Table 21: paired comparison of search budgets |
| `table22_mean_thresholds` | Table 22: mean optimised thresholds (and ranges over folds) |
| `table23_brier_scores` | Table 23: Brier scores before and after calibration |
| `table24_outcome_label_characteristics` | Table 24: label prevalence, hypertension flag vs blood pressure, glucose |
| `table25-26_sensitivity_performance`, `table27_sensitivity_paired_differences` | Tables 25–27: predictor sets S0–S3 |
| `supp_feature_selection_frequency` | Table 28: folds in which SSA retained each predictor |
| `table29_ablation_corrected_tests` | Table 29: corrected paired Micro-F1 tests, Holm-adjusted (3 × 2) |
| `ablation_tests_3x2_all_metrics` | Table 29 extended to Macro-AP and disease-specific F1 |
| `table30_ablation_5x5` | Table 30: ablation under 5 × 5 CV (n_test/n_train = 1/4) |
| `table31_design_sensitivity_mde` (+ `_summary`) | Table 31: minimum detectable difference and power for 0.05 |
| `table32_ssa_vs_random_search` | Table 32: SSA minus matched random search |
| `table33_untuned_random_ssa` | Table 33: untuned, random search and SSA; validation–test gap |
| `table34_tuned_vs_untuned` | Table 34: tuned minus untuned (Macro-AP, Micro-F1) |
| `table36_ablation_component_averages` | Table 36: average performance of the four components |
| `supp_auroc_ap_bootstrap_all_configs` | AUROC and AP with bootstrap CIs, all 15 configurations (Figures 6–7) |
| `calibration_before_after` | Brier, slope, calibration-in-the-large and mean prediction before/after calibration |
| `supp_search_seed_variability` | SD of Micro-F1 across search seeds; folds in which seeds chose different subsets |
| `supp_*` | partition sizes, per-fold selections, subset frequency, seeds, software versions |

Table 35 (comparison with published studies) is compiled from the literature and is not computed.

## Figures (`results/figures/`)

| File | Manuscript |
|---|---|
| `figure02_ablation_micro_f1` | Mean Micro-F1 of the four ablation configurations |
| `figure06_roc_curves` | ROC curves of SSA-SVM/k-NN/RF-CC, AUROC [95% bootstrap CI] |
| `figure07_precision_recall_curves` | Precision–recall curves with prevalence lines, AP [95% CI] |
| `figure08_calibration_plots` | Per-label reliability plots before and after sigmoid calibration |
| `figure09_design_sensitivity` | Detectable difference under 3 × 2 and 5 × 5 CV |
| `figure10_convergence` | Best-so-far validation Macro-AP of SSA and random search |

## Methodological settings

| Setting | Value |
|---|---|
| Outer validation | RepeatedStratifiedKFold, 3 folds × 2 repetitions, seed 2026, stratified on the joint label combination |
| Sensitivity design | 5 folds × 5 repetitions, same seed and stratification; fold seeds 101–125 |
| Inner partitions | model fitting 55 %, SSA fitness 15 %, calibration 15 %, threshold validation 15 % (stratified) |
| Seeds | outer folds 1–6 use seeds 11–16 for inner splits, search, SMOTE and classifiers |
| SSA | 6 salps × 5 iterations (30 evaluations); c₁ = 2·exp[−(4t/L)²]; feature selected if position > 0.5 |
| Random search | 30 uniform candidates in the same encoding and bounds; the first 6 equal the initial SSA population |
| Search seeds | fold seed + {0, 1000, 2000} in `random_search`; offset 0 equals the single search of the main analysis |
| Fitness | Macro-AP = (AP diabetes + AP CVD) / 2 on the fitness subset |
| SVM space | RBF; log₁₀ C ∈ [−2, 3], log₁₀ γ ∈ [−4, 1] |
| k-NN space | k ∈ [3, 51], Minkowski p ∈ {1, 2} |
| RF space | trees ∈ [50, 300], max depth ∈ [3, 20], min samples per leaf ∈ [1, 10] |
| Conventional / untuned | scikit-learn defaults, all 13 predictors |
| Class weighting | none (imbalance handled by SMOTE only) |
| SMOTE | k = 5 (reduced for tiny classes), to 1:1, on model-fitting data only; per label (LP: per label combination) |
| Scaling | Min–Max fitted on training data |
| CC / ECC | CC: diabetes → CVD; ECC: 4 bootstrap chains with alternating label orders, averaged |
| CBR | BR with 3-fold internal sigmoid calibration (CalibratedClassifierCV) of each base model |
| LP | multiclass over label combinations; P(label) = sum of class probabilities containing the label |
| Calibration | independent Platt (sigmoid) per label on the calibration subset |
| Thresholds | per label, maximising F1 on the threshold subset over 190 values in [0.005, 0.95] |
| Statistics | Nadeau–Bengio corrected CI and t-test, n_test/n_train = 1/(k − 1), Holm–Bonferroni |
| Bootstrap | 2,000 patient resamples stratified by label combination, same draw for all repetitions, models fixed |
| Calibration measures | Brier; slope of logistic regression on logit p; calibration-in-the-large with slope fixed at 1; 10 equal-count bins with Wilson 95% CIs |
| Power | exact non-central t with the corrected variance; 80% power, α = 0.05 (and α/12 for the strictest Holm step) |

**Small numbers of CVD positives.** Each outer training fold contains 40 of the 60 CVD-positive records. With the
partition proportions above, the threshold-validation subset holds only 5–6 of them (about 7 under 5 × 5 CV). CVD
thresholds and calibration therefore vary widely across folds. `supp_partition_sizes` and
`table22_mean_thresholds` report this, and it is the main reason for the large detectable differences in Table 31.

## Relation to the manuscript's numbers

Tables 20, 24–28 and 30–34, and Figures 6–10, come from this code. The other main tables (2–19, 21–23, 29, 36)
were produced with the authors' original scripts. The manuscript (Section 4.6.5) reports where the two differ. For
example, Micro-F1 of SSA-SVM-CC is 0.3636 in Table 17 and 0.2836 here, while diabetes F1 is 0.4095 versus 0.4065.
The 5 × 5 fold seeds and the search-seed offsets are the values in `config.py`. Change them to match other runs.

## Outcome definitions

Physician teams assigned the diabetes label, but the data descriptor does not report their criteria. The CVD, stroke
and hypertension variables are recorded history flags. Results therefore describe **retrospective classification of
recorded status**, not prediction of future disease. See `table24_outcome_label_characteristics` and the
`sensitivity` experiment.

## Citation

See `CITATION.cff`. Please also cite the dataset:
Prama T. T., Rahman M. J., Zaman M., Sarker F., Mamun K. A. (2025). DiaBD: A diabetes dataset for enhanced risk
analysis and research in Bangladesh. *Data in Brief*, 61, 111746.

## License

Code: MIT (see `LICENSE`). The dataset is distributed by its authors under its own licence and is not included.
