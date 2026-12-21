"""Experimental constants (Table 4 of the manuscript and the reproducibility supplement)."""
import numpy as np

# ---------------------------------------------------------------- data
PREDICTORS = [
    "age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height",
    "weight", "bmi", "family_diabetes", "hypertensive", "family_hypertension", "stroke",
]
LABEL_COLUMNS = ["diabetic", "cardiovascular_disease"]
LABEL_NAMES = ["diabetes", "cvd"]

# ---------------------------------------------------------------- validation
CV_SEED = 2026                 # outer RepeatedStratifiedKFold
N_SPLITS = 3                   # outer folds per repetition
N_REPEATS = 2                  # repetitions -> 6 outer folds
FOLD_SEEDS = [11, 12, 13, 14, 15, 16]   # inner split, SSA, SMOTE and classifier seed of each outer fold

# share of each outer training fold
INNER_FRACTIONS = {"model_fitting": 0.55, "ssa_fitness": 0.15, "calibration": 0.15, "threshold": 0.15}

# ---------------------------------------------------------------- SSA
SSA_POPULATION = 6
SSA_ITERATIONS = 5             # 6 x 5 = 30 candidate evaluations per independent search
SSA_BUDGETS = {12: (4, 3), 30: (6, 5)}   # candidates -> (population, iterations), Table 21
FEATURE_THRESHOLD = 0.5        # a feature is selected when its position exceeds this value

# ---------------------------------------------------------------- resampling, calibration, thresholds
SMOTE_K = 5
THRESHOLD_GRID = np.linspace(0.005, 0.95, 190)
FIXED_THRESHOLD = 0.5
ECC_CHAINS = 4                 # chains in Ensemble Classifier Chains

# ---------------------------------------------------------------- statistics
ALPHA = 0.05
TEST_TRAIN_RATIO = 1 / (N_SPLITS - 1)   # n_test / n_train = 1/2 for 3-fold CV

CLASSIFIERS = ["SVM", "KNN", "RF"]
STRATEGIES = ["BR", "CBR", "CC", "LP", "ECC"]

# ---------------------------------------------------------------- evaluation designs (Section 4.7.1)
# design name -> (folds per repetition, repetitions); 3x2 is the main design, 5x5 the sensitivity design
CV_DESIGNS = {"3x2": (3, 2), "5x5": (5, 5)}
DESIGN_FOLD_SEEDS = {"3x2": FOLD_SEEDS, "5x5": list(range(101, 126))}


def test_train_ratio(design="3x2"):
    """n_test / n_train of k-fold cross-validation: 1 / (k - 1)."""
    k = CV_DESIGNS[design][0]
    return 1 / (k - 1)


# ---------------------------------------------------------------- matched random search (Section 3.7.1)
# search seed = outer-fold seed + offset; offset 0 reproduces the single search of the main analysis
SEARCH_SEED_OFFSETS = (0, 1000, 2000)
RANDOM_SEARCH_CONFIGS = [("SVM", "CC"), ("RF", "BR"), ("SVM", "BR"), ("KNN", "BR")]

# ---------------------------------------------------------------- discrimination, calibration and power
N_BOOT = 2000                  # patient-level bootstrap resamples
CALIBRATION_BINS = 10          # equal-count bins of the reliability plots
TARGET_POWER = 0.80            # power used for the minimum detectable difference
CLINICAL_DIFFERENCE = 0.05     # difference whose detection power is reported
FIGURE_CONFIGS = [("SVM", "CC"), ("KNN", "CC"), ("RF", "CC")]   # Figures 6-8

# predictor sets for the sensitivity analysis on outcome-related predictors
SENSITIVITY_SETS = {
    "S0_full": [],
    "S1_no_glucose": ["glucose"],
    "S2_no_glucose_htn_stroke": ["glucose", "hypertensive", "stroke"],
    "S3_no_glucose_htn_stroke_bp": ["glucose", "hypertensive", "stroke", "systolic_bp", "diastolic_bp"],
}
