"""Loading DiaBD_A and building the outer and inner partitions."""
import math
from fractions import Fraction

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from . import config as C


def load_diabd(path, predictors=None):
    """Return (X DataFrame, Y int array of shape (n, 2)) from the DiaBD_A CSV.

    Gender is encoded Male = 1, Female = 0; the diabetes label Yes/No is encoded 1/0.
    The two outcome columns are never part of X.
    """
    df = pd.read_csv(path)
    missing = [c for c in C.PREDICTORS + C.LABEL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"columns not found in {path}: {missing}")
    df["gender"] = (df["gender"].astype(str).str.strip().str.lower() == "male").astype(int)
    y_dm = df["diabetic"]
    if not pd.api.types.is_numeric_dtype(y_dm):
        y_dm = y_dm.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    Y = np.c_[y_dm.astype(int), df["cardiovascular_disease"].astype(int)]
    X = df[predictors or C.PREDICTORS].astype(float)
    if X.isna().any().any():
        raise ValueError("missing predictor values; the pipeline assumes complete data")
    return X, Y


def label_strata(Y):
    """Joint label combination used for stratification (0..3)."""
    return Y[:, 0] * 2 + Y[:, 1]


def outer_folds(Y, seed=C.CV_SEED, n_splits=C.N_SPLITS, n_repeats=C.N_REPEATS):
    """Repeated stratified k-fold outer partitions, identical for every configuration."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    s = label_strata(Y)
    if np.bincount(s)[np.bincount(s) > 0].min() < n_splits:
        s = np.minimum(s, 2)
    return list(rskf.split(np.zeros(len(Y)), s))


def _safe_strata(Ysub):
    """Joint label combination; if a combination has fewer than 2 records, fall back to coarser strata
    (both-positive merged with diabetes-only, then the diabetes label alone, then no stratification)."""
    for s in (label_strata(Ysub), np.minimum(label_strata(Ysub), 2), Ysub[:, 0]):
        counts = np.bincount(s)
        if counts[counts > 0].min() >= 2:
            return s
    return None


def inner_split(train_idx, Y, seed, fractions=C.INNER_FRACTIONS):
    """Split an outer training fold into model-fitting, SSA-fitness, calibration and threshold subsets.

    Sequential stratified splits on the joint label combination (with the fallback of _safe_strata).
    """
    # exact rational arithmetic, so that subset sizes do not depend on floating-point rounding
    f_fit, f_fv, f_cal, f_thr = (Fraction(fractions[k]).limit_denominator(1000)
                                 for k in ("model_fitting", "ssa_fitness", "calibration", "threshold"))

    def n_test(n, frac):                         # same rule as scikit-learn: ceil(test_size * n)
        return int(math.ceil(frac * n))

    fit, rest = train_test_split(train_idx, test_size=n_test(len(train_idx), 1 - f_fit),
                                 stratify=_safe_strata(Y[train_idx]), random_state=seed)
    fv, rest2 = train_test_split(rest, test_size=n_test(len(rest), (f_cal + f_thr) / (1 - f_fit)),
                                 stratify=_safe_strata(Y[rest]), random_state=seed)
    cal, thr = train_test_split(rest2, test_size=n_test(len(rest2), f_thr / (f_cal + f_thr)),
                                stratify=_safe_strata(Y[rest2]), random_state=seed)
    return {"model_fitting": fit, "ssa_fitness": fv, "calibration": cal, "threshold": thr}
