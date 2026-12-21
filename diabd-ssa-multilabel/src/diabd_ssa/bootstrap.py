"""Patient-level bootstrap intervals for disease-specific F1 (no normal approximation, no clipping).

Each repetition of the outer cross-validation predicts every patient exactly once (out-of-fold), using the
calibrated probability and the threshold selected inside that patient's outer training fold. For each bootstrap
resample, patients are drawn with replacement, stratified by the label's status; F1 is computed on the pooled
out-of-fold predictions of each repetition and averaged over repetitions. The same patient draw is used for all
repetitions, so the interval reflects sampling of patients, not of folds.
"""
import json
import os

import numpy as np
from sklearn.metrics import f1_score

from . import config as C


def _f1(y, yhat):
    tp = np.sum((y == 1) & (yhat == 1))
    fp = np.sum((y == 0) & (yhat == 1))
    fn = np.sum((y == 1) & (yhat == 0))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def out_of_fold_predictions(rows, cache_dir, n=None, n_splits=C.N_SPLITS):
    """Assemble out-of-fold binary predictions per repetition from cached fold results.

    rows: per-fold result dicts (one configuration, folds 1..6) with keys fold, threshold_diabetes, threshold_cvd,
    and the cache key used to store '<key>.npz'. Returns (y, yhat) arrays of shape (n_repeats, n, 2).
    """
    rows = sorted(rows, key=lambda r: r["fold"])
    n_rep = len(rows) // n_splits
    ys, yh = None, None
    for r in rows:
        z = np.load(os.path.join(cache_dir, r["_key"] + ".npz"))
        idx, y, p = z["index"], z["y"], z["p_calibrated"]
        thr = np.array([r["threshold_diabetes"], r["threshold_cvd"]])
        if ys is None:
            n = n or int(idx.max()) + 1
            ys = np.full((n_rep, n, 2), -1)
            yh = np.full((n_rep, n, 2), -1)
        rep = (r["fold"] - 1) // n_splits
        ys[rep, idx] = y
        yh[rep, idx] = (p >= thr).astype(int)
    if (ys < 0).any():
        raise ValueError("some patients have no out-of-fold prediction")
    return ys, yh


def bootstrap_f1(ys, yh, label, n_boot=2000, seed=C.CV_SEED, alpha=C.ALPHA):
    """Percentile bootstrap CI of pooled out-of-fold F1 (mean over repetitions) for one label."""
    y = ys[0, :, label]
    if not all(np.array_equal(ys[r, :, label], y) for r in range(len(ys))):
        raise ValueError("labels differ between repetitions")
    point = float(np.mean([_f1(y, yh[r, :, label]) for r in range(len(ys))]))
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        stats[b] = np.mean([_f1(y[idx], yh[r, idx, label]) for r in range(len(ys))])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"pooled_f1": point, "ci_low": float(lo), "ci_high": float(hi), "boot_sd": float(stats.std(ddof=1)),
            "n_positive": int(len(pos)), "n_boot": n_boot}
