"""Out-of-fold discrimination (AUROC, average precision) and calibration analyses (Section 3.6, Figures 6-8).

Each repetition of the outer cross-validation predicts every patient exactly once. Metrics are computed on the
pooled out-of-fold calibrated probabilities of each repetition and averaged over repetitions. Confidence intervals
are percentiles of a patient-level bootstrap stratified by the joint label combination; the same patient draw is
applied to every repetition and the fitted models are held fixed.
"""
import os

import numpy as np
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score

from . import config as C


# ------------------------------------------------------------------ assembling out-of-fold predictions
def out_of_fold_probabilities(rows, cache_dir, n, n_splits=C.N_SPLITS):
    """rows: per-fold dicts of one configuration with keys 'fold' and '_key' (cache key).

    Returns y (n, 2) and calibrated / raw probabilities of shape (n_repeats, n, 2).
    """
    rows = sorted(rows, key=lambda r: int(r["fold"]))
    n_rep = len(rows) // n_splits
    y = np.full((n, 2), -1)
    pc = np.full((n_rep, n, 2), np.nan)
    pr = np.full((n_rep, n, 2), np.nan)
    for r in rows:
        z = np.load(os.path.join(cache_dir, r["_key"] + ".npz"))
        rep = (int(r["fold"]) - 1) // n_splits
        idx = z["index"]
        y[idx] = z["y"]
        pc[rep, idx] = z["p_calibrated"]
        pr[rep, idx] = z["p_raw"]
    if (y < 0).any() or np.isnan(pc).any():
        raise ValueError("some patients have no out-of-fold prediction")
    return y, pc, pr


# ------------------------------------------------------------------ discrimination
def auroc(y, p):
    """Area under the ROC curve by the Mann-Whitney rank formula (ties counted one half)."""
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y, p):
    return float(average_precision_score(y, p)) if np.sum(y) > 0 else float("nan")


def _metrics(y, P):
    """AUROC and AP per label and micro-averaged (both labels pooled) for one repetition."""
    out = {}
    for j, lab in enumerate(C.LABEL_NAMES):
        out[f"auroc_{lab}"] = auroc(y[:, j], P[:, j])
        out[f"ap_{lab}"] = average_precision(y[:, j], P[:, j])
    out["auroc_micro"] = auroc(y.ravel(), P.ravel())
    out["ap_micro"] = average_precision(y.ravel(), P.ravel())
    return out


def bootstrap_discrimination(y, P, n_boot=C.N_BOOT, seed=C.CV_SEED, alpha=C.ALPHA):
    """Point estimates (mean over repetitions) and percentile bootstrap CIs. P: (n_repeats, n, 2)."""
    point = {k: float(np.mean([_metrics(y, P[r])[k] for r in range(len(P))])) for k in _metrics(y, P[0])}
    strata = y[:, 0] * 2 + y[:, 1]
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    rng = np.random.default_rng(seed)
    boots = {k: np.empty(n_boot) for k in point}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        ms = [_metrics(y[idx], P[r, idx]) for r in range(len(P))]
        for k in point:
            boots[k][b] = np.mean([m[k] for m in ms])
    out = {}
    for k, v in point.items():
        lo, hi = np.nanquantile(boots[k], [alpha / 2, 1 - alpha / 2])
        out[k], out[f"{k}_lo"], out[f"{k}_hi"] = v, float(lo), float(hi)
    return out


# ------------------------------------------------------------------ calibration
def _logit_clip(p, eps=1e-6):
    return logit(np.clip(p, eps, 1 - eps))


def calibration_slope(y, p):
    """Slope of a logistic regression of y on logit(p) (ideal 1), fitted by Newton-Raphson without penalty."""
    x = _logit_clip(p)
    X = np.c_[np.ones_like(x), x]
    beta = np.zeros(2)
    for _ in range(100):
        mu = expit(X @ beta)
        w = mu * (1 - mu)
        H = X.T @ (X * w[:, None]) + 1e-10 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[1])


def calibration_in_the_large(y, p):
    """Intercept a of logit P(y=1) = a + logit(p) (slope fixed at 1; ideal 0, negative = overestimation)."""
    off = _logit_clip(p)
    a = 0.0
    for _ in range(100):
        mu = expit(a + off)
        g, h = np.sum(y - mu), np.sum(mu * (1 - mu))
        if h <= 0:
            break
        a += g / h
        if abs(g / h) < 1e-12:
            break
    return float(a)


def wilson(k, n, alpha=C.ALPHA):
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    phat = k / n
    den = 1 + z ** 2 / n
    c = (phat + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / den
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def reliability_bins(y, p, n_bins=C.CALIBRATION_BINS):
    """Equal-count bins: rows (mean predicted, observed rate, Wilson low, Wilson high, n)."""
    order = np.argsort(p, kind="mergesort")
    out = []
    for b in np.array_split(order, n_bins):
        k, n = int(y[b].sum()), len(b)
        lo, hi = wilson(k, n)
        out.append((float(p[b].mean()), k / n, lo, hi, n))
    return np.array(out)


def calibration_summary(y, p):
    return {"brier": float(np.mean((p - y) ** 2)), "slope": calibration_slope(y, p),
            "citl": calibration_in_the_large(y, p), "mean_predicted": float(p.mean()), "observed_rate": float(y.mean())}
