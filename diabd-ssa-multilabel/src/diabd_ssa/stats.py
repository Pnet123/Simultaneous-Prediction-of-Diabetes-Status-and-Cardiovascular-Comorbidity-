"""Nadeau-Bengio corrected intervals and tests, Holm-Bonferroni adjustment, label dependence."""
import numpy as np
from scipy import stats
from sklearn.metrics import mutual_info_score

from . import config as C


def corrected_ci(values, ratio=C.TEST_TRAIN_RATIO, alpha=C.ALPHA, clip=(0.0, 1.0)):
    """Mean, SD and Nadeau-Bengio corrected (1 - alpha) interval of fold-wise values (Eq. 29-30).

    Var = (1/n + n_test/n_train) s^2; t on n - 1 degrees of freedom.
    """
    v = np.asarray(values, float)
    n = len(v)
    m, s = float(v.mean()), float(v.std(ddof=1))
    se = np.sqrt((1 / n + ratio) * s ** 2)
    t = stats.t.ppf(1 - alpha / 2, n - 1)
    lo, hi = m - t * se, m + t * se
    if clip is not None:
        lo, hi = max(clip[0], lo), min(clip[1], hi)
    return m, s, lo, hi


def corrected_paired_test(a, b, ratio=C.TEST_TRAIN_RATIO, alpha=C.ALPHA):
    """Corrected resampled t-test of b - a over paired folds. Returns (mean diff, lo, hi, t, p)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    n = len(d)
    m, s = float(d.mean()), float(d.std(ddof=1))
    se = np.sqrt((1 / n + ratio) * s ** 2)
    tcrit = stats.t.ppf(1 - alpha / 2, n - 1)
    if se == 0:
        return m, m, m, float("nan"), (1.0 if m == 0 else 0.0)
    tval = m / se
    p = 2 * stats.t.sf(abs(tval), n - 1)
    return m, m - tcrit * se, m + tcrit * se, float(tval), float(p)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def relative_change(base, new, lower_is_better=False):
    """Percentage change (Eq. 19-20): improvement, or reduction for loss-type metrics."""
    if base == 0:
        return float("nan")
    return 100 * ((base - new) if lower_is_better else (new - base)) / abs(base)


def label_dependence(Y):
    """Association between the two labels (Table 5)."""
    a, b = Y[:, 0], Y[:, 1]
    table = np.array([[np.sum((a == i) & (b == j)) for j in (0, 1)] for i in (0, 1)])
    chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
    r = float(np.corrcoef(a, b)[0, 1])
    n = table.sum()
    return {
        "pearson_r": r, "phi": r, "cramers_v": float(np.sqrt(chi2 / n)),
        "chi2_uncorrected": float(chi2), "chi2_p": float(p),
        "mutual_information_bits": float(mutual_info_score(a, b) / np.log(2)),
        "n_00": int(table[0, 0]), "n_01": int(table[0, 1]), "n_10": int(table[1, 0]), "n_11": int(table[1, 1]),
    }
