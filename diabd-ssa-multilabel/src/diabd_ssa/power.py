"""Sensitivity of the evaluation design (Section 4.7.1).

For a paired comparison over n folds with the Nadeau-Bengio corrected variance
    Var(d_bar) = (1/n + n_test/n_train) s_d^2,
the two-sided corrected t-test has power
    P(|T| > t_crit) with T ~ non-central t(df = n - 1, ncp = delta / sqrt(Var(d_bar))).
The minimum detectable difference (MDE) is the delta that gives the target power.
"""
import numpy as np
from scipy import optimize, stats

from . import config as C


def power(delta, sd, n, ratio, alpha=C.ALPHA):
    """Power of the two-sided corrected paired t-test to detect a true mean difference `delta`."""
    if sd <= 0:
        return 1.0 if delta != 0 else alpha
    se = np.sqrt((1 / n + ratio) * sd ** 2)
    df = n - 1
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    ncp = abs(delta) / se
    val = stats.nct.sf(tcrit, df, ncp) + stats.nct.cdf(-tcrit, df, ncp)
    if not np.isfinite(val):              # numerical failure of the non-central t for very large ncp
        val = stats.t.sf(tcrit - ncp, df) + stats.t.cdf(-tcrit - ncp, df)
    return float(min(1.0, max(0.0, val)))


def minimum_detectable_difference(sd, n, ratio, alpha=C.ALPHA, target=C.TARGET_POWER):
    """Smallest |delta| detectable with the target power (exact non-central t)."""
    if sd <= 0:
        return 0.0
    se = np.sqrt((1 / n + ratio) * sd ** 2)
    hi = se
    while power(hi, sd, n, ratio, alpha) < target:
        hi *= 2
    return float(optimize.brentq(lambda d: power(d, sd, n, ratio, alpha) - target, 0.0, hi, xtol=1e-10))
