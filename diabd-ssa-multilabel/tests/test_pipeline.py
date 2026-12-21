"""Fast checks of the building blocks (run with: pytest -q)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from diabd_ssa import config as C  # noqa: E402
from diabd_ssa.data import inner_split, outer_folds  # noqa: E402
from diabd_ssa.pipeline import run_fold  # noqa: E402
from diabd_ssa.ssa import salp_swarm  # noqa: E402
from diabd_ssa.stats import corrected_ci, holm  # noqa: E402


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y1 = (X[:, 0] + rng.normal(0, 1, n) > 1.4).astype(int)
    y2 = (X[:, 1] + rng.normal(0, 1, n) > 1.8).astype(int)
    return X, np.c_[y1, y2]


def test_partitions_are_disjoint_and_complete():
    X, Y = _toy()
    for tr, te in outer_folds(Y):
        parts = inner_split(tr, Y, seed=1)
        idx = np.concatenate(list(parts.values()))
        assert len(idx) == len(set(idx)) == len(tr)
        assert not set(idx) & set(te)


def test_ssa_budget_and_optimum():
    best, f, hist = salp_swarm(lambda p: -np.sum((p - 0.3) ** 2), [0, 0], [1, 1], n_pop=6, n_iter=5, seed=0)
    assert len(hist) == 30 and f <= 0


def test_corrected_ci_and_holm():
    m, s, lo, hi = corrected_ci([0.2, 0.3, 0.25, 0.28, 0.22, 0.31])
    assert lo < m < hi
    assert np.all(np.diff(holm([0.01, 0.04, 0.03])[[0, 2, 1]]) >= 0)


def test_every_strategy_runs():
    X, Y = _toy()
    tr, te = outer_folds(Y)[0]
    for algo in C.CLASSIFIERS:
        for strat in C.STRATEGIES:
            r = run_fold(X, Y, tr, te, algo=algo, strategy=strat, seed=11, n_pop=2, n_iter=1)
            assert 0 <= r["micro_f1"] <= 1 and r["n_evaluations"] == 2


# ---------------------------------------------------------------- revision: random search, power, discrimination
from diabd_ssa.discrimination import auroc, calibration_in_the_large, calibration_slope, reliability_bins, wilson  # noqa: E402
from diabd_ssa.experiments import _key, experiment_specs, spec  # noqa: E402
from diabd_ssa.power import minimum_detectable_difference, power  # noqa: E402
from diabd_ssa.ssa import random_search  # noqa: E402


def test_random_search_budget_and_shared_start():
    f = lambda p: -np.sum((p - 0.3) ** 2)  # noqa: E731
    _, _, h_ssa = salp_swarm(f, [0, 0, 0], [1, 1, 1], n_pop=6, n_iter=5, seed=7)
    _, _, h_rs = random_search(f, [0, 0, 0], [1, 1, 1], n_eval=30, n_first=6, seed=7)
    assert len(h_rs) == 30
    assert [h[1] for h in h_ssa[:6]] == [h[1] for h in h_rs[:6]]   # identical first six candidates


def test_random_search_runs_in_pipeline():
    X, Y = _toy()
    tr, te = outer_folds(Y)[0]
    r = run_fold(X, Y, tr, te, algo="SVM", strategy="BR", seed=11, n_pop=2, n_iter=2, search="random", search_seed=99)
    assert r["search"] == "random" and r["n_evaluations"] == 4 and r["search_seed"] == 99


def test_cache_key_backward_compatible():
    old = {"algo": "SVM", "strategy": "CC", "ssa": True, "smote": True, "n_pop": 6, "n_iter": 5, "feature_set": "S0_full"}
    assert _key(old, 1) == _key(spec("SVM", "CC"), 1)
    assert _key(spec("SVM", "CC"), 1) != _key(spec("SVM", "CC", search="random"), 1)
    assert _key(spec("SVM", "CC"), 1) != _key(spec("SVM", "CC", search_seed_offset=1000), 1)
    assert len(experiment_specs("random_search")) == 4 * 7


def test_power_and_mde():
    mde = minimum_detectable_difference(0.05, 6, 0.5)
    assert abs(power(mde, 0.05, 6, 0.5) - 0.8) < 1e-6
    assert minimum_detectable_difference(0.05, 25, 0.25) < mde


def test_auroc_and_calibration():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    p = rng.random(4000)
    y = (rng.random(4000) < p).astype(int)
    assert abs(auroc(y, p) - roc_auc_score(y, p)) < 1e-12
    assert abs(calibration_slope(y, p) - 1) < 0.15 and abs(calibration_in_the_large(y, p)) < 0.1
    assert abs(calibration_in_the_large(y, np.clip(p * 2, 0, 0.999))) > 0.3
    b = reliability_bins(y, p, 10)
    assert b.shape == (10, 5) and int(b[:, 4].sum()) == 4000
    lo, hi = wilson(0, 50)
    assert lo < 1e-12 and 0 < hi < 0.1
