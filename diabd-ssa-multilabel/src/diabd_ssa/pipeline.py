"""One leakage-controlled outer fold: inner split, (SSA search), refit, calibration, thresholds, evaluation."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler

from . import config as C
from .data import inner_split
from .metrics import best_f1_threshold, brier_scores, macro_ap, multilabel_metrics
from .models import DEFAULTS, SEARCH_SPACES, decode_hyperparameters
from .ssa import decode_mask, random_search, salp_swarm
from .strategies import STRATEGY_CLASSES


class MultiLabelPipeline:
    """Feature mask -> Min-Max scaling (fitted on training data) -> multi-label strategy (+ SMOTE)."""

    def __init__(self, algo, strategy, mask, params, seed, use_smote):
        self.algo, self.strategy, self.mask, self.params = algo, strategy, np.asarray(mask, bool), params
        self.seed, self.use_smote = seed, use_smote

    def fit(self, X, Y):
        Xs = X[:, self.mask]
        self.scaler = MinMaxScaler().fit(Xs)
        self.model = STRATEGY_CLASSES[self.strategy](self.algo, self.params, self.seed, self.use_smote)
        self.model.fit(self.scaler.transform(Xs), Y)
        return self

    def _z(self, X):
        return self.scaler.transform(X[:, self.mask])

    def scores(self, X):
        return self.model.scores(self._z(X))

    def probabilities(self, X):
        return self.model.probabilities(self._z(X))


def run_fold(X, Y, train_idx, test_idx, *, algo, strategy, seed, use_ssa=True, use_smote=True,
             n_pop=C.SSA_POPULATION, n_iter=C.SSA_ITERATIONS, feature_names=None, search=None, search_seed=None):
    """Evaluate one configuration on one outer fold. X is a float array, Y an (n, 2) int array.

    Returns a dict with metrics at the optimised thresholds (prefix none), at the fixed threshold 0.5
    (prefix 'fixed_'), Brier scores before/after calibration, thresholds, the SSA selection and the
    sizes of all partitions, plus test-fold probabilities under key '_test'.

    search: "ssa", "random" or "none" (default: "ssa" if use_ssa else "none"). search_seed sets the random stream
    of the search only (default: seed); partitions, SMOTE and classifiers always use `seed`, so searches repeated
    with different search seeds are evaluated on identical data.
    """
    search = search or ("ssa" if use_ssa else "none")
    search_seed = seed if search_seed is None else search_seed
    parts = inner_split(train_idx, Y, seed)
    fit, fv, cal, thr = parts["model_fitting"], parts["ssa_fitness"], parts["calibration"], parts["threshold"]
    d = X.shape[1]

    # ---- configuration: SSA search on the fitness-validation subset, or conventional defaults
    if search in ("ssa", "random"):
        space = SEARCH_SPACES[algo]
        lower = np.r_[np.zeros(d), [s[1] for s in space]]
        upper = np.r_[np.ones(d), [s[2] for s in space]]

        def fitness(pos):
            pipe = MultiLabelPipeline(algo, strategy, decode_mask(pos, d), decode_hyperparameters(algo, pos[d:]),
                                      seed, use_smote).fit(X[fit], Y[fit])
            return macro_ap(Y[fv], pipe.scores(X[fv]))

        if search == "ssa":
            best, best_fitness, history = salp_swarm(fitness, lower, upper, n_pop=n_pop, n_iter=n_iter, seed=search_seed)
        else:
            best, best_fitness, history = random_search(fitness, lower, upper, n_eval=n_pop * n_iter, n_first=n_pop,
                                                        seed=search_seed)
        mask, params = decode_mask(best, d), decode_hyperparameters(algo, best[d:])
    else:
        mask, params, best_fitness, history = np.ones(d, bool), dict(DEFAULTS[algo]), float("nan"), []

    # ---- refit on model-fitting + fitness-validation data
    refit_idx = np.r_[fit, fv]
    pipe = MultiLabelPipeline(algo, strategy, mask, params, seed, use_smote).fit(X[refit_idx], Y[refit_idx])

    # ---- independent sigmoid (Platt) calibration per label on the calibration subset
    s_cal = pipe.scores(X[cal])
    calibrators = []
    for j in range(Y.shape[1]):
        if len(np.unique(Y[cal, j])) < 2:
            calibrators.append(None)
            continue
        calibrators.append(LogisticRegression(C=1e6, max_iter=1000).fit(s_cal[:, [j]], Y[cal, j]))

    def calibrated(Xp):
        s = pipe.scores(Xp)
        return np.column_stack([
            cb.predict_proba(s[:, [j]])[:, 1] if cb is not None else np.full(len(Xp), Y[cal, j].mean())
            for j, cb in enumerate(calibrators)])

    # ---- disease-specific thresholds maximising F1 on the threshold-validation subset
    p_thr = calibrated(X[thr])
    thresholds = np.array([best_f1_threshold(Y[thr, j], p_thr[:, j]) for j in range(Y.shape[1])])

    # ---- outer-test evaluation
    p_test = calibrated(X[test_idx])
    p_raw = pipe.probabilities(X[test_idx])
    y_test = Y[test_idx]
    out = multilabel_metrics(y_test, (p_test >= thresholds).astype(int), p_test)
    out.update({f"fixed_{k}": v for k, v in
                multilabel_metrics(y_test, (p_test >= C.FIXED_THRESHOLD).astype(int), p_test).items()})
    out.update({f"{k}_before_calibration": v for k, v in brier_scores(y_test, p_raw).items()})
    out.update({f"{k}_after_calibration": v for k, v in brier_scores(y_test, p_test).items()})
    names = feature_names or [f"x{j}" for j in range(d)]
    out.update({
        "threshold_diabetes": thresholds[0], "threshold_cvd": thresholds[1],
        "search": search, "search_seed": search_seed,
        "ssa_fitness": best_fitness, "n_evaluations": len(history),
        "n_selected": int(mask.sum()), "selected_features": ";".join(n for n, m in zip(names, mask) if m),
        "hyperparameters": ";".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items()),
    })
    for name, idx in {"outer_train": train_idx, **parts, "outer_test": test_idx}.items():
        out[f"n_{name}"] = int(len(idx))
        out[f"pos_diabetes_{name}"] = int(Y[idx, 0].sum())
        out[f"pos_cvd_{name}"] = int(Y[idx, 1].sum())
    out["_test"] = {"index": np.asarray(test_idx), "y": y_test, "p_calibrated": p_test, "p_raw": p_raw,
                    "ssa_history": np.asarray(history)}
    return out
