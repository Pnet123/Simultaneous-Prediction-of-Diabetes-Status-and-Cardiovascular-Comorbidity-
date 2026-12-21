"""Multi-label transformation strategies: BR, CBR, CC, LP and ECC.

Every strategy exposes fit(X, Y) and scores(X) -> (n, 2) continuous scores (one column per label)
and probabilities(X) -> (n, 2) uncalibrated probabilities. SMOTE, when enabled, is applied only to the
data passed to fit().
"""
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV

from . import config as C
from .models import as_probability, make_estimator, positive_score


def smote(X, y, seed, k=C.SMOTE_K):
    """Training-only SMOTE; neighbours reduced when a class is very small; skipped if impossible."""
    counts = np.bincount(y.astype(int))
    counts = counts[counts > 0]
    if len(counts) < 2 or counts.min() < 2:
        return X, y
    kk = int(min(k, counts.min() - 1))
    return SMOTE(k_neighbors=kk, random_state=seed).fit_resample(X, y)


class _Binary:
    """One binary model with optional SMOTE and optional internal calibration (for CBR)."""

    def __init__(self, algo, params, seed, use_smote, internal_calibration=False):
        self.algo, self.params, self.seed = algo, params, seed
        self.use_smote, self.internal_calibration = use_smote, internal_calibration

    def fit(self, X, y):
        if self.use_smote:
            X, y = smote(X, y, self.seed)
        est = make_estimator(self.algo, self.params, self.seed)
        if self.internal_calibration and np.bincount(y.astype(int)).min() >= 3:
            est = CalibratedClassifierCV(est, method="sigmoid", cv=3)
        self.est = est.fit(X, y)
        self.constant = None if len(np.unique(y)) > 1 else int(y[0])
        return self

    def score(self, X):
        if self.constant is not None:
            return np.full(len(X), float(self.constant))
        return positive_score(self.est, X)

    def proba(self, X):
        if self.constant is not None:
            return np.full(len(X), float(self.constant))
        return np.clip(as_probability(self.score(X), self.est), 0, 1)

    def predict(self, X):
        if self.constant is not None:
            return np.full(len(X), self.constant)
        return self.est.predict(X).astype(int)


class BinaryRelevance:
    internal_calibration = False

    def __init__(self, algo, params, seed, use_smote):
        self.args = (algo, params, seed, use_smote)

    def fit(self, X, Y):
        self.models = [_Binary(*self.args, internal_calibration=self.internal_calibration).fit(X, Y[:, j])
                       for j in range(Y.shape[1])]
        return self

    def scores(self, X):
        return np.column_stack([m.score(X) for m in self.models])

    def probabilities(self, X):
        return np.column_stack([m.proba(X) for m in self.models])


class CalibratedBinaryRelevance(BinaryRelevance):
    """BR whose base models are wrapped in 3-fold internal sigmoid calibration (CalibratedClassifierCV)."""
    internal_calibration = True


class ClassifierChain:
    """Chain in a fixed label order; earlier labels enter later models (true labels in training,
    predicted labels at inference)."""

    def __init__(self, algo, params, seed, use_smote, order=(0, 1)):
        self.args, self.order = (algo, params, seed, use_smote), list(order)

    def fit(self, X, Y):
        self.models, Z = [], X
        for j in self.order:
            self.models.append(_Binary(*self.args).fit(Z, Y[:, j]))
            Z = np.c_[Z, Y[:, j]]
        return self

    def _run(self, X, kind):
        out, Z = np.zeros((len(X), len(self.order))), X
        for m, j in zip(self.models, self.order):
            out[:, j] = m.score(Z) if kind == "score" else m.proba(Z)
            Z = np.c_[Z, m.predict(Z)]
        return out

    def scores(self, X):
        return self._run(X, "score")

    def probabilities(self, X):
        return self._run(X, "proba")


class LabelPowerset:
    """Multiclass model over the observed label combinations; P(label j) = sum of the class
    probabilities of the combinations in which label j is present."""

    def __init__(self, algo, params, seed, use_smote):
        self.algo, self.params, self.seed, self.use_smote = algo, params, seed, use_smote

    def fit(self, X, Y):
        z = Y[:, 0] * 2 + Y[:, 1]
        if self.use_smote:
            X, z = smote(X, z, self.seed)
        self.est = make_estimator(self.algo, self.params, self.seed, probability=True).fit(X, z)
        return self

    def probabilities(self, X):
        P = self.est.predict_proba(X)
        cls = np.asarray(self.est.classes_)
        dm = P[:, np.isin(cls, [2, 3])].sum(1)
        cvd = P[:, np.isin(cls, [1, 3])].sum(1)
        return np.c_[dm, cvd]

    scores = probabilities


class EnsembleClassifierChains:
    """Bagged classifier chains (Read et al., 2011) with alternating label orders; scores are averaged."""

    def __init__(self, algo, params, seed, use_smote, n_chains=C.ECC_CHAINS):
        self.args, self.seed, self.n_chains = (algo, params, seed, use_smote), seed, n_chains

    def fit(self, X, Y):
        rng = np.random.default_rng(self.seed)
        self.chains = []
        for c in range(self.n_chains):
            idx = rng.integers(0, len(X), len(X))
            for _ in range(20):                      # make sure every bootstrap contains both classes of each label
                if all(len(np.unique(Y[idx, j])) == 2 for j in range(Y.shape[1])):
                    break
                idx = rng.integers(0, len(X), len(X))
            order = (0, 1) if c % 2 == 0 else (1, 0)
            self.chains.append(ClassifierChain(*self.args, order=order).fit(X[idx], Y[idx]))
        return self

    def scores(self, X):
        return np.mean([c.scores(X) for c in self.chains], axis=0)

    def probabilities(self, X):
        return np.mean([c.probabilities(X) for c in self.chains], axis=0)


STRATEGY_CLASSES = {
    "BR": BinaryRelevance, "CBR": CalibratedBinaryRelevance, "CC": ClassifierChain,
    "LP": LabelPowerset, "ECC": EnsembleClassifierChains,
}
