"""Base classifiers, their SSA search spaces and the conventional (default) settings."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# (name, lower, upper, type). SVM parameters are searched on a log10 scale.
SEARCH_SPACES = {
    "SVM": [("log10_C", -2.0, 3.0, "float"), ("log10_gamma", -4.0, 1.0, "float")],
    "KNN": [("n_neighbors", 3, 51, "int"), ("p", 1, 2, "int")],
    "RF": [("n_estimators", 50, 300, "int"), ("max_depth", 3, 20, "int"), ("min_samples_leaf", 1, 10, "int")],
}

# hyperparameters of the conventional (non-SSA) classifiers: scikit-learn defaults
DEFAULTS = {
    "SVM": {"C": 1.0, "gamma": "scale"},
    "KNN": {"n_neighbors": 5, "p": 2},
    "RF": {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1},
}


def decode_hyperparameters(algo, values):
    """Map SSA positions to classifier keyword arguments."""
    out = {}
    for (name, lo, hi, kind), v in zip(SEARCH_SPACES[algo], values):
        v = float(np.clip(v, lo, hi))
        if kind == "int":
            v = int(round(v))
        if name.startswith("log10_"):
            out[name[6:]] = float(10 ** v)
        else:
            out[name] = v
    return out


def make_estimator(algo, params, seed, probability=False):
    """probability=True (Label Powerset) gives SVM class probabilities by 5-fold internal Platt scaling."""
    if algo == "SVM":
        svm = SVC(kernel="rbf", C=params["C"], gamma=params["gamma"], random_state=seed)
        if probability:
            return CalibratedClassifierCV(svm, method="sigmoid", cv=5, ensemble=False)
        return svm
    if algo == "KNN":
        return KNeighborsClassifier(n_neighbors=params["n_neighbors"], p=params["p"])
    if algo == "RF":
        return RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                                      min_samples_leaf=params["min_samples_leaf"], n_jobs=1, random_state=seed)
    raise ValueError(algo)


def positive_score(est, X):
    """Continuous score for the positive class: SVM decision value, otherwise P(y = 1)."""
    if isinstance(est, SVC):
        return est.decision_function(X)
    proba = est.predict_proba(X)
    classes = list(est.classes_)
    return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X))


def as_probability(score, est):
    """Uncalibrated probability used for the 'before calibration' Brier score.

    SVM decision values are mapped through the logistic function; other classifiers already give probabilities.
    """
    if isinstance(est, SVC):
        return 1.0 / (1.0 + np.exp(-score))
    return score
