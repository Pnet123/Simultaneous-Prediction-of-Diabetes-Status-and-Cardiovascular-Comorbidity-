"""Multi-label evaluation metrics (Section 3.6 of the manuscript)."""
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, matthews_corrcoef, precision_score, recall_score)

from . import config as C


def _safe_ap(y, p):
    return float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")


def multilabel_metrics(Y, Yhat, P, label_names=C.LABEL_NAMES):
    """Y, Yhat: (n, L) binary; P: (n, L) probabilities or scores (used only for AP)."""
    Y, Yhat, P = np.asarray(Y), np.asarray(Yhat), np.asarray(P)
    out = {
        "subset_accuracy": float(np.mean(np.all(Y == Yhat, axis=1))),
        "hamming_loss": float(np.mean(Y != Yhat)),
        "micro_accuracy": float(np.mean(Y == Yhat)),
        "micro_precision": float(precision_score(Y, Yhat, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(Y, Yhat, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(Y, Yhat, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(Y, Yhat, average="macro", zero_division=0)),
    }
    aps, bas, mccs = [], [], []
    for j, lab in enumerate(label_names):
        out[f"f1_{lab}"] = float(f1_score(Y[:, j], Yhat[:, j], zero_division=0))
        out[f"precision_{lab}"] = float(precision_score(Y[:, j], Yhat[:, j], zero_division=0))
        out[f"recall_{lab}"] = float(recall_score(Y[:, j], Yhat[:, j], zero_division=0))
        aps.append(_safe_ap(Y[:, j], P[:, j]))
        bas.append(float(balanced_accuracy_score(Y[:, j], Yhat[:, j])))
        mccs.append(float(matthews_corrcoef(Y[:, j], Yhat[:, j])))
        out[f"ap_{lab}"], out[f"balanced_accuracy_{lab}"], out[f"mcc_{lab}"] = aps[-1], bas[-1], mccs[-1]
    out["macro_ap"] = float(np.nanmean(aps))
    out["macro_balanced_accuracy"] = float(np.mean(bas))
    out["macro_mcc"] = float(np.mean(mccs))
    return out


def brier_scores(Y, P, label_names=C.LABEL_NAMES):
    out = {f"brier_{lab}": float(brier_score_loss(Y[:, j], np.clip(P[:, j], 0, 1))) for j, lab in enumerate(label_names)}
    out["brier_macro"] = float(np.mean(list(out.values())))
    return out


def macro_ap(Y, S):
    """SSA fitness: mean average precision of the two labels."""
    return float(np.nanmean([_safe_ap(Y[:, j], S[:, j]) for j in range(Y.shape[1])]))


def best_f1_threshold(y, p, grid=C.THRESHOLD_GRID):
    f = [f1_score(y, p >= g, zero_division=0) for g in grid]
    return float(grid[int(np.argmax(f))])
