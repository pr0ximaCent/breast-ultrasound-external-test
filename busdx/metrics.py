"""How well the diagnoses are ranked, whether the stated risk is right, and how sure we can be."""

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def interval(score, y, value, group, rounds=1000, seed=0):
    """95% interval of a score. Draws whole groups, because images of one patient are not independent."""
    y, value, group = map(np.asarray, (y, value, group))
    rows = [np.flatnonzero(group == g) for g in np.unique(group)]
    rng, results = np.random.default_rng(seed), []
    for _ in range(rounds):
        pick = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        if 0 < y[pick].sum() < len(pick):
            results.append(score(y[pick], value[pick]))
    return tuple(np.percentile(results, (2.5, 97.5)))


def auc(y, value):
    return roc_auc_score(y, value)


def calibration_error(y, risk, bins=10):
    """Average gap between the stated risk and the share of cancers, in groups of similar risk."""
    y, risk = np.asarray(y), np.asarray(risk)
    parts = np.array_split(np.argsort(risk, kind="stable"), bins)
    return float(sum(len(p) * abs(risk[p].mean() - y[p].mean()) for p in parts if len(p)) / len(y))


def threshold_for_sensitivity(y, value, wanted=0.95):
    """The highest threshold that still finds the wanted share of cancers."""
    cancers = np.sort(np.asarray(value)[np.asarray(y) == 1])
    return float(cancers[int(np.floor((1 - wanted) * len(cancers) + 1e-9))])


def sensitivity_specificity(y, value, threshold):
    y, flagged = np.asarray(y) == 1, np.asarray(value) >= threshold
    return float(flagged[y].mean()), float((~flagged[~y]).mean())


def recalibrate(z, y):
    """Learn a scale and a shift for the log-odds. Returns a function from log-odds to risk."""
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    loss = lambda w: np.logaddexp(0, w[0] * z + w[1]).mean() - (y * (w[0] * z + w[1])).mean()  # noqa: E731
    scale, shift = minimize(loss, (1.0, 0.0), method="BFGS").x
    return lambda new: sigmoid(scale * np.asarray(new) + shift)
