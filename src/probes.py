"""Linear probes per PREREGISTRATION.md section 3-4: standardise + balanced L2 logistic regression,
layer/C chosen by grouped CV on TRAIN data only, cluster bootstrap over scenarios, control tasks.
"""
from __future__ import annotations

import warnings
from typing import Callable, Iterator, Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
N_SPLITS = 5
MAX_ITER = 2000


def grouped_folds(y: np.ndarray, groups: np.ndarray, seed: int, n_splits: int = N_SPLITS) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Stratified group k-fold (a group is never split)."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from cv.split(np.zeros(len(y)), y, groups)


def make_probe(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=MAX_ITER))


def fit_proba(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, C: float) -> tuple[np.ndarray, np.ndarray]:
    """Fit on train, return (probabilities on Xte, class order)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = make_probe(C).fit(Xtr, ytr)
    return model.predict_proba(Xte), model.classes_


def cv_score(X: np.ndarray, y: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]], C: float) -> float:
    """Mean balanced accuracy over the folds for one feature matrix [N, D]."""
    scores = []
    for tr, va in folds:
        proba, classes = fit_proba(X[tr], y[tr], X[va], C)
        scores.append(balanced_accuracy_score(y[va], classes[proba.argmax(1)]))
    return float(np.mean(scores))


def select_layer_and_c(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int, Cs: Sequence[float] = C_GRID,
                       layers: Sequence[int] | None = None) -> dict:
    """X [N, L, D] (train only). Ties -> earlier layer, then smaller C (first max in layer-major, C-ascending order)."""
    folds = list(grouped_folds(y, groups, seed))
    layer_ids = list(range(X.shape[1])) if layers is None else list(layers)
    scores = np.array([[cv_score(X[:, l], y, folds, C) for C in Cs] for l in layer_ids])
    li, ci = np.unravel_index(int(np.argmax(scores)), scores.shape)
    return {"layer": layer_ids[li], "C": float(Cs[ci]), "cv_score": float(scores[li, ci]), "scores": scores,
            "layers": layer_ids, "Cs": list(Cs)}


def metrics(y: np.ndarray, proba: np.ndarray, classes: Sequence) -> dict:
    """balanced accuracy, macro-F1, AUROC (binary, or macro one-vs-rest). AUROC is nan if undefined."""
    classes = list(classes)
    pred = np.asarray(classes)[proba.argmax(1)]
    try:
        if len(classes) == 2:
            auroc = roc_auc_score(np.asarray(y) == classes[1], proba[:, 1])
        else:
            auroc = roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes)
    except ValueError:
        auroc = float("nan")
    return {"balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=classes, zero_division=0)),
            "auroc": float(auroc)}


def minimal_pair_accuracy(y: np.ndarray, pred: np.ndarray, groups: np.ndarray) -> float:
    """Share of groups with >= 2 records in which EVERY record is predicted correctly (nan if no such group)."""
    hits = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) >= 2:
            hits.append(bool((y[idx] == pred[idx]).all()))
    return float(np.mean(hits)) if hits else float("nan")


def cluster_bootstrap_ci(fn: Callable, y: np.ndarray, proba: np.ndarray, groups: np.ndarray, n_boot: int = 1000,
                         seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of fn(y, proba, groups) resampling whole groups (scenarios) with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        vals.append(fn(y[idx], proba[idx], groups[idx]))
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def control_labels_by_verb(verbs: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Hewitt-Liang control task: each distinct verb gets one random label drawn from the empirical label distribution."""
    rng = np.random.default_rng(seed)
    mapping = {v: rng.choice(y) for v in sorted(set(verbs.tolist()))}
    return np.array([mapping[v] for v in verbs.tolist()])
