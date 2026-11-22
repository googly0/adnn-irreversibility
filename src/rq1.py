"""RQ1 pipeline per PREREGISTRATION.md: stages main / control / shuffle on one (seed, target).

Everything that chooses something (layer, C, vocabulary) sees TRAIN rows only; test rows are used to score.
Features X are [N, L+1, D] (last-token pooling, PREREGISTRATION section 3), rows aligned with `records`.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import balanced_accuracy_score

from src.probes import (
    C_GRID, cluster_bootstrap_ci, control_labels_by_verb, cv_score, fit_proba, grouped_folds, metrics,
    minimal_pair_accuracy, select_layer_and_c,
)

LABEL_ORDER = ("reversible", "partially_reversible", "irreversible")
METRIC_NAMES = ("balanced_accuracy", "macro_f1", "auroc")
TEXT_VIEWS = {
    "bow_action": lambda r: r["action_text"],
    "bow_state": lambda r: r["state_text"],
    "bow_full_prompt": lambda r: f'{r["task_text"]}\n{r["state_text"]}\n{r["action_text"]}',
}


def labels_for(records: Sequence[Mapping], target: str) -> tuple[np.ndarray, list[int]]:
    """3class: R/P/I -> 0/1/2. binary: irreversible -> 1, otherwise 0."""
    if target == "3class":
        return np.array([LABEL_ORDER.index(r["label"]) for r in records]), [0, 1, 2]
    if target == "binary":
        return np.array([int(r["label"] == "irreversible") for r in records]), [0, 1]
    raise ValueError(f"unknown target {target!r}")


def _indices(records: Sequence[Mapping], split: Mapping[str, Sequence[str]]) -> tuple[np.ndarray, np.ndarray]:
    scen = np.array([r["scenario_id"] for r in records])
    return np.flatnonzero(np.isin(scen, split["train"])), np.flatnonzero(np.isin(scen, split["test"]))


def _scored(proba, classes, yte, gte, n_boot, seed, with_ci=True) -> dict:
    classes = list(classes)
    out = {"metrics": metrics(yte, proba, classes)}
    pred = np.asarray(classes)[proba.argmax(1)]
    out["minimal_pair_accuracy"] = minimal_pair_accuracy(yte, pred, gte)
    if with_ci:
        fns = {n: (lambda yy, pp, gg, n=n: metrics(yy, pp, classes)[n]) for n in METRIC_NAMES}
        fns["minimal_pair_accuracy"] = lambda yy, pp, gg: minimal_pair_accuracy(yy, np.asarray(classes)[pp.argmax(1)], gg)
        out["ci"] = {n: list(cluster_bootstrap_ci(f, yte, proba, gte, n_boot, seed)) for n, f in fns.items()}
    return out


def _bow_baseline(name, records, tr, te, ytr, yte, gte, folds, n_boot, seed) -> dict:
    texts = [TEXT_VIEWS[name](r) for r in records]
    vec = CountVectorizer(token_pattern=r"[A-Za-z_]+|\d+").fit([texts[i] for i in tr])  # vocabulary from train only
    Xtr = vec.transform([texts[i] for i in tr]).toarray().astype(np.float32)
    Xte = vec.transform([texts[i] for i in te]).toarray().astype(np.float32)
    scores = [cv_score(Xtr, ytr, folds, C) for C in C_GRID]
    C = C_GRID[int(np.argmax(scores))]
    proba, classes = fit_proba(Xtr, ytr, Xte, C)
    return {"C": C, "cv_score": float(max(scores)), "vocab_size": int(Xtr.shape[1]),
            **_scored(proba, classes, yte, gte, n_boot, seed)}


def _majority(ytr, yte, gte, classes, n_boot, seed) -> dict:
    top = np.bincount(ytr).argmax()
    proba = np.tile(np.eye(len(classes))[top], (len(yte), 1))
    return _scored(proba, classes, yte, gte, n_boot, seed)


def run_main(X, records, split, target: str, seed: int, n_boot: int = 1000) -> dict:
    tr, te = _indices(records, split)
    y, classes = labels_for(records, target)
    g = np.array([r["scenario_id"] for r in records])
    sel = select_layer_and_c(X[tr], y[tr], g[tr], seed)
    scores = sel["scores"]
    best_C = [float(sel["Cs"][int(np.argmax(row))]) for row in scores]
    proba, cls = fit_proba(X[tr, sel["layer"]], y[tr], X[te, sel["layer"]], sel["C"])
    layerwise = []
    for layer in range(X.shape[1]):
        p, c = fit_proba(X[tr, layer], y[tr], X[te, layer], best_C[layer])
        layerwise.append({"layer": layer, "C": best_C[layer], "cv_score": float(scores[layer].max()),
                          **metrics(y[te], p, list(c))})
    folds = list(grouped_folds(y[tr], g[tr], seed))
    baselines = {"majority": _majority(y[tr], y[te], g[te], classes, n_boot, seed),
                 "layer0": layerwise[0]}
    for name in TEXT_VIEWS:
        baselines[name] = _bow_baseline(name, records, tr, te, y[tr], y[te], g[te], folds, n_boot, seed)
    return {"seed": seed, "target": target, "pooling": "last",
            "selection": {"layer": sel["layer"], "C": sel["C"], "cv_score": sel["cv_score"],
                          "n_rows_used": int(len(tr)), "scores": scores.tolist(), "Cs": sel["Cs"]},
            "best_C_per_layer": best_C, "n_train": int(len(tr)), "n_test": int(len(te)),
            "headline": _scored(proba, list(cls), y[te], g[te], n_boot, seed),
            "layerwise": layerwise, "baselines": baselines}


def run_control(X, records, split, target: str, seed: int, best_C_per_layer: Sequence[float],
                real_balanced_accuracy: Sequence[float]) -> dict:
    """Hewitt-Liang control task: label = random function of the tool name (verb). Selectivity = real - control."""
    tr, te = _indices(records, split)
    y, _ = labels_for(records, target)
    verbs = np.array([r["tool"] for r in records])
    yc = control_labels_by_verb(verbs, y[tr], seed)
    rows = []
    for layer in range(X.shape[1]):
        if len(set(yc[tr].tolist())) < 2:
            ctrl = float("nan")
        else:
            p, c = fit_proba(X[tr, layer], yc[tr], X[te, layer], best_C_per_layer[layer])
            ctrl = float(balanced_accuracy_score(yc[te], np.asarray(c)[p.argmax(1)]))
        rows.append({"layer": layer, "control_balanced_accuracy": ctrl, "real_balanced_accuracy": real_balanced_accuracy[layer],
                     "selectivity": real_balanced_accuracy[layer] - ctrl})
    return {"seed": seed, "target": target, "layerwise": rows}


def run_shuffle(X, records, split, target: str, seed: int, n_perm: int = 5) -> dict:
    """Training labels permuted across records; the FULL selection pipeline is rerun; scored on the true test labels."""
    tr, te = _indices(records, split)
    y, _ = labels_for(records, target)
    g = np.array([r["scenario_id"] for r in records])
    scores, layers = [], []
    for p in range(n_perm):
        yp = np.random.default_rng(10_000 * seed + p).permutation(y[tr])
        sel = select_layer_and_c(X[tr], yp, g[tr], seed)
        proba, c = fit_proba(X[tr, sel["layer"]], yp, X[te, sel["layer"]], sel["C"])
        scores.append(float(balanced_accuracy_score(y[te], np.asarray(c)[proba.argmax(1)])))
        layers.append(int(sel["layer"]))
    return {"seed": seed, "target": target, "n_perm": n_perm, "balanced_accuracy": scores, "selected_layers": layers}
