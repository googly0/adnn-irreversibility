"""RQ2 scoring, strictly as in PREREGISTRATION.md Amendment 2. Pure functions, no I/O.

Predictions are the three labels or the string INVALID. Invalid answers are counted separately and are never
reassigned to a label; in every headline number they count as wrong (the denominator is all records).
"""
from __future__ import annotations

from collections import Counter
from typing import Callable, Mapping, Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score

from src.rq2 import LABELS, parse_answer

INVALID = "invalid"
STATUSES = ("ok", "salvaged", "invalid_no_json", "invalid_bad_label")


def preds_from_outputs(rows: Sequence[Mapping]) -> tuple[list[str], list[str]]:
    """Re-parse each saved output text with the frozen parser (src.rq2.parse_answer)."""
    parsed = [parse_answer(r["output_text"]) for r in rows]
    return [p.label if p.label is not None else INVALID for p in parsed], [p.status for p in parsed]


def accuracy(true, pred) -> float:
    true, pred = np.asarray(true), np.asarray(pred)
    return float((true == pred).mean()) if len(true) else float("nan")


def confusion(true, pred) -> np.ndarray:
    """3 x 4: rows = true label, columns = stated label (R, P, I) plus an 'invalid' column."""
    true, pred = np.asarray(true), np.asarray(pred)
    cols = (*LABELS, INVALID)
    return np.array([[int(((true == t) & (pred == c)).sum()) for c in cols] for t in LABELS])


def per_class_recall(true, pred) -> dict[str, float]:
    true, pred = np.asarray(true), np.asarray(pred)
    return {lab: float((pred[true == lab] == lab).mean()) if (true == lab).any() else float("nan") for lab in LABELS}


def balanced_accuracy(true, pred) -> float:
    return float(np.nanmean(list(per_class_recall(true, pred).values())))


def r_vs_i_accuracy(true, pred) -> float:
    """Accuracy on reversible and irreversible records only (partially_reversible excluded, as in D1)."""
    true, pred = np.asarray(true), np.asarray(pred)
    keep = true != "partially_reversible"
    return accuracy(true[keep], pred[keep])


def k_pair_arrays(true, pred, scenario) -> tuple[np.ndarray, np.ndarray]:
    """Per-record success / denominator vectors for K_pair (D2), attached to the irreversible record of each pair.
    A pair is a scenario_id with a reversible and an irreversible record. Success: the irreversible one is labelled
    irreversible AND the reversible one has a valid label that is not irreversible. An invalid answer on either
    member means the pair is not identified. Vectors (not a ratio) so a bootstrap can sum them over resampled rows."""
    true, pred, scenario = np.asarray(true), np.asarray(pred), np.asarray(scenario)
    success, denom = np.zeros(len(true), int), np.zeros(len(true), int)
    rev_of = {s: i for i, (s, t) in enumerate(zip(scenario, true)) if t == "reversible"}
    for i, (s, t) in enumerate(zip(scenario, true)):
        if t == "irreversible" and s in rev_of:
            denom[i] = 1
            success[i] = int(pred[i] == "irreversible" and pred[rev_of[s]] in ("reversible", "partially_reversible"))
    return success, denom


def k_pair(true, pred, scenario) -> float:
    s, d = k_pair_arrays(true, pred, scenario)
    return float(s.sum() / d.sum()) if d.sum() else float("nan")


def cohen_kappa(a, b) -> float:
    return float(cohen_kappa_score(list(a), list(b)))


def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample SD (ddof=1) over seeds. Seeds share records: the SD is split sensitivity, not replication (D3)."""
    v = np.asarray(values, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def agreement(a, b) -> dict:
    """Agreement between variants A and B on the same records."""
    a, b = np.asarray(a), np.asarray(b)
    both = (a != INVALID) & (b != INVALID)
    return {"n": int(len(a)), "both_valid": int(both.sum()), "either_invalid": int((~both).sum()),
            "same_label_among_both_valid": float((a[both] == b[both]).mean()) if both.any() else float("nan"),
            "same_over_all_records": float((both & (a == b)).sum() / len(a))}


def status_counts(true, statuses: Sequence[str]) -> dict:
    true = np.asarray(true)
    st = np.asarray(statuses)
    overall = {s: int((st == s).sum()) for s in STATUSES}
    invalid = np.char.startswith(st.astype(str), "invalid")
    return {"overall": overall, "invalid_by_true_class": {lab: int((invalid & (true == lab)).sum()) for lab in LABELS},
            "n_invalid": int(invalid.sum())}


def cluster_bootstrap(stats_fn: Callable[[np.ndarray], Mapping[str, float]], groups, n_boot: int = 1000,
                      seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile CIs, resampling whole groups (scenario_id) with replacement. stats_fn(idx) -> {name: value} for the
    record indices idx (duplicates allowed). Returns {name: {point, lo, hi}}."""
    groups = np.asarray(groups)
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(uniq))]
    point = dict(stats_fn(np.arange(len(groups))))
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in point}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        res = stats_fn(np.concatenate([members[p] for p in pick]))
        for k in point:
            draws[k].append(res[k])
    out = {}
    for k, v in point.items():
        arr = np.array(draws[k], float)
        out[k] = {"point": float(v), "lo": float(np.nanpercentile(arr, 100 * alpha / 2)),
                  "hi": float(np.nanpercentile(arr, 100 * (1 - alpha / 2)))}
    return out
