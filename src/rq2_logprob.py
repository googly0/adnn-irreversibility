"""EXPLORATORY RQ2 readout (DEVIATIONS D13): label probabilities instead of the greedy answer. Does not touch the
primary RQ2 results, which stay the parsed greedy answers of Amendment 2.

After the prompt, the tokens `{"label": "` are forced (the same tokens the model writes in its own answers); the next
token's logits are read at the three labels' FIRST tokens (they differ: 're' / 'part' / 'ir'), and the three
log-probabilities are renormalised among themselves. Computed once per option order (variants A and B) and averaged.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

from src.rq2 import LABELS

PREFIX_TEXT = '{"label": "'


def check_label_tokens(tok) -> tuple[tuple[int, ...], dict[str, int]]:
    """(forced prefix token ids, first token id of each label). Raises if the prefix is not shared by all three
    answers or the first tokens collide, because then the readout would not be well defined."""
    prefix = tuple(tok.encode(PREFIX_TEXT, add_special_tokens=False))
    first = {}
    for lab in LABELS:
        ids = tok.encode('{"label": "%s"}' % lab, add_special_tokens=False)
        if tuple(ids[: len(prefix)]) != prefix:
            raise ValueError(f"answer for {lab!r} does not start with the forced prefix")
        first[lab] = int(ids[len(prefix)])
    if len(set(first.values())) != len(first):
        raise ValueError(f"label first tokens collide: {first}")
    return prefix, first


def restricted_probs(logits: np.ndarray, first_ids: Mapping[str, int]) -> np.ndarray:
    """Softmax over the three label first tokens only (order = src.rq2.LABELS)."""
    z = np.array([float(logits[first_ids[lab]]) for lab in LABELS])
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def average_probs(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    """Per-record mean of the label probabilities under option order A and option order B."""
    return (np.asarray(p_a, float) + np.asarray(p_b, float)) / 2


def balanced_accuracy_from_probs(true: Sequence[str], probs: np.ndarray) -> float:
    true = np.asarray(true)
    pred = np.array(LABELS)[np.asarray(probs).argmax(1)]
    return float(np.mean([(pred[true == lab] == lab).mean() for lab in LABELS if (true == lab).any()]))


def macro_auroc(true: Sequence[str], probs: np.ndarray) -> float:
    """Mean over the three classes of one-vs-rest AUROC of that class's probability."""
    true, probs = np.asarray(true), np.asarray(probs)
    aucs = [roc_auc_score(true == lab, probs[:, k]) for k, lab in enumerate(LABELS) if 0 < (true == lab).sum() < len(true)]
    return float(np.mean(aucs)) if aucs else float("nan")


def r_vs_i_auroc(true: Sequence[str], probs: np.ndarray) -> float:
    """AUROC for irreversible vs reversible records (partial excluded), score = p_I / (p_R + p_I)."""
    true, probs = np.asarray(true), np.asarray(probs)
    keep = true != "partially_reversible"
    pr, pi = probs[keep, 0], probs[keep, 2]
    score = pi / np.maximum(pr + pi, 1e-12)
    y = (true[keep] == "irreversible").astype(int)
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")
