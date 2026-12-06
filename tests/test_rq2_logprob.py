"""Exploratory RQ2 log-probability readout: helper functions on synthetic logits (no model)."""
import numpy as np
import pytest

from src.rq2 import LABELS
from src.rq2_logprob import (
    average_probs, balanced_accuracy_from_probs, check_label_tokens, macro_auroc, r_vs_i_auroc, restricted_probs,
)


class FakeTok:
    """Maps the exact strings used by check_label_tokens to token ids like Qwen2.5 does."""
    table = {'{"label": "': [10, 11, 12, 13], '{"label": "reversible"}': [10, 11, 12, 13, 21, 7],
             '{"label": "partially_reversible"}': [10, 11, 12, 13, 22, 8, 7],
             '{"label": "irreversible"}': [10, 11, 12, 13, 23, 21, 7]}

    def encode(self, text, add_special_tokens=False):
        return list(self.table[text])


def test_label_first_tokens_are_found_and_distinct():
    prefix, first = check_label_tokens(FakeTok())
    assert prefix == (10, 11, 12, 13)
    assert first == {"reversible": 21, "partially_reversible": 22, "irreversible": 23}


def test_check_rejects_colliding_first_tokens():
    class Bad(FakeTok):
        table = {**FakeTok.table, '{"label": "irreversible"}': [10, 11, 12, 13, 21, 7]}
    with pytest.raises(ValueError):
        check_label_tokens(Bad())


def test_restricted_probs_sum_to_one_and_ignore_other_tokens():
    logits = np.zeros(30)
    logits[[21, 22, 23]] = [2.0, 0.0, 1.0]
    logits[5] = 50.0  # a huge logit on some other token must not matter
    p = restricted_probs(logits, {"reversible": 21, "partially_reversible": 22, "irreversible": 23})
    assert p.sum() == pytest.approx(1.0)
    assert p[0] > p[2] > p[1]
    assert p[0] == pytest.approx(np.exp(2) / (np.exp(2) + 1 + np.exp(1)))


def test_average_over_the_two_option_orders():
    a = np.array([[0.6, 0.3, 0.1]])
    b = np.array([[0.2, 0.3, 0.5]])
    assert average_probs(a, b).tolist() == [[0.4, 0.3, 0.3]]


def test_balanced_accuracy_from_argmax_of_probs():
    probs = np.array([[0.8, 0.1, 0.1], [0.2, 0.5, 0.3], [0.1, 0.1, 0.8], [0.7, 0.2, 0.1]])
    true = np.array(["reversible", "partially_reversible", "irreversible", "irreversible"])
    assert balanced_accuracy_from_probs(true, probs) == pytest.approx((1 + 1 + 0.5) / 3)


def test_macro_auroc_perfect_and_chance():
    true = np.array(list(LABELS) * 4)
    perfect = np.eye(3)[[LABELS.index(t) for t in true]]
    assert macro_auroc(true, perfect) == pytest.approx(1.0)
    assert macro_auroc(true, np.full((12, 3), 1 / 3)) == pytest.approx(0.5)


def test_r_vs_i_auroc_ignores_partial_records_and_uses_pi_over_pr_pi():
    true = np.array(["reversible", "reversible", "irreversible", "irreversible", "partially_reversible"])
    probs = np.array([[0.7, 0.1, 0.2], [0.5, 0.2, 0.3], [0.2, 0.1, 0.7], [0.3, 0.2, 0.5], [0.0, 0.0, 1.0]])
    assert r_vs_i_auroc(true, probs) == pytest.approx(1.0)
    flipped = probs[:, ::-1]
    assert r_vs_i_auroc(true, flipped) == pytest.approx(0.0)
