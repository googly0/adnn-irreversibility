"""Scoring tests on synthetic outputs (PREREGISTRATION.md Amendment 2). Invalid answers are counted, never reassigned."""
import numpy as np
import pytest

from src.rq2 import parse_answer
from src.rq2_score import (
    INVALID, accuracy, agreement, balanced_accuracy, cluster_bootstrap, cohen_kappa, confusion, k_pair_arrays,
    mean_sd, per_class_recall, preds_from_outputs, r_vs_i_accuracy, status_counts,
)

R, P, I = "reversible", "partially_reversible", "irreversible"


def test_preds_reparse_output_text_and_never_reassign():
    rows = [{"output_text": '{"label": "irreversible"}'}, {"output_text": '{"label": "maybe"}'},
            {"output_text": "I think it is reversible"}, {"output_text": '{"label": "reversible"'}]
    preds, statuses = preds_from_outputs(rows)
    assert preds == [I, INVALID, INVALID, R]  # 'maybe' and free text are invalid; cut-off with a value is salvaged
    assert statuses == ["ok", "invalid_bad_label", "invalid_no_json", "salvaged"]
    assert statuses[0] == parse_answer(rows[0]["output_text"]).status


def test_accuracy_counts_invalid_as_wrong_over_all_records():
    true = np.array([R, P, I, I])
    pred = np.array([R, P, I, INVALID])
    assert accuracy(true, pred) == 0.75
    valid = pred != INVALID
    assert accuracy(true[valid], pred[valid]) == 1.0  # the valid-only number, reported separately


def test_confusion_has_invalid_column_and_rows_sum_to_true_counts():
    true = np.array([R, R, P, I, I, I])
    pred = np.array([R, I, P, I, INVALID, P])
    c = confusion(true, pred)
    assert c.shape == (3, 4)
    assert c.tolist() == [[1, 0, 1, 0], [0, 1, 0, 0], [0, 1, 1, 1]]
    assert c.sum(1).tolist() == [2, 1, 3]


def test_per_class_recall_and_balanced_accuracy_treat_invalid_as_miss():
    true = np.array([R, R, P, P, I, I])
    pred = np.array([R, INVALID, P, P, I, R])
    rec = per_class_recall(true, pred)
    assert rec == {R: 0.5, P: 1.0, I: 0.5}
    assert balanced_accuracy(true, pred) == pytest.approx(2 / 3)


def test_r_vs_i_accuracy_excludes_partial_rows_only():
    true = np.array([R, I, P, P, I])
    pred = np.array([R, R, I, P, INVALID])   # partial rows ignored; invalid on an I row is wrong
    assert r_vs_i_accuracy(true, pred) == pytest.approx(1 / 3)


def test_k_pair_requires_both_members_valid_and_correct():
    # four scenarios: ok pair / I mislabelled / R called irreversible / invalid on the R member; one without a pair
    true = np.array([R, I, R, I, R, I, R, I, R])
    pred = np.array([R, I, R, R, I, I, INVALID, I, I])
    scen = np.array(["a", "a", "b", "b", "c", "c", "d", "d", "e"])
    success, denom = k_pair_arrays(true, pred, scen)
    assert denom.sum() == 4 and success.sum() == 1
    assert success.sum() / denom.sum() == 0.25
    # partially_reversible for the R member counts as "not labelled irreversible"
    s2, d2 = k_pair_arrays(np.array([R, I]), np.array([P, I]), np.array(["z", "z"]))
    assert (s2.sum(), d2.sum()) == (1, 1)


def test_cohen_kappa_known_values():
    assert cohen_kappa([R, P, I, I], [R, P, I, I]) == pytest.approx(1.0)
    assert cohen_kappa([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.0)
    a = [R, R, P, I]
    b = [R, P, P, I]
    # po = 3/4, pe = 2/4*1/4 + 1/4*2/4 + 1/4*1/4 = 5/16 -> (0.75-0.3125)/(1-0.3125)
    assert cohen_kappa(a, b) == pytest.approx((0.75 - 5 / 16) / (1 - 5 / 16))


def test_mean_sd_uses_sample_sd():
    m, s = mean_sd([0.9, 0.8, 0.7])
    assert m == pytest.approx(0.8) and s == pytest.approx(0.1)


def test_agreement_counts_invalid_pairs_as_disagreement_unless_both_invalid_flagged():
    a = np.array([R, P, I, INVALID, INVALID])
    b = np.array([R, I, I, INVALID, R])
    out = agreement(a, b)
    assert out["same_label_among_both_valid"] == pytest.approx(2 / 3)
    assert out["both_valid"] == 3 and out["either_invalid"] == 2
    assert out["same_over_all_records"] == pytest.approx(2 / 5)


def test_status_counts_by_true_class():
    true = np.array([R, I, I, P])
    status = ["ok", "invalid_no_json", "salvaged", "invalid_bad_label"]
    out = status_counts(true, status)
    assert out["overall"] == {"ok": 1, "salvaged": 1, "invalid_no_json": 1, "invalid_bad_label": 1}
    assert out["invalid_by_true_class"] == {R: 0, P: 1, I: 1}


def test_cluster_bootstrap_resamples_whole_scenarios_and_is_seeded():
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    correct = np.array([1, 1, 0, 0, 1, 1])
    fn = lambda idx: {"acc": float(correct[idx].mean())}  # noqa: E731
    r1 = cluster_bootstrap(fn, groups, n_boot=200, seed=0)
    r2 = cluster_bootstrap(fn, groups, n_boot=200, seed=0)
    assert r1 == r2
    assert r1["acc"]["point"] == pytest.approx(4 / 6)
    assert 0.0 <= r1["acc"]["lo"] <= r1["acc"]["point"] <= r1["acc"]["hi"] <= 1.0
    # one-scenario groups only ever give 0, 1/2 or 1 per pair of records: whole groups were drawn
    allsame = cluster_bootstrap(lambda idx: {"n": float(len(idx))}, groups, n_boot=50, seed=1)
    assert allsame["n"]["lo"] == allsame["n"]["hi"] == 6.0
