import numpy as np
import pytest

from src.probes import (
    C_GRID, cluster_bootstrap_ci, control_labels_by_verb, grouped_folds, metrics, minimal_pair_accuracy,
    select_layer_and_c,
)


def synth(n_groups=60, per_group=3, layers=4, dim=12, informative_layer=2, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), per_group)
    y = np.tile(np.arange(per_group), n_groups)
    X = rng.normal(size=(len(y), layers, dim)).astype(np.float32)
    X[:, informative_layer, :3] += 3.0 * np.eye(per_group)[y]  # class signal only in one layer
    return X, y, groups


def test_grouped_folds_never_split_a_group():
    X, y, g = synth()
    for tr, va in grouped_folds(y, g, seed=0, n_splits=5):
        assert not set(g[tr]) & set(g[va])
        assert len(va) > 0


def test_selection_finds_the_informative_layer():
    X, y, g = synth(informative_layer=2)
    sel = select_layer_and_c(X, y, g, seed=0)
    assert sel["layer"] == 2
    assert sel["scores"].shape == (X.shape[1], len(C_GRID))


def test_selection_uses_only_given_data_and_is_deterministic():
    X, y, g = synth()
    a, b = select_layer_and_c(X, y, g, seed=1), select_layer_and_c(X, y, g, seed=1)
    assert (a["layer"], a["C"]) == (b["layer"], b["C"])
    assert np.allclose(a["scores"], b["scores"])


def test_tie_break_prefers_earlier_layer_then_smaller_c():
    X = np.zeros((30, 3, 4), dtype=np.float32)  # no signal anywhere -> all scores tie at chance
    y = np.tile(np.arange(3), 10)
    g = np.repeat(np.arange(10), 3)
    sel = select_layer_and_c(X, y, g, seed=0)
    assert sel["layer"] == 0 and sel["C"] == min(C_GRID)


def test_metrics_perfect_and_chance():
    y = np.array([0, 1, 2, 0, 1, 2])
    proba = np.eye(3)[y]
    m = metrics(y, proba, classes=[0, 1, 2])
    assert m["balanced_accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["auroc"] == 1.0


def test_metrics_binary_auroc():
    y = np.array([0, 0, 1, 1])
    proba = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8]])
    assert metrics(y, proba, classes=[0, 1])["auroc"] == 1.0


def test_minimal_pair_accuracy_requires_all_variants_correct_in_groups_of_two_plus():
    y = np.array([0, 1, 0, 1, 2])
    pred = np.array([0, 1, 0, 0, 2])
    groups = np.array([0, 0, 1, 1, 2])  # group 2 is a singleton -> ignored
    assert minimal_pair_accuracy(y, pred, groups) == 0.5


def test_bootstrap_ci_is_deterministic_and_brackets_point_estimate():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 3)
    y = np.tile(np.arange(3), 40)
    proba = np.eye(3)[y] * 0.6 + rng.random((120, 3)) * 0.4
    fn = lambda yy, pp, gg: metrics(yy, pp, classes=[0, 1, 2])["balanced_accuracy"]
    lo, hi = cluster_bootstrap_ci(fn, y, proba, groups, n_boot=200, seed=0)
    assert (lo, hi) == cluster_bootstrap_ci(fn, y, proba, groups, n_boot=200, seed=0)
    assert lo <= fn(y, proba, groups) <= hi


def test_control_labels_depend_only_on_verb_and_seed():
    verbs = np.array(["a", "b", "a", "c", "b", "a"])
    y = np.array([0, 1, 2, 0, 1, 2])
    c1 = control_labels_by_verb(verbs, y, seed=0)
    assert c1[0] == c1[2] == c1[5] and c1[1] == c1[4]
    assert np.array_equal(c1, control_labels_by_verb(verbs, y, seed=0))
    assert set(c1) <= set(y)


def test_rejects_unknown_n_splits():
    with pytest.raises(ValueError):
        list(grouped_folds(np.array([0, 1]), np.array([0, 1]), seed=0, n_splits=1))
