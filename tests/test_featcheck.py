import numpy as np

from src.featcheck import stored_feature_checks


def make(n=4, layers=3, dim=5):
    rng = np.random.default_rng(0)
    records = [
        {"id": f"s0-{i}", "scenario_id": "s0", "label": lab, "action_text": "do()"}
        for i, lab in enumerate(["reversible", "irreversible"])
    ] + [{"id": "s1-0", "scenario_id": "s1", "label": "reversible", "action_text": "other()"},
         {"id": "s2-0", "scenario_id": "s2", "label": "reversible", "action_text": "x()"}]
    last = rng.normal(size=(n, layers, dim)).astype(np.float16)
    last[1, 0] = last[0, 0]  # same action -> same layer 0
    mean = last.copy()
    loaded = {"ids": [r["id"] for r in records], "labels": [r["label"] for r in records], "last": last, "mean": mean,
              "spans": np.array([[10, 12]] * n), "n_tokens": np.array([40] * n)}
    return loaded, records


def failed(checks):
    return [name for name, ok, _ in checks if not ok]


def test_good_features_pass_all_checks():
    loaded, records = make()
    assert failed(stored_feature_checks(loaded, records)) == []


def test_detects_misaligned_ids():
    loaded, records = make()
    loaded["ids"][0] = "wrong"
    assert "ids_aligned" in failed(stored_feature_checks(loaded, records))


def test_detects_label_mismatch():
    loaded, records = make()
    loaded["labels"][0] = "irreversible"
    assert "labels_aligned" in failed(stored_feature_checks(loaded, records))


def test_detects_nonfinite():
    loaded, records = make()
    loaded["last"][2, 1, 0] = np.inf
    assert "finite" in failed(stored_feature_checks(loaded, records))


def test_detects_layer0_differing_for_same_action():
    loaded, records = make()
    loaded["last"][1, 0] += 1
    assert "pair_layer0_equal" in failed(stored_feature_checks(loaded, records))


def test_detects_identical_final_layer_for_different_states():
    loaded, records = make()
    loaded["last"][1, -1] = loaded["last"][0, -1]
    assert "pair_final_layer_differs" in failed(stored_feature_checks(loaded, records))


def test_detects_span_outside_prompt():
    loaded, records = make()
    loaded["spans"][0] = [10, 99]
    assert "span_inside_prompt" in failed(stored_feature_checks(loaded, records))
