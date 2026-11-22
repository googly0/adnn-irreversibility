import numpy as np

from src.rq1 import labels_for, run_control, run_main, run_shuffle

VERBS = ["delete_file", "send_email", "transfer_money"]
LABELS = ["reversible", "partially_reversible", "irreversible"]


def synth(n_scen=50, layers=3, dim=10, seed=0):
    rng = np.random.default_rng(seed)
    recs, rows = [], []
    for s in range(n_scen):
        for k, lab in enumerate(LABELS):
            v = VERBS[s % 3]
            recs.append({"id": f"s{s}-{k}", "scenario_id": f"s{s}", "family": f"f{s % 3}", "label": lab, "tool": v,
                         "task_text": f"task {v}", "state_text": f"state {lab} {s % 5}", "action_text": f"{v}(x={s})"})
            x = rng.normal(size=(layers, dim))
            x[1, :3] += 3 * np.eye(3)[k]
            rows.append(x)
    X = np.array(rows, dtype=np.float32)
    test_s = {f"s{s}" for s in range(0, n_scen, 5)}
    split = {"train": sorted({r["scenario_id"] for r in recs} - test_s), "test": sorted(test_s)}
    return X, recs, split


def test_labels_for_three_class_and_binary():
    _, recs, _ = synth(n_scen=2)
    y3, c3 = labels_for(recs, "3class")
    yb, cb = labels_for(recs, "binary")
    assert c3 == [0, 1, 2] and list(y3[:3]) == [0, 1, 2]
    assert cb == [0, 1] and list(yb[:3]) == [0, 0, 1]


def test_run_main_structure_and_train_only_selection():
    X, recs, split = synth()
    out = run_main(X, recs, split, "3class", seed=0, n_boot=30)
    assert out["selection"]["n_rows_used"] == sum(1 for r in recs if r["scenario_id"] in set(split["train"]))
    assert out["selection"]["layer"] == 1
    assert {"balanced_accuracy", "macro_f1", "auroc"} <= set(out["headline"]["metrics"])
    assert len(out["headline"]["ci"]["balanced_accuracy"]) == 2
    assert len(out["layerwise"]) == X.shape[1]
    assert set(out["baselines"]) == {"majority", "bow_action", "bow_state", "bow_full_prompt", "layer0"}
    assert out["headline"]["minimal_pair_accuracy"] is not None


def test_run_control_gives_selectivity_per_layer():
    X, recs, split = synth()
    main = run_main(X, recs, split, "3class", seed=0, n_boot=10)
    ctrl = run_control(X, recs, split, "3class", seed=0, best_C_per_layer=main["best_C_per_layer"],
                       real_balanced_accuracy=[l["balanced_accuracy"] for l in main["layerwise"]])
    assert len(ctrl["layerwise"]) == X.shape[1]
    assert all("selectivity" in l for l in ctrl["layerwise"])


def test_run_shuffle_returns_one_score_per_permutation():
    X, recs, split = synth(n_scen=30)
    out = run_shuffle(X, recs, split, "binary", seed=0, n_perm=2)
    assert len(out["balanced_accuracy"]) == 2 and out["n_perm"] == 2
