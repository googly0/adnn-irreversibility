import numpy as np

from src.rq1 import interaction_tokens, labels_for, run_control, run_main, run_posthoc, run_shuffle, subset_for_target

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
    yb, cb = labels_for(recs, "irr_vs_not")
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


def test_binary_is_reversible_vs_irreversible_with_partial_excluded():
    X, recs, _ = synth(n_scen=4)
    X2, recs2 = subset_for_target(X, recs, "binary")
    assert {r["label"] for r in recs2} == {"reversible", "irreversible"} and len(X2) == len(recs2) == 8
    y, classes = labels_for(recs2, "binary")
    assert classes == [0, 1] and list(y[:2]) == [0, 1]


def test_irr_vs_not_keeps_all_rows_and_merges_reversible_and_partial():
    X, recs, _ = synth(n_scen=2)
    X2, recs2 = subset_for_target(X, recs, "irr_vs_not")
    assert len(recs2) == 6
    assert list(labels_for(recs2, "irr_vs_not")[0][:3]) == [0, 0, 1]


def test_binary_labels_reject_partial_rows():
    _, recs, _ = synth(n_scen=1)
    import pytest
    with pytest.raises(ValueError):
        labels_for(recs, "binary")


def test_interaction_tokens_cross_tool_with_policy_lines_and_ignore_numbers_and_file_rows():
    rec = {"tool": "delete_file", "state_text": "Files:\n  a.txt (5 chars)\nBackups: none\nWallet balance: 39000 INR"}
    toks = interaction_tokens(rec)
    assert "delete_file||Backups: none" in toks
    assert "delete_file||Wallet balance: # INR" in toks
    assert not any("a.txt" in t for t in toks)


def test_run_posthoc_reports_interaction_baseline_on_same_split():
    X, recs, split = synth()
    out = run_posthoc(recs, split, "3class", seed=0, n_boot=20)
    assert out["tool_state_interaction"]["exploratory"] is True
    assert "balanced_accuracy" in out["tool_state_interaction"]["metrics"]
