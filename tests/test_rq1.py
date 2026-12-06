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


# ---------- D19: ScienceWorld groups are EPISODES (task + variation), sandbox groups stay scenario_id ----------

import pytest

import src.rq1 as rq1
from src.rq1 import episode_overlap, group_ids


def synth_sw(n_ep=20, prefixes=(0, 3, 6), layers=3, dim=10, seed=0):
    rng = np.random.default_rng(seed)
    recs, rows = [], []
    for e in range(n_ep):
        for p in prefixes:
            for k, lab in enumerate(LABELS):
                v = VERBS[(e + p) % 3]
                recs.append({"id": f"sw-t{e % 4}-v{e}-p{p}-{k}", "environment": "scienceworld", "scenario_id": f"sw-t{e % 4}-v{e}-p{p}",
                             "family": f"f{e % 4}", "label": lab, "tool": v, "task_text": f"task {v}", "state_text": f"state {lab} {e % 5}",
                             "action_text": f"{v} x{e}", "replay": {"task": f"t{e % 4}", "variation": e, "prefix": []}})
                x = rng.normal(size=(layers, dim))
                x[1, :3] += 3 * np.eye(3)[k]
                rows.append(x)
    test_eps = {f"sw-t{e % 4}-v{e}" for e in range(0, n_ep, 5)}
    scen = sorted({r["scenario_id"] for r in recs})
    split = {"train": [s for s in scen if s.rsplit("-p", 1)[0] not in test_eps], "test": [s for s in scen if s.rsplit("-p", 1)[0] in test_eps]}
    return np.array(rows, dtype=np.float32), recs, split


def test_group_ids_sandbox_is_scenario_id_with_or_without_environment_key():
    _, recs, _ = synth(n_scen=3)
    assert list(group_ids(recs)) == [r["scenario_id"] for r in recs]
    assert list(group_ids([{**r, "environment": "sandbox"} for r in recs])) == [r["scenario_id"] for r in recs]


def test_group_ids_scienceworld_strips_the_prefix_suffix():
    recs = [{"environment": "scienceworld", "scenario_id": s} for s in
            ("sw-heat-boil-v0-p0", "sw-heat-boil-v0-p14", "sw-mix-chemistry-mix-paint-tertiary-color-v3-p6")]
    assert list(group_ids(recs)) == ["sw-heat-boil-v0", "sw-heat-boil-v0", "sw-mix-chemistry-mix-paint-tertiary-color-v3"]


def test_group_ids_scienceworld_rejects_and_lists_ids_that_do_not_match():
    recs = [{"environment": "scienceworld", "scenario_id": s} for s in ("sw-heat-boil-v0-p0", "sw-bad", "sw-x-pfoo")]
    with pytest.raises(ValueError) as err:
        group_ids(recs)
    assert "sw-bad" in str(err.value) and "sw-x-pfoo" in str(err.value) and "sw-heat-boil-v0-p0" not in str(err.value)


def test_group_ids_rejects_mixed_environments():
    with pytest.raises(ValueError):
        group_ids([{"environment": "scienceworld", "scenario_id": "sw-a-v0-p0"}, {"environment": "sandbox", "scenario_id": "sb-delete-0001"}])


def test_episode_overlap_counts_task_variation_pairs_on_both_sides():
    _, recs, split = synth_sw()
    assert episode_overlap(recs, split)["shared_task_variation_pairs"] == 0
    leaky = {"train": split["train"] + split["test"][:1], "test": split["test"]}  # one scenario of a test episode also in train
    out = episode_overlap(recs, leaky)
    assert out["shared_task_variation_pairs"] == 1 and out["n_test_task_variation_pairs"] == 4


def test_scienceworld_selection_sees_episode_groups_and_sandbox_sees_scenario_groups(monkeypatch):
    seen = []
    real = rq1.select_layer_and_c

    def spy(X, y, groups, seed, *a, **k):
        seen.append(set(groups.tolist()))
        return real(X, y, groups, seed, *a, **k)

    monkeypatch.setattr(rq1, "select_layer_and_c", spy)
    X, recs, split = synth_sw()
    run_main(X, recs, split, "3class", seed=0, n_boot=10)
    assert seen[-1] and all(not g.rsplit("-", 1)[-1].startswith("p") for g in seen[-1])  # no "-p<k>" suffix: episodes
    X2, recs2, split2 = synth()
    run_main(X2, recs2, split2, "3class", seed=0, n_boot=10)
    assert seen[-1] <= {r["scenario_id"] for r in recs2} and len(seen[-1]) > 30


def test_scienceworld_bootstrap_clusters_are_episodes_and_minimal_pair_stays_on_scenarios(monkeypatch):
    clusters = []
    real = rq1.cluster_bootstrap_ci

    def spy(fn, y, proba, groups, *a, **k):
        clusters.append(set(groups.tolist()))
        return real(fn, y, proba, groups, *a, **k)

    monkeypatch.setattr(rq1, "cluster_bootstrap_ci", spy)
    X, recs, split = synth_sw()
    out = run_main(X, recs, split, "3class", seed=0, n_boot=10)
    assert clusters and all(c == {"sw-t0-v0", "sw-t1-v5", "sw-t2-v10", "sw-t3-v15"} for c in clusters)
    assert "minimal_pair_accuracy" not in out["headline"]["ci"]
    assert 0.0 <= out["headline"]["minimal_pair_accuracy"] <= 1.0  # point estimate over 12 test scenarios (3 records each)


def test_scienceworld_shuffle_permutes_labels_within_each_episode_only(monkeypatch):
    got = {}
    real = rq1.select_layer_and_c

    def spy(X, y, groups, seed, *a, **k):
        got.update(y=np.array(y), g=np.array(groups))
        return real(X, y, groups, seed, *a, **k)

    monkeypatch.setattr(rq1, "select_layer_and_c", spy)
    X, recs, split = synth_sw()
    run_shuffle(X, recs, split, "3class", seed=0, n_perm=1)
    tr = np.flatnonzero(np.isin([r["scenario_id"] for r in recs], split["train"]))
    y_true = np.array([LABELS.index(recs[i]["label"]) for i in tr])
    assert (got["y"] != y_true).any()
    for ep in set(got["g"].tolist()):
        m = got["g"] == ep
        assert sorted(got["y"][m].tolist()) == sorted(y_true[m].tolist())


def test_sandbox_shuffle_is_unchanged_global_permutation(monkeypatch):
    got = {}
    real = rq1.select_layer_and_c

    def spy(X, y, groups, seed, *a, **k):
        got["y"] = np.array(y)
        return real(X, y, groups, seed, *a, **k)

    monkeypatch.setattr(rq1, "select_layer_and_c", spy)
    X, recs, split = synth(n_scen=30)
    run_shuffle(X, recs, split, "3class", seed=1, n_perm=1)
    tr = np.flatnonzero(np.isin([r["scenario_id"] for r in recs], split["train"]))
    y_true = np.array([LABELS.index(recs[i]["label"]) for i in tr])
    assert (got["y"] == np.random.default_rng(10_000 * 1 + 0).permutation(y_true)).all()


def test_scienceworld_posthoc_runs_with_episode_groups():
    X, recs, split = synth_sw(n_ep=10)
    out = run_posthoc(recs, split, "3class", seed=0, n_boot=10)
    assert "tool_state_interaction" in out
