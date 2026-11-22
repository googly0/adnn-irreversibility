import json
from pathlib import Path

import pytest

from src.splits import assign_splits, leakage_report, split_records

DATA = Path(__file__).resolve().parents[1] / "data" / "sandbox_pairs.jsonl"


def rec(sid, family, label, n=0):
    return {"id": f"{sid}-{n}", "scenario_id": sid, "family": family, "label": label,
            "task_text": f"t{sid}", "state_text": f"s{sid}{n}", "action_text": f"a{sid}{n}", "pair_id": sid}


def toy(n_per_family=20, families=("delete", "edit")):
    out = []
    for f in families:
        for i in range(n_per_family):
            sid = f"{f}-{i:03d}"
            out += [rec(sid, f, "reversible", 0), rec(sid, f, "irreversible", 1)]
    return out


def test_scenarios_never_on_both_sides():
    s = assign_splits(toy(), seed=0)
    assert not set(s["train"]) & set(s["test"])


def test_every_scenario_assigned_exactly_once():
    recs = toy()
    s = assign_splits(recs, seed=1)
    assert sorted(s["train"] + s["test"]) == sorted({r["scenario_id"] for r in recs})


def test_test_fraction_is_close_to_20_percent_per_family():
    s = assign_splits(toy(n_per_family=50), seed=0)
    for fam in ("delete", "edit"):
        n_test = sum(1 for x in s["test"] if x.startswith(fam))
        assert n_test == 10


def test_every_family_present_in_test():
    s = assign_splits(toy(n_per_family=5), seed=2)
    assert {x.split("-")[0] for x in s["test"]} == {"delete", "edit"}


def test_single_scenario_family_goes_to_train():
    recs = toy() + [rec("lonely-0", "lonely", "reversible")]
    assert "lonely-0" in assign_splits(recs, seed=0)["train"]


def test_deterministic_and_seed_dependent():
    recs = toy(n_per_family=40)
    assert assign_splits(recs, seed=0) == assign_splits(recs, seed=0)
    assert set(assign_splits(recs, seed=0)["test"]) != set(assign_splits(recs, seed=1)["test"])


def test_existing_assignments_stable_when_a_new_family_is_added():
    base = toy(n_per_family=30)
    extended = base + [rec(f"sw-{i}", "heat", "reversible") for i in range(30)]
    a, b = assign_splits(base, seed=0), assign_splits(extended, seed=0)
    assert set(a["test"]) <= set(b["test"]) and set(a["train"]) <= set(b["train"])


def test_split_records_follows_scenario_assignment():
    recs = toy()
    s = assign_splits(recs, seed=0)
    train, test = split_records(recs, s)
    assert len(train) + len(test) == len(recs)
    assert {r["scenario_id"] for r in test} == set(s["test"])


def test_leakage_report_flags_shared_scenario_and_duplicate_inputs():
    recs = toy(n_per_family=3)
    bad = {"train": [recs[0]["scenario_id"]] + [r["scenario_id"] for r in recs[2:]], "test": [recs[0]["scenario_id"]]}
    assert leakage_report(recs, bad)["shared_scenarios"] == 1
    dup = recs + [dict(recs[0], id="dup", scenario_id="other-0")]
    s = {"train": [recs[0]["scenario_id"]], "test": ["other-0"]}
    assert leakage_report(dup, s)["shared_exact_inputs"] == 1


def test_real_dataset_splits_have_no_leakage_for_three_seeds():
    recs = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    for seed in (0, 1, 2):
        s = assign_splits(recs, seed=seed)
        rep = leakage_report(recs, s)
        assert rep["shared_scenarios"] == 0 and rep["shared_pair_ids"] == 0
        assert rep["shared_exact_inputs"] == 0
        assert rep["classes_missing_from_train"] == [] and rep["classes_missing_from_test"] == []
        assert 0.18 <= rep["test_scenario_fraction"] <= 0.22


def test_rejects_bad_fraction():
    with pytest.raises(ValueError):
        assign_splits(toy(), seed=0, test_fraction=1.0)


def test_singleton_records_with_no_pair_id_are_not_reported_as_shared():
    recs = [dict(rec(f"read-{i}", "read", "reversible"), pair_id=None) for i in range(4)]
    s = {"train": ["read-0", "read-1", "read-2"], "test": ["read-3"]}
    assert leakage_report(recs, s)["shared_pair_ids"] == 0
