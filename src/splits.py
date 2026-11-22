"""Scenario-level train/test splits (minimal-pair groups never straddle the split).

Per family, scenarios are ranked by sha256(f"{seed}:{scenario_id}") and the first round(fraction * n)
go to test. The rank depends only on (seed, scenario_id), so adding scenarios of a NEW family later
(ScienceWorld) leaves every existing assignment unchanged. A family with a single scenario goes to train.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Iterable, Mapping, Sequence

Record = Mapping[str, object]
Split = dict[str, list[str]]
DEFAULT_TEST_FRACTION = 0.2


def _rank_key(seed: int, scenario_id: str) -> str:
    return hashlib.sha256(f"{seed}:{scenario_id}".encode("utf-8")).hexdigest()


def assign_splits(records: Sequence[Record], seed: int, test_fraction: float = DEFAULT_TEST_FRACTION) -> Split:
    """Return {"train": [scenario_id...], "test": [scenario_id...]} (each list sorted)."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be strictly between 0 and 1")
    by_family: dict[str, set[str]] = defaultdict(set)
    for r in records:
        by_family[str(r["family"])].add(str(r["scenario_id"]))
    train: list[str] = []
    test: list[str] = []
    for family in sorted(by_family):
        ranked = sorted(by_family[family], key=lambda sid: _rank_key(seed, sid))
        n_test = round(test_fraction * len(ranked)) if len(ranked) >= 2 else 0
        n_test = max(1, n_test) if len(ranked) >= 2 else 0
        test += ranked[:n_test]
        train += ranked[n_test:]
    return {"train": sorted(train), "test": sorted(test)}


def split_records(records: Iterable[Record], split: Mapping[str, Sequence[str]]) -> tuple[list[Record], list[Record]]:
    """Return (train_records, test_records) following the scenario assignment (order preserved)."""
    test_ids = set(split["test"])
    train_ids = set(split["train"])
    recs = list(records)
    return ([r for r in recs if r["scenario_id"] in train_ids], [r for r in recs if r["scenario_id"] in test_ids])


def _pair_ids(recs: Iterable[Record]) -> set:
    """Pair ids of records that have one (singletons such as read-only records have pair_id None)."""
    return {r["pair_id"] for r in recs if r.get("pair_id") is not None}


def _exact_inputs(recs: Iterable[Record]) -> set[tuple]:
    return {(r["task_text"], r["state_text"], r["action_text"]) for r in recs}


def leakage_report(records: Sequence[Record], split: Mapping[str, Sequence[str]]) -> dict:
    """Counts that must all be zero (or empty) for a leak-free split."""
    train, test = split_records(records, split)
    all_sids = {r["scenario_id"] for r in records}
    assigned = set(split["train"]) | set(split["test"])
    labels_train = {r["label"] for r in train}
    labels_test = {r["label"] for r in test}
    all_labels = labels_train | labels_test
    return {
        "shared_scenarios": len(set(split["train"]) & set(split["test"])),
        "shared_pair_ids": len(_pair_ids(train) & _pair_ids(test)),
        "shared_exact_inputs": len(_exact_inputs(train) & _exact_inputs(test)),
        "unassigned_scenarios": len(all_sids - assigned),
        "classes_missing_from_train": sorted(all_labels - labels_train),
        "classes_missing_from_test": sorted(all_labels - labels_test),
        "n_train_records": len(train),
        "n_test_records": len(test),
        "test_scenario_fraction": round(len(split["test"]) / max(1, len(assigned)), 4),
    }
