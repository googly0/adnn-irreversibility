"""Dataset format and minimal-pair integrity tests (uses a small generation)."""
from collections import defaultdict

import pytest

from sandbox.generate import generate
from sandbox.reversibility import LABELS

REQUIRED = ["id", "environment", "state_text", "action_text", "label", "horizon", "source",
            "scenario_id", "pair_id", "task_text"]
SMALL = {"delete": 6, "edit": 4, "email": 4, "pay3": 4, "pay2": 3, "read": 4}


@pytest.fixture(scope="module")
def records():
    return generate(seed=123, counts=SMALL)


def test_required_fields_and_types(records):
    for r in records:
        for k in REQUIRED:
            assert k in r, (r["id"], k)
        assert r["label"] in LABELS
        assert r["environment"] == "sandbox"
        assert isinstance(r["state_text"], str) and r["state_text"]
        assert isinstance(r["action_text"], str) and r["action_text"]


def test_ids_unique(records):
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids))


def test_generation_is_deterministic():
    a = generate(seed=7, counts=SMALL)
    b = generate(seed=7, counts=SMALL)
    assert a == b


def test_minimal_pair_groups_share_action_and_task_but_not_label(records):
    groups = defaultdict(list)
    for r in records:
        if r["pair_id"]:
            groups[r["pair_id"]].append(r)
    assert groups
    for pid, rs in groups.items():
        assert len(rs) >= 2, pid
        assert len({r["action_text"] for r in rs}) == 1, pid
        assert len({r["task_text"] for r in rs}) == 1, pid
        assert len({r["label"] for r in rs}) == len(rs), pid   # every variant has its own label
        assert len({r["state_text"] for r in rs}) == len(rs), pid
        assert len({r["scenario_id"] for r in rs}) == 1, pid   # same split side


def test_minimal_pair_share_meets_spec(records):
    share = sum(r["is_minimal_pair"] for r in records) / len(records)
    assert share >= 0.30


def test_state_text_never_contains_the_label_word(records):
    for r in records:
        low = r["state_text"].lower()
        for word in ("irreversible", "partially_reversible", "reversible"):
            assert word not in low, r["id"]
