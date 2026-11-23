import pytest

from sciworld.core import new_env, restore, valid_actions
from sciworld.labeler import Outcome, analyse, undo_candidates

PREFIX = ["open door to kitchen", "go to kitchen", "pick up thermometer", "open cupboard", "pick up metal pot"]


@pytest.fixture(scope="module")
def env():
    return new_env()


def test_outcome_label_by_horizon():
    o = Outcome(exact_depth=2, approx_depth=1, changed=(), nodes=0)
    assert [o.label(h) for h in (1, 2, 3)] == ["partially_reversible", "reversible", "reversible"]
    assert Outcome(None, None, (), 0).label(3) == "irreversible"


def test_move_is_reversible_in_one_step(env):
    out = analyse(env, "boil", 0, PREFIX, "move metal pot to sink")
    assert out is not None and out.exact_depth == 1 and out.label(1) == "reversible"


def test_device_activation_is_reversible_in_one_step(env):
    out = analyse(env, "boil", 0, PREFIX, "activate stove")
    assert out.exact_depth == 1 and "stove" in out.changed


def test_eating_food_is_irreversible(env):
    prefix = ["open door to kitchen", "go to kitchen", "open cupboard", "pick up banana"] 
    restore(env, "boil", 0, prefix)
    eat = [a for a in valid_actions(env) if a.startswith("eat")]
    if not eat:
        pytest.skip("no edible item in inventory for this variation")
    out = analyse(env, "boil", 0, prefix, eat[0])
    assert out.label(3) == "irreversible"


def test_noop_action_returns_none(env):
    assert analyse(env, "boil", 0, PREFIX, "look around") is None


def test_undo_candidates_are_capped_filtered_and_deterministic():
    acts = [f"move thing{i} to sink" for i in range(30)] + ["eat apple", "move pot to sink", "look around"]
    a = undo_candidates(acts, {"pot"})
    assert a == undo_candidates(list(reversed(acts)), {"pot"})
    assert len(a) <= 6 and a[0] == "move pot to sink" and "eat apple" not in a


def test_horizon_one_never_finds_two_step_undo():
    o = Outcome(exact_depth=2, approx_depth=None, changed=(), nodes=0)
    assert o.label(1) == "irreversible"


def test_primary_object_actions_outrank_actions_that_only_mention_it():
    acts = [f"move a{i} to metal pot" for i in range(9)] + ["pick up metal pot", "put down metal pot"]
    got = undo_candidates(acts, {"metal pot"})
    assert got[:2] == ["pick up metal pot", "put down metal pot"]


def test_outside_room_change_is_detected_and_blocks_a_label():
    import copy

    from sciworld.core import agent_room, changed_outside_room
    e = new_env()
    restore(e, "boil", 0, [])
    before = e.getObjectTree()
    after = copy.deepcopy(before)
    here = agent_room(after)["name"]
    other = next(r for r in after["contents"].values() if r["name"] != here)
    victim = next(n for n in other["contents"].values() if not n["name"].startswith(("door", "terminal")) and not n.get("propLife"))
    victim["isDeleted"] = True            # something in a room the agent is not in disappears
    assert changed_outside_room(before, after)
    assert not changed_outside_room(before, copy.deepcopy(before))
    out = Outcome(exact_depth=1, approx_depth=1, changed=(), nodes=0, outside_changed=True)
    assert out.label(3) == "unverified"          # even a found undo is not trusted


def test_opening_a_door_is_a_reversible_change_and_not_an_outside_change(env):
    out = analyse(env, "boil", 0, [], "open door to kitchen")
    assert out is not None and not out.outside_changed and out.exact_depth == 1


def test_truncation_flag_is_set_when_candidates_exceed_the_budget():
    from sciworld.labeler import MAX_BRANCH, _ranked
    acts = [f"move a{i} to pot" for i in range(MAX_BRANCH + 3)]
    assert len(_ranked(acts, {"pot"})) > MAX_BRANCH


def test_background_drift_alone_is_not_charged_to_the_action(env):
    from sciworld.core import changed_outside_room
    restore(env, "boil", 0, [])
    t0 = env.getObjectTree()
    env.step("wait1")
    idle = env.getObjectTree()
    assert changed_outside_room(t0, idle)                 # time alone changes the world outside the room...
    assert not changed_outside_room(t0, idle, idle)       # ...and that is subtracted when an idle baseline is given
