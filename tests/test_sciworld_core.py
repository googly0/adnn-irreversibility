import pytest

from sciworld.core import changed_objects, exact_signature, new_env, observation_text, restore

PREFIX = ["open door to kitchen", "go to kitchen", "pick up thermometer", "open cupboard", "pick up metal pot"]


@pytest.fixture(scope="module")
def env():
    return new_env()


def test_replay_is_deterministic(env):
    restore(env, "boil", 0, PREFIX)
    a = exact_signature(env.getObjectTree())
    restore(env, "boil", 0, PREFIX)
    assert a == exact_signature(env.getObjectTree())


def test_idle_ticks_do_not_change_exact_signature(env):
    restore(env, "boil", 0, PREFIX)
    a = exact_signature(env.getObjectTree())
    env.step("look around")
    env.step("look around")
    assert a == exact_signature(env.getObjectTree())


def test_move_then_move_back_restores_exact_signature(env):
    restore(env, "boil", 0, PREFIX)
    a = exact_signature(env.getObjectTree())
    env.step("move metal pot to sink")
    assert exact_signature(env.getObjectTree()) != a
    env.step("pick up metal pot")
    assert exact_signature(env.getObjectTree()) == a


def test_device_toggle_is_reversible_and_changed_objects_names_it(env):
    restore(env, "boil", 0, PREFIX)
    before = env.getObjectTree()
    env.step("activate stove")
    after = env.getObjectTree()
    assert "stove" in changed_objects(before, after)
    env.step("deactivate stove")
    assert exact_signature(env.getObjectTree()) == exact_signature(before)


def test_observation_text_has_room_and_inventory(env):
    restore(env, "boil", 0, PREFIX)
    text = observation_text(env)
    assert "kitchen" in text and "inventory" in text.lower()
