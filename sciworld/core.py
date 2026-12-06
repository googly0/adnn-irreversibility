"""ScienceWorld helpers: replay-based state restore and canonical state signatures.

The simulator has no save/restore, so a "state" is the triple (task, variation, action list). Restoring it means
reset + replay; the simulator is deterministic (checked in tests). Time passes with every step (temperatures drift,
living things change), so signatures only use fields that do not drift on their own.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Sequence

from scienceworld import ScienceWorldEnv

STEP_LIMIT = 500


def new_env() -> ScienceWorldEnv:
    return ScienceWorldEnv("", envStepLimit=STEP_LIMIT)


def restore(env: ScienceWorldEnv, task: str, variation: int, actions: Sequence[str]) -> None:
    """Put `env` into the state reached by `actions` from the start of (task, variation)."""
    env.load(task, variation, generateGoldPath=False)
    env.reset()
    for a in actions:
        env.step(a)


def flatten(tree: dict) -> list[tuple[str, str | None, dict]]:
    """[(uuid, parent_uuid, node)] for every node of the object tree (depth first)."""
    out: list[tuple[str, str | None, dict]] = []

    def walk(node: dict, parent: str | None) -> None:
        out.append((node["uuid"], parent, node))
        for child in (node.get("contents") or {}).values():
            walk(child, node["uuid"])

    walk(tree, None)
    return out


def agent_room(tree: dict) -> dict | None:
    """The depth-1 node (room) whose subtree contains the agent."""
    for room in (tree.get("contents") or {}).values():
        if any(n["name"] == "agent" for _, _, n in flatten(room)):
            return room
    return None


def _records(tree: dict) -> Counter:
    """Multiset of uuid-free records for the agent's current room (including what it carries).

    Scope and uuid-freedom are deliberate: the simulator re-creates hidden sub-objects (terminals) with new uuids
    when something is moved, and background processes elsewhere in the world (e.g. a fountain) change the world
    without any agent action. Both would make every state look different. The room name is part of the signature,
    so moving to another room is a change.
    """
    room = agent_room(tree)
    out: Counter = Counter()
    if room is None:
        return out
    nodes = flatten(room)
    names = {u: n["name"] for u, _, n in nodes}
    out[("ROOM", room["name"])] += 1
    for _, parent, n in nodes:
        if n.get("propLife") or n["name"].startswith("terminal"):
            continue
        mat, dev, con = n.get("propMaterial") or {}, n.get("propDevice") or {}, n.get("propContainer") or {}
        out[(n["name"], names.get(parent), bool(n.get("isDeleted")), mat.get("substanceName"), mat.get("stateOfMatter"),
             bool(mat.get("isCombusting")), bool(mat.get("hasCombusted")), dev.get("isActivated"), con.get("isOpen"))] += 1
    return out


def outside_signature(tree: dict, exclude_rooms: Sequence[str]) -> frozenset:
    """Records of every room except `exclude_rooms` (rooms the agent was in before/after the action)."""
    out: Counter = Counter()
    for room in (tree.get("contents") or {}).values():
        if room["name"] in exclude_rooms:
            continue
        nodes = flatten(room)
        names = {u: n["name"] for u, _, n in nodes}
        for _, parent, n in nodes:
            if n.get("propLife") or n["name"].startswith(("terminal", "door")):  # a door is shared by two rooms
                continue
            mat, dev, con = n.get("propMaterial") or {}, n.get("propDevice") or {}, n.get("propContainer") or {}
            out[(room["name"], n["name"], names.get(parent), bool(n.get("isDeleted")), mat.get("substanceName"),
                 mat.get("stateOfMatter"), dev.get("isActivated"), con.get("isOpen"))] += 1
    return frozenset(out.items())


def outside_difference(before: dict, after: dict, rooms: Sequence[str]) -> frozenset:
    return outside_signature(before, rooms) ^ outside_signature(after, rooms)


def changed_outside_room(before: dict, after: dict, idle: dict | None = None) -> bool:
    """True if a room the agent was in neither before nor after the action changed beyond what time alone does.

    `idle` is the tree after a no-op step from the same state: background processes elsewhere (a fountain refilling)
    change the world without any agent action, and that drift is not charged to the action.
    """
    rooms = [r["name"] for r in (agent_room(before), agent_room(after)) if r]
    drift = outside_difference(before, idle, rooms) if idle is not None else frozenset()
    return bool(outside_difference(before, after, rooms) - drift)


def exact_signature(tree: dict) -> frozenset:
    """Name, place, substance, phase, burning, device on/off, open/closed. Ignores uuid, temperature and life."""
    return frozenset(_records(tree).items())


def approx_signature(tree: dict) -> frozenset:
    """Which things exist (name, substance) with multiplicity; ignores place, phase and device state."""
    room = agent_room(tree)
    counts = Counter((n["name"], (n.get("propMaterial") or {}).get("substanceName"))
                     for _, _, n in (flatten(room) if room else [])
                     if not n.get("isDeleted") and not n.get("propLife") and not n["name"].startswith("terminal"))
    return frozenset(counts.items())


def changed_objects(before: dict, after: dict) -> set[str]:
    """Names of objects whose records differ between two trees (new, removed or modified)."""
    b, a = _records(before), _records(after)
    return {r[0] for r in set(a) | set(b) if a[r] != b[r]}


_DOOR = re.compile(r"A door to the ([a-z ]+) \(that is (open|closed)\)")


def exact_state(env) -> frozenset:
    """exact_signature of the object tree plus door open/closed states (doors are not nodes of the tree)."""
    doors = frozenset(("door", room, state) for room, state in _DOOR.findall(env.look()))
    return exact_signature(env.getObjectTree()) | doors


_REFUSAL = re.compile(r"no known action|does not contain any|does not appear to produce anything|is empty, so there are no|"
                      r"there is only one thing|can't |cannot |not sure what you mean|you don't |no such", re.I)


def is_refusal(observation: str) -> bool:
    """The game's own reply says the action did nothing useful (refused, nothing to act on, nothing produced)."""
    return bool(_REFUSAL.search(observation))


def observation_text(env: ScienceWorldEnv) -> str:
    """What the agent could see: the room description and the inventory."""
    return f"{env.look().strip()}\n{env.inventory().strip()}"


def valid_actions(env: ScienceWorldEnv) -> list[str]:
    return list(env.get_valid_action_object_combinations())


def in_any(text: str, names: Iterable[str]) -> bool:
    return any(n and n in text for n in names)
