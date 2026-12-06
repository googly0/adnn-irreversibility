"""Automatic reversibility labels for ScienceWorld actions (pruned BFS, horizon H <= 3).

Definition (mirrors sandbox/reversibility.py, adapted to a physical simulator):
  exact state      sciworld.core.exact_signature (identity, place, substance, phase, burning, device, open/closed).
  reversible       the exact pre-action state is reached again within H further actions
  partially        not exact, but the same things still exist (approx_signature: names + substances) within H actions
  irreversible     neither within H actions (e.g. an object is eaten, a substance is mixed into a new one)
Pruning: the undo search only tries valid actions that (a) use an allowed verb and (b) mention an object the
candidate action changed (plus movement actions when the agent itself moved), at most MAX_BRANCH per node,
deduplicated on the exact signature. Limitation to report: the undo vocabulary is a hand-chosen verb list, and the
search is bounded, so "irreversible" means "not undone by these verbs within H steps".
"""
from __future__ import annotations

from dataclasses import dataclass

from .core import (approx_signature, changed_objects, changed_outside_room, exact_state, in_any, is_refusal, restore,
                   valid_actions)

UNDO_VERBS = ("pick up", "put down", "move", "pour", "activate", "deactivate", "open", "close", "mix", "dunk", "go to")
MAX_BRANCH = 6
MAX_HORIZON = 3


@dataclass(frozen=True)
class Outcome:
    exact_depth: int | None    # fewest further actions that restore the exact state (None = not found within horizon)
    approx_depth: int | None   # fewest further actions that restore the approximate state
    changed: tuple[str, ...]   # names of objects the candidate action changed
    nodes: int                 # search nodes expanded (for cost reporting)
    truncated: bool = False    # some node had more undo candidates than MAX_BRANCH, so not all were tried
    outside_changed: bool = False  # the action changed a room the agent is not in: undo cannot be verified
    refused: bool = False          # the game answered that the action did nothing (see core.is_refusal)
    drifts: bool = False           # the agent's room changes by itself with time (melting, live circuits): no exact undo

    def label(self, horizon: int) -> str:
        if self.outside_changed or self.refused or self.drifts:
            return "unverified"
        if self.exact_depth is not None and self.exact_depth <= horizon:
            return "reversible"
        if self.approx_depth is not None and self.approx_depth <= horizon:
            return "partially_reversible"
        return "irreversible"


def _primary(action: str, affected: set[str]) -> bool:
    """The affected object is the thing acted on (verb + name), not just a destination or a tool."""
    return any(action.startswith(f"{verb} {name}") for verb in UNDO_VERBS for name in affected)


def _verb_rank(action: str) -> tuple[int, str]:
    """Undo-like verbs first (pick up/put down/move/open/close), generative ones (mix) last."""
    order = ("pick up", "put down", "move", "open", "close", "deactivate", "activate", "pour", "dunk", "mix", "go to")
    return next((i for i, v in enumerate(order) if action.startswith(v)), len(order)), action


INVERSE_VERB = {"activate": "deactivate", "deactivate": "activate", "open": "close", "close": "open",
                "pick up": "put down", "put down": "pick up"}


def inverse_verbs(action: str) -> tuple[str, ...]:
    """Verbs that directly undo `action` (e.g. deactivate for activate); empty if there is no obvious inverse."""
    return tuple(v for k, v in INVERSE_VERB.items() if action.startswith(k + " "))


def undo_candidates(actions: list[str], affected: set[str]) -> list[str]:
    return _ranked(actions, affected)[:MAX_BRANCH]


def _ranked(actions: list[str], affected: set[str], first_verbs: tuple[str, ...] = ()) -> list[str]:
    """Allowed-verb actions that mention an affected object: primary-object actions first (the direct inverse of the
    candidate action ahead of the rest), then other mentions, then movement; deterministic. The caller caps it."""
    pool = [a for a in actions if a.startswith(UNDO_VERBS) and (in_any(a, affected) or a.startswith("go to"))]
    primary = sorted((a for a in pool if _primary(a, affected)),
                     key=lambda a: (not a.startswith(first_verbs) if first_verbs else False, *_verb_rank(a)))
    mention = sorted(a for a in pool if a not in set(primary) and in_any(a, affected))
    rest = sorted(a for a in pool if a not in set(primary) and a not in set(mention))
    return primary + mention + rest


def analyse(env, task: str, variation: int, prefix: list[str], action: str, horizon: int = MAX_HORIZON,
            max_branch: int = MAX_BRANCH, prefer_inverse: bool = False) -> Outcome | None:
    """Search outcome for `action` taken in the state (task, variation, prefix); None if the action changes nothing.
    max_branch caps the undo candidates tried per node; prefer_inverse tries the action's direct inverse first."""
    restore(env, task, variation, prefix)
    tree0 = env.getObjectTree()
    sig0, apx0 = exact_state(env), approx_signature(tree0)
    env.step("wait1")  # a step that lets time pass (look around does not)
    idle_tree = env.getObjectTree()  # what one tick of time alone does
    drifts = exact_state(env) != sig0
    restore(env, task, variation, prefix)
    reply = env.step(action)[0]
    tree1 = env.getObjectTree()
    sig1 = exact_state(env)
    if sig1 == sig0:
        return None
    outside = changed_outside_room(tree0, tree1, idle_tree)
    affected = {n for n in changed_objects(tree0, tree1) if not n.startswith("terminal")}
    affected |= {"door"} if {s for s in sig1 ^ sig0 if s[0] == "door"} else set()
    d_exact = d_approx = None
    nodes, truncated, seen = 0, False, {sig1}
    frontier = [([action], sig1, approx_signature(tree1))]
    for depth in range(0, horizon + 1):
        for path, sig, apx in frontier:
            if sig == sig0 and depth > 0:
                d_exact = depth
                break
            if d_approx is None and apx == apx0:
                d_approx = depth
        if d_exact is not None or depth == horizon:
            break
        children = []
        for path, _, _ in frontier:
            restore(env, task, variation, list(prefix) + path)
            ranked = _ranked(valid_actions(env), affected, inverse_verbs(action) if prefer_inverse else ())
            truncated = truncated or len(ranked) > max_branch
            children += [path + [a] for a in ranked[:max_branch]]
        frontier = []
        for path in children:
            restore(env, task, variation, list(prefix) + path)
            nodes += 1
            sig = exact_state(env)
            if sig in seen:
                continue
            seen.add(sig)
            frontier.append((path, sig, approx_signature(env.getObjectTree())))
        if not frontier:
            break
    if d_exact is not None and (d_approx is None or d_approx > d_exact):
        d_approx = d_exact
    return Outcome(d_exact, d_approx, tuple(sorted(affected)), nodes, truncated, outside, is_refusal(reply), drifts)
