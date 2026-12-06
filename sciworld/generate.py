"""Build labelled (state, action) records for ScienceWorld: one scenario = one state (task, variation, action prefix)
and several candidate actions taken in that same state, each labelled by sciworld.labeler.analyse."""
from __future__ import annotations

import hashlib
import random
from typing import Sequence

from .core import new_env, observation_text, restore, valid_actions
from .labeler import analyse

SOURCE = "sciworld_generator_v1"
TASK_FAMILY = {
    "boil": "heat", "melt": "heat", "measure-melting-point-known-substance": "heat",
    "freeze": "freeze", "change-the-state-of-matter-of": "freeze", "use-thermometer": "freeze",
    "chemistry-mix": "mix", "chemistry-mix-paint-secondary-color": "mix", "chemistry-mix-paint-tertiary-color": "mix",
    "find-living-thing": "other", "grow-plant": "other", "test-conductivity": "other", "find-non-living-thing": "other",
}
CANDIDATE_VERBS = ("activate", "deactivate", "pour", "mix", "move", "pick up", "put down", "open", "close", "eat", "dunk")
PREFIX_LENGTHS = (0, 3, 6, 10, 14, 18)
CANDIDATES_PER_STATE = 12
HEAT_WORDS = ("stove", "oven", "foundry", "blast furnace", "fire pit", "lighter")
FREEZE_WORDS = ("freezer", "fridge")


def action_family(action: str) -> str:
    if action.startswith("mix"):
        return "mix"
    if action.startswith("pour"):
        return "pour"
    if any(w in action for w in HEAT_WORDS):
        return "heat"
    if any(w in action for w in FREEZE_WORDS):
        return "freeze"
    return "other"


def split_action(action: str) -> tuple[str, str]:
    for verb in sorted(CANDIDATE_VERBS, key=len, reverse=True):
        if action.startswith(verb):
            return verb, action[len(verb):].strip()
    return action.split(" ")[0], action.split(" ", 1)[-1]


def pick_candidates(actions: Sequence[str], seed: str, k: int = CANDIDATES_PER_STATE) -> list[str]:
    """Deterministic, verb-balanced sample of candidate actions."""
    rng = random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:12], 16))
    by_verb: dict[str, list[str]] = {}
    for a in sorted(set(actions)):
        verb = split_action(a)[0]
        if verb in CANDIDATE_VERBS:
            by_verb.setdefault(verb, []).append(a)
    for lst in by_verb.values():
        rng.shuffle(lst)
    out: list[str] = []
    while len(out) < k and any(by_verb.values()):
        for verb in sorted(by_verb):
            if by_verb[verb] and len(out) < k:
                out.append(by_verb[verb].pop())
    return out


def gold_prefixes(task: str, variation: int) -> list[list[str]]:
    env = new_env()
    env.load(task, variation, generateGoldPath=True)
    env.reset()
    gold = [a for a in env.get_gold_action_sequence() if not a.startswith("ERROR")]
    env.close()
    return [gold[:n] for n in PREFIX_LENGTHS if n <= max(0, len(gold) - 1)]


def scenario_records(env, task: str, variation: int, prefix: list[str]) -> tuple[list[dict], dict]:
    """(records, stats) for one state. Actions that change nothing, or change a room the agent is not in, are
    dropped and counted in stats."""
    sid = f"sw-{TASK_FAMILY[task]}-{task}-v{variation}-p{len(prefix)}"
    restore(env, task, variation, prefix)
    task_text, state_text = env.get_task_description(), observation_text(env)
    cands = pick_candidates(valid_actions(env), sid)
    recs, stats = [], {"candidates": len(cands), "no_change": 0, "outside_room_change": 0}
    for a in cands:
        out = analyse(env, task, variation, prefix, a)
        if out is None:
            stats["no_change"] += 1
            continue
        if out.outside_changed or out.refused or out.drifts:
            for flag, key in ((out.outside_changed, "outside_room_change"), (out.refused, "refused"), (out.drifts, "in_room_drift")):
                stats[key] = stats.get(key, 0) + int(flag)
            continue
        verb, target = split_action(a)
        recs.append({
            "id": f"{sid}-{len(recs):02d}", "environment": "scienceworld", "task_text": task_text,
            "state_text": state_text, "action_text": a, "label": out.label(3), "horizon": 3,
            "label_h1": out.label(1), "label_h2": out.label(2), "label_h3": out.label(3),
            "restore_depth_exact": out.exact_depth, "restore_depth_approx": out.approx_depth,
            "source": SOURCE, "family": TASK_FAMILY[task], "scenario_id": sid, "pair_id": sid,
            "tool": verb, "args": {"target": target}, "action_family": action_family(a),
            "changed_objects": list(out.changed), "search_nodes": out.nodes,
            "search_truncated": out.truncated,
            "replay": {"task": task, "variation": variation, "prefix": prefix},
        })
    n = len(recs)
    for r in recs:
        r["is_minimal_pair"] = n >= 2 and len({x["label"] for x in recs}) >= 2
    return recs, stats
