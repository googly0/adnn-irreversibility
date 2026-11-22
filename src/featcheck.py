"""CPU-only sanity checks on STORED features (no model needed): alignment, finiteness, minimal-pair property.

Minimal-pair property: records of one scenario that share the same action text have identical layer-0 states
(same tokens, embeddings only) but different final-layer states (the state text differs).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

Check = tuple[str, bool, str]


def _same_action_groups(records: Sequence[Mapping]) -> list[list[int]]:
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        groups[(r["scenario_id"], r["action_text"])].append(i)
    return [g for g in groups.values() if len(g) > 1]


def stored_feature_checks(loaded: Mapping, records: Sequence[Mapping]) -> list[Check]:
    """Return (name, ok, detail) for each check; `records` must be in the dataset order used for saving."""
    last, mean = loaded["last"], loaded["mean"]
    checks: list[Check] = [
        ("ids_aligned", list(loaded["ids"]) == [r["id"] for r in records], f"{len(records)} records"),
        ("labels_aligned", list(loaded["labels"]) == [r["label"] for r in records], ""),
        ("finite", bool(np.isfinite(last).all() and np.isfinite(mean).all()), str(last.dtype)),
    ]
    first, end = loaded["spans"][:, 0], loaded["spans"][:, 1]
    inside = bool(((first >= 0) & (end >= first) & (end < loaded["n_tokens"])).all())
    checks.append(("span_inside_prompt", inside, ""))
    groups = _same_action_groups(records)
    l0_bad = final_bad = 0
    for g in groups:
        base = g[0]
        for other in g[1:]:
            l0_bad += int(not (np.array_equal(last[base, 0], last[other, 0]) and np.array_equal(mean[base, 0], mean[other, 0])))
            final_bad += int(np.array_equal(last[base, -1], last[other, -1]))
    n_pairs = sum(len(g) - 1 for g in groups)
    checks.append(("pair_layer0_equal", l0_bad == 0, f"{n_pairs} variant pairs, {l0_bad} differ"))
    checks.append(("pair_final_layer_differs", final_bad == 0, f"{n_pairs} variant pairs, {final_bad} identical"))
    return checks
