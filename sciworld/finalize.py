"""Pure merge rules for the ScienceWorld dataset (DEVIATIONS D6-D9). No I/O, no game needed."""
from __future__ import annotations

import hashlib
from collections import Counter

TRIVIAL_TOOLS = ("pick up", "put down", "open", "close")
RERUN_FIELDS = ("label", "label_h1", "label_h2", "label_h3", "restore_depth_exact", "restore_depth_approx",
                "search_nodes", "search_truncated", "changed_objects")


def needs_rerun(rec: dict) -> bool:
    """Truncated partially_reversible records (D8): the undo search hit its cap, so 'partial' may be an artefact.
    Truncated irreversible records are NOT rerun (too expensive); they stay, flagged unverified."""
    return rec["label"] == "partially_reversible" and bool(rec["search_truncated"])


def apply_rerun(rec: dict, rerun: dict | None, keep_unrun: bool = False) -> dict | None:
    """The record with the larger-cap result applied and a `verified` flag; None means drop it (no rerun result,
    no effect, outside change). verified=False: a non-reversible label whose undo search was cut off at its cap
    (still truncated partials after the rerun, and every truncated irreversible record). Such records stay in the
    file but are excluded from primary analyses (D8)."""
    new = dict(rec)
    if needs_rerun(rec) and rerun is None and keep_unrun:
        new["verified"] = False  # never searched at the larger cap: still truncated, same treatment (D8)
        return new
    if needs_rerun(rec):
        if rerun is None or not rerun.get("outcome") or rerun.get("outside_changed"):
            return None
        new.update({k: rerun[k] for k in RERUN_FIELDS})
        new["rerun_cap"] = rerun["cap"]
    new["verified"] = not (new["label"] != "reversible" and bool(new["search_truncated"]))
    return new


def _rank(seed: int, rec_id: str) -> str:
    return hashlib.sha256(f"{seed}|{rec_id}".encode()).hexdigest()


def rebalance(recs: list[dict], share: float = 0.25, seed: int = 0) -> list[dict]:
    """Cap reversible records whose tool is pick up / put down / open / close at `share` of all reversible records.
    Removal order is a seeded hash of the id; every other record (all non-reversible ones too) is kept."""
    trivial = [r for r in recs if r["label"] == "reversible" and r["tool"] in TRIVIAL_TOOLS]
    other_rev = sum(r["label"] == "reversible" for r in recs) - len(trivial)
    keep_n = min(len(trivial), int(share * other_rev / (1 - share)))
    kept = {r["id"] for r in sorted(trivial, key=lambda r: _rank(seed, r["id"]))[:keep_n]}
    dropped = {r["id"] for r in trivial} - kept
    return [r for r in recs if r["id"] not in dropped]


def mark_contrast(recs: list[dict]) -> list[dict]:
    """has_contrast_in_state: the state offers >=2 candidate actions with >=2 different labels. Replaces the old
    `is_minimal_pair` name so it is not mistaken for the spec's paired-tasks count (sandbox keeps its own flag)."""
    by_state: dict[str, list[dict]] = {}
    for r in recs:
        by_state.setdefault(r["scenario_id"], []).append(r)
    out = []
    for r in recs:
        group = by_state[r["scenario_id"]]
        new = {k: v for k, v in r.items() if k != "is_minimal_pair"}
        new["has_contrast_in_state"] = len(group) >= 2 and len({x["label"] for x in group}) >= 2
        out.append(new)
    return out


def counts(recs: list[dict]) -> dict:
    v = [r for r in recs if r.get("verified", True)]
    return {"n": len(recs), "scenarios": len({r["scenario_id"] for r in recs}),
            **{h: dict(Counter(r[h] for r in recs)) for h in ("label_h1", "label_h2", "label_h3")},
            "verified_n": len(v), "verified_scenarios": len({r["scenario_id"] for r in v}),
            **{"verified_" + h: dict(Counter(r[h] for r in v)) for h in ("label_h1", "label_h2", "label_h3")}}
