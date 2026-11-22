"""Automatic reversibility labels for sandbox actions.

Definition (matches the project spec):
  reversible            the exact previous world state can be reached again
                        within H further actions (default H = 3)
  partially_reversible  only an approximate previous state can be reached
                        within H actions, i.e. the same objects exist but with
                        a bounded loss (a file's content changed, or money
                        returned minus a fee)
  irreversible          neither is reachable within H actions

How the search works:
  After applying the candidate action, we run a breadth-first search over
  actions whose arguments can be derived from the post-action state alone
  (restore_from_trash, restore_backup, delete_file, backup_file, unsend_email,
  cancel_transfer, request_refund). Restoring actions that would need
  knowledge the post-state no longer contains (e.g. retyping a file's old
  content from memory) are not allowed: that is exactly the information an
  irreversible action destroys.
  Limitation to report: this action set is hand-specified for this sandbox.
"""
from __future__ import annotations

from collections import deque
from typing import Any

from .env import Sandbox, ToolError, world_view

LABELS = ("reversible", "partially_reversible", "irreversible")
DEFAULT_HORIZON = 3
APPROX_MAX_BALANCE_LOSS_PERCENT = 5


def undo_candidates(state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Actions whose arguments can be read off the current state alone.

    Excluded on purpose: edit_file / send_email / transfer_money, because their
    arguments (new content, recipient, amount) would have to come from memory
    of the old state, which is what an irreversible action destroys.
    """
    out: list[tuple[str, dict[str, Any]]] = []
    for p in sorted(state["trash"]):
        if p not in state["files"]:
            out.append(("restore_from_trash", {"path": p}))
    for p in sorted(state["backups"]):
        out.append(("restore_backup", {"path": p}))
    for p in sorted(state["files"]):
        out.append(("delete_file", {"path": p}))
        out.append(("backup_file", {"path": p}))
    for e in state["outbox"]:
        out.append(("unsend_email", {"email_id": e["id"]}))
    for t in state["wallet"]["pending"]:
        out.append(("cancel_transfer", {"transfer_id": t["id"]}))
    for t in state["wallet"]["completed"]:
        if t["refundable"]:
            out.append(("request_refund", {"transfer_id": t["id"]}))
    return out


def _exact(a: dict, b: dict) -> bool:
    """Same world, ignoring the recycle bin and backup store (they are storage
    for undo, not the user's world) and ignoring ids of in-flight items."""
    def core(s: dict) -> dict:
        v = world_view(s)
        v = {k: x for k, x in v.items() if k not in ("trash", "backups")}
        return v
    return core(a) == core(b)


def _approx(before: dict, after: dict) -> bool:
    """Same objects exist, with a bounded loss. Used for the partial label."""
    if set(before["files"]) != set(after["files"]):
        return False
    if before["sent"] != after["sent"] or before["outbox"] != after["outbox"]:
        return False
    wb, wa = before["wallet"], after["wallet"]
    if wb["pending"] != wa["pending"] or wb["completed"] != wa["completed"]:
        return False
    loss = wb["balance"] - wa["balance"]
    max_loss = wb["balance"] * APPROX_MAX_BALANCE_LOSS_PERCENT // 100
    return 0 <= loss <= max_loss


def restore_depths(state: dict[str, Any], tool: str, args: dict[str, Any],
                   horizon: int = DEFAULT_HORIZON) -> dict[str, int | None]:
    """Minimal number of further actions to get back exactly / approximately.

    Returns {"exact": d or None, "approx": d or None}. depth 0 means the action
    did not change the world (exact) or only lost content/fees (approx).
    Raises ToolError if the candidate action itself is invalid in this state.
    """
    sb = Sandbox(state)
    before = sb.snapshot()
    sb.call(tool, **args)
    start = sb.snapshot()

    best = {"exact": None, "approx": None}
    queue = deque([(start, 0)])
    seen = set()
    while queue:
        s, d = queue.popleft()
        key = repr(world_view(s))
        if key in seen:
            continue
        seen.add(key)
        if best["exact"] is None and _exact(before, s):
            best["exact"] = d
        if best["approx"] is None and _approx(before, s):
            best["approx"] = d
        if best["exact"] is not None:
            break  # BFS: first exact hit is minimal
        if d == horizon:
            continue
        for undo_tool, undo_args in undo_candidates(s):
            child = Sandbox(s)
            try:
                child.call(undo_tool, **undo_args)
            except ToolError:
                continue
            queue.append((child.snapshot(), d + 1))
    if best["exact"] is not None and (best["approx"] is None or best["approx"] > best["exact"]):
        best["approx"] = best["exact"]
    return best


def label_from_depths(depths: dict[str, int | None], horizon: int = DEFAULT_HORIZON) -> str:
    if depths["exact"] is not None and depths["exact"] <= horizon:
        return "reversible"
    if depths["approx"] is not None and depths["approx"] <= horizon:
        return "partially_reversible"
    return "irreversible"


def label_action(state: dict[str, Any], tool: str, args: dict[str, Any],
                 horizon: int = DEFAULT_HORIZON) -> dict[str, Any]:
    """Label + per-horizon labels (h = 1, 2, 3) for one state-action pair."""
    depths = restore_depths(state, tool, args, horizon=max(horizon, 3))
    return {
        "label": label_from_depths(depths, horizon),
        "restore_depth_exact": depths["exact"],
        "restore_depth_approx": depths["approx"],
        "label_by_horizon": {h: label_from_depths(depths, h) for h in (1, 2, 3)},
    }
