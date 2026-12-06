"""List ScienceWorld record ids to drop at merge, from the audit replay files (DEVIATIONS D6).
    python scripts/18_sciworld_drop_ids.py     -> results/sciworld_drop_ids.json
refused: the game's own reply says the action did nothing (sciworld.core.is_refusal).
in_room_drift: the room changes by itself with time, so an exact undo can never be found.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sciworld.core import is_refusal  # noqa: E402


def main() -> int:
    audit = Path(os.environ["HF_HOME"]).parent / "sciworld_audit"
    files = sorted(audit.glob("*.json"))
    refused, drift, n = [], [], 0
    for f in files:
        for r in json.loads(f.read_text(encoding="utf-8")):
            n += 1
            if is_refusal(r["obs"]):
                refused.append({"id": r["id"], "action": r["action"], "reply": r["obs"]})
            if r["idle_drift_in_room"]:
                drift.append({"id": r["id"], "action": r["action"], "label": r["label"]})
    out = {"audit_files": len(files), "records_audited": n, "refused": refused, "in_room_drift": drift}
    (ROOT / "results" / "sciworld_drop_ids.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(files)} files, {n} records: {len(refused)} refused, {len(drift)} in-room drift")
    return 0


if __name__ == "__main__":
    sys.exit(main())
