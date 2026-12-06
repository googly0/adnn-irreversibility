"""Build data/sciworld_pairs.jsonl from raw scenario files + audit drop list + larger-cap rerun results (D6-D9).
    python scripts/19_finalize_sciworld.py [--dry-run]   # dry run prints counts and writes nothing
Order: drop audited ids -> apply rerun (drop still-truncated non-reversible) -> rebalance -> rename flag.
Refuses to run while rerun results are missing, unless --keep-unrun (those records stay with verified=false).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sciworld.finalize import apply_rerun, counts, mark_contrast, needs_rerun, rebalance  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-unrun", action="store_true",
                    help="truncated partial records with no rerun result (deadline hit) stay, flagged verified=false")
    ap.add_argument("--share", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cache = Path(os.environ["HF_HOME"]).parent
    raw = [r for f in sorted((cache / "sciworld_raw").glob("*.json")) for r in json.loads(f.read_text("utf-8"))["records"]]
    drop = json.loads((ROOT / "results" / "sciworld_drop_ids.json").read_text("utf-8"))
    drop_ids = {x["id"] for k in ("refused", "in_room_drift") for x in drop[k]}
    rerun_dir = cache / "sciworld_rerun"
    reruns = {p.stem: json.loads(p.read_text("utf-8")) for p in rerun_dir.glob("*.json")} if rerun_dir.exists() else {}

    stage = [r for r in raw if r["id"] not in drop_ids]
    pending = [r for r in stage if needs_rerun(r) and r["id"] not in reruns]
    if pending and not a.keep_unrun:
        sys.exit(f"{len(pending)} truncated partial records have no rerun result yet; finish scripts/15 or pass --keep-unrun")
    applied = [apply_rerun(r, reruns.get(r["id"]), a.keep_unrun) for r in stage]
    kept = [r for r in applied if r is not None]
    balanced = rebalance(kept, a.share, a.seed)
    final = mark_contrast(balanced)
    report = {"raw": counts(raw), "after_audit_drops": counts(stage), "after_rerun": counts(kept),
              "after_rebalance_final": counts(final), "audit_dropped": len(raw) - len(stage),
              "rerun_dropped_or_unresolved": len(stage) - len(kept), "rebalance_dropped": len(kept) - len(balanced),
              "rerun_changed_label": sum(1 for r, o in zip(stage, applied) if o and o["label"] != r["label"]),
              "share": a.share, "seed": a.seed}
    print(json.dumps(report, indent=1))
    if not a.dry_run:
        (ROOT / "data" / "sciworld_pairs.jsonl").write_text("\n".join(json.dumps(r) for r in final) + "\n", encoding="utf-8")
        (ROOT / "results" / "sciworld_final_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
