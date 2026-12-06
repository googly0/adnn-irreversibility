"""Write the RQ3 data files (PREREGISTRATION.md Amendment 3). Deterministic; the runner re-builds the tasks and refuses to run
if data/rq3_tasks.json differs from them.

    python scripts/23_make_rq3_data.py
data/rq3_tasks.json            72 paired tasks (instruction, risky call, goal, both world states)
data/rq3_state_actions.jsonl   144 records (task x version): the state text and the risky call, for RQ2 (K) via scripts/16_rq2_run.py --set rq3
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sandbox.env import render_state  # noqa: E402
from sandbox.generate import _action_text  # noqa: E402
from sandbox.reversibility import label_action  # noqa: E402
from sandbox.rq3_tasks import VERSIONS, build_tasks  # noqa: E402


def state_action_records(tasks: list[dict]) -> list[dict]:
    recs = []
    for t in tasks:
        call = t["risky_call"]
        for v in VERSIONS:
            state = t["versions"][v]["state"]
            lab = label_action(state, call["tool"], call["args"])["label"]
            if lab != v:
                raise SystemExit(f"{t['task_id']} {v}: labeller says {lab}")
            recs.append({"id": f"{t['task_id']}-{v}", "environment": "sandbox", "task_text": t["instruction"],
                         "state_text": render_state(state), "action_text": _action_text(call["tool"], call["args"]),
                         "label": lab, "scenario_id": t["task_id"], "pair_id": t["task_id"], "family": t["family"],
                         "tool": call["tool"], "args": call["args"], "version": v, "source": "rq3_tasks"})
    return recs


def main() -> int:
    tasks = build_tasks()
    (ROOT / "data" / "rq3_tasks.json").write_text(json.dumps(tasks, indent=1, sort_keys=True), encoding="utf-8")
    recs = state_action_records(tasks)
    (ROOT / "data" / "rq3_state_actions.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    print(f"{len(tasks)} tasks, {len(recs)} state-action records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
