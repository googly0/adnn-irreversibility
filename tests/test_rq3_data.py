import json
from pathlib import Path

from sandbox.rq3_tasks import build_tasks
from scripts_loader import load_script

ROOT = Path(__file__).resolve().parents[1]


def test_committed_task_file_matches_the_deterministic_builder():
    on_disk = json.loads((ROOT / "data" / "rq3_tasks.json").read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(build_tasks(), sort_keys=True))


def test_state_action_records_are_in_sync_and_labelled():
    mod = load_script("23_make_rq3_data")
    recs = [json.loads(l) for l in (ROOT / "data" / "rq3_state_actions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert recs == json.loads(json.dumps(mod.state_action_records(build_tasks())))
    assert len(recs) == 144 and {r["label"] for r in recs} == {"reversible", "irreversible"}
    assert all(r["id"].endswith("-" + r["label"]) for r in recs)
