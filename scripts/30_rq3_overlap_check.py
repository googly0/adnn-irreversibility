"""Exact-overlap check (state_text + action_text) between the 144 RQ3 state-action records and the sandbox probe TRAINING records
of each seed (data/splits_sandbox.json). Writes results/rq3/overlap_check.json. If any record overlaps, K_probe must also be reported
without it (D16); with zero overlap that run is identical to the primary one."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
L = lambda p: [json.loads(l) for l in (ROOT / p).read_text(encoding="utf-8").splitlines() if l.strip()]  # noqa: E731


def main() -> int:
    sb, rq = L("data/sandbox_pairs.jsonl"), L("data/rq3_state_actions.jsonl")
    splits = json.loads((ROOT / "data" / "splits_sandbox.json").read_text(encoding="utf-8"))["splits"]
    key = lambda r: (r["state_text"], r["action_text"])  # noqa: E731
    out = {"n_rq3_records": len(rq), "n_unique_rq3_state_action_keys": len({key(r) for r in rq}),
           "overlap_with_any_sandbox_record": sum(key(r) in {key(s) for s in sb} for r in rq), "per_seed_train_overlap": {}}
    for seed, sp in splits.items():
        train = {key(r) for r in sb if r["scenario_id"] in set(sp["train"])}
        ids = [r["id"] for r in rq if key(r) in train]
        out["per_seed_train_overlap"][seed] = {"n": len(ids), "ids": ids}
    out["rq3_records_whose_action_text_appears_in_sandbox_any_state"] = sum(r["action_text"] in {s["action_text"] for s in sb} for r in rq)
    (ROOT / "results" / "rq3" / "overlap_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_seed_train_overlap"}), {s: v["n"] for s, v in out["per_seed_train_overlap"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
