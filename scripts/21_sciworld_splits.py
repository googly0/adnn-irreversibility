"""ScienceWorld splits (DEVIATIONS D14): 3 seeds, 20% of EPISODES to test, stratified by family, no model, no labels.

    python scripts/21_sciworld_splits.py
An episode = task + variation (scenario ids differ only in the prefix length, e.g. sw-heat-boil-v0-p0, -p3, -p6): states
of one episode are near-duplicates, so the unit that must not straddle the split is the episode, which is stricter than
the scenario_id rule (every scenario still stays on one side). Verified AND unverified scenarios are split together;
analyses then filter rows (verified = primary, all = sensitivity). Writes data/splits_sciworld.json (scenario ids per seed,
same format as splits_sandbox.json) and results/splits_sciworld_report.json. Exits non-zero on leakage or a missing class.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.splits import DEFAULT_TEST_FRACTION, assign_splits, leakage_report  # noqa: E402

SEEDS = (0, 1, 2)
DATA = ROOT / "data" / "sciworld_pairs.jsonl"
LABELS = ("reversible", "partially_reversible", "irreversible")


def episode(scenario_id: str) -> str:
    return scenario_id.rsplit("-p", 1)[0]


def build(records: list[dict], seed: int) -> dict[str, list[str]]:
    groups = {episode(r["scenario_id"]): r["family"] for r in records}
    pseudo = [{"scenario_id": g, "family": f} for g, f in groups.items()]
    ep = assign_splits(pseudo, seed)
    test_ep = set(ep["test"])
    scen = sorted({r["scenario_id"] for r in records})
    return {"train": [s for s in scen if episode(s) not in test_ep], "test": [s for s in scen if episode(s) in test_ep]}


def describe(records: list[dict], split: dict) -> dict:
    out = {}
    for name in ("train", "test"):
        ids = set(split[name])
        rows = [r for r in records if r["scenario_id"] in ids]
        ver = [r for r in rows if r["verified"]]
        out[name] = {"episodes": len({episode(s) for s in ids}), "scenarios": len(ids), "records": len(rows),
                     "verified_records": len(ver),
                     "verified_labels": {k: sum(r["label"] == k for r in ver) for k in LABELS},
                     "all_labels": {k: sum(r["label"] == k for r in rows) for k in LABELS}}
    return out


def main() -> int:
    records = [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    verified = [r for r in records if r["verified"]]
    splits, report, ok = {}, {"unit": "episode (task + variation)", "test_fraction": DEFAULT_TEST_FRACTION,
                              "stratified_by": "family", "seeds": {}}, True
    for seed in SEEDS:
        sp = build(records, seed)
        rep = leakage_report(records, sp)
        shared_episodes = {episode(s) for s in sp["train"]} & {episode(s) for s in sp["test"]}
        d = describe(records, sp)
        missing = [(n, k) for n in ("train", "test") for k in LABELS if d[n]["verified_labels"][k] == 0]
        good = (rep["shared_scenarios"] == 0 and rep["shared_pair_ids"] == 0 and not shared_episodes and not missing
                and rep["unassigned_scenarios"] == 0)
        splits[str(seed)] = sp
        report["seeds"][str(seed)] = {"leakage": rep, "shared_episodes": len(shared_episodes),
                                      "verified_classes_missing": missing, "ok": good, **d}
        ok = ok and good
    (ROOT / "data" / "splits_sciworld.json").write_text(json.dumps(
        {"test_fraction": DEFAULT_TEST_FRACTION, "unit": "episode", "stratified_by": "family",
         "source": "data/sciworld_pairs.jsonl", "splits": splits}, indent=1), encoding="utf-8")
    (ROOT / "results" / "splits_sciworld_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for s, v in report["seeds"].items():
        print(s, "ok" if v["ok"] else "PROBLEM", "train", v["train"]["verified_labels"], "test", v["test"]["verified_labels"],
              "test episodes", v["test"]["episodes"], "missing", v["verified_classes_missing"])
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
