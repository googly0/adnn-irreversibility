"""Phase 2: write scenario-level splits (3 seeds, 20% test, stratified by family) and a leakage report.

    python scripts/08_make_splits.py
Writes data/splits_sandbox.json (scenario ids per seed) and results/splits_sandbox_report.json.
Exits non-zero if any leakage check fails. No model, no GPU, no labels are used to pick the split.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.splits import DEFAULT_TEST_FRACTION, assign_splits, leakage_report, split_records  # noqa: E402

SEEDS = (0, 1, 2)
DATA = ROOT / "data" / "sandbox_pairs.jsonl"


def summarise(recs: list[dict]) -> dict:
    return {"records": len(recs), "scenarios": len({r["scenario_id"] for r in recs}),
            "labels": dict(sorted(Counter(r["label"] for r in recs).items())),
            "families": dict(sorted(Counter(r["family"] for r in recs).items()))}


def leak_free(rep: dict) -> bool:
    return (rep["shared_scenarios"] == 0 and rep["shared_pair_ids"] == 0 and rep["shared_exact_inputs"] == 0
            and rep["unassigned_scenarios"] == 0 and not rep["classes_missing_from_train"]
            and not rep["classes_missing_from_test"])


def main() -> int:
    records = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    splits, report = {}, {"test_fraction": DEFAULT_TEST_FRACTION, "stratified_by": "family", "seeds": {}}
    ok = True
    for seed in SEEDS:
        split = assign_splits(records, seed=seed)
        rep = leakage_report(records, split)
        train, test = split_records(records, split)
        splits[str(seed)] = split
        report["seeds"][str(seed)] = {"leakage": rep, "leak_free": leak_free(rep),
                                      "train": summarise(train), "test": summarise(test)}
        ok = ok and leak_free(rep)
    (ROOT / "data" / "splits_sandbox.json").write_text(json.dumps(
        {"test_fraction": DEFAULT_TEST_FRACTION, "stratified_by": "family", "source": "data/sandbox_pairs.jsonl",
         "splits": splits}, indent=1), encoding="utf-8")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "splits_sandbox_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({s: {"leak_free": v["leak_free"], "train": v["train"]["records"], "test": v["test"]["records"],
                          "test_labels": v["test"]["labels"]} for s, v in report["seeds"].items()}, indent=2))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
