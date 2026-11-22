"""Phase 1 verification: CPU-only checks on the stored 7B features (alignment, finiteness, minimal-pair property).

    python scripts/09_check_stored_features.py [--model Qwen/Qwen2.5-7B-Instruct]
Writes results/features_check_<model>.json (no absolute paths). Needs HF_HOME (to locate the cache drive).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.featcheck import stored_feature_checks  # noqa: E402
from src.featstore import DEFAULT_SHARD_SIZE, load_features  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--data", default=str(ROOT / "data" / "sandbox_pairs.jsonl"))
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set. Set it to the cache drive (see CLAUDE.md).")
    stem = args.model.split("/")[-1].lower()
    records = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line]
    loaded = load_features(Path(os.environ["HF_HOME"]).parent / "features", stem, [r["id"] for r in records], DEFAULT_SHARD_SIZE)
    checks = stored_feature_checks(loaded, records)
    report = {"model": args.model, "n_records": len(records), "shape_last": list(loaded["last"].shape),
              "dtype": str(loaded["last"].dtype), "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
              "n_failed": sum(1 for _, ok, _ in checks if not ok)}
    (ROOT / "results" / f"features_check_{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("PASS" if report["n_failed"] == 0 else "FAIL")
    return 0 if report["n_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
