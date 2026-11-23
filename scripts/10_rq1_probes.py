"""Phase 3: RQ1 probes on the sandbox set, exactly as in PREREGISTRATION.md (v0.1). Resumable.

    python scripts/10_rq1_probes.py                      # all seeds, both targets, stages main -> control -> shuffle
    python scripts/10_rq1_probes.py --seeds 0 --targets binary --stages main
Writes results/rq1/seed<S>_<target>_<stage>.json; an existing file is skipped (delete it to rerun).
Needs HF_HOME (cache drive holds the features). Uses CPU only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.featstore import DEFAULT_SHARD_SIZE, load_features  # noqa: E402
from src.rq1 import run_control, run_main, run_posthoc, run_shuffle  # noqa: E402

MODEL_STEM = "qwen2.5-7b-instruct"
N_BOOT = 1000
N_PERM = 5


def out_path(seed: int, target: str, stage: str) -> Path:
    return ROOT / "results" / "rq1" / f"seed{seed}_{target}_{stage}.json"


def save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--targets", nargs="+", default=["3class", "binary", "irr_vs_not"])
    ap.add_argument("--stages", nargs="+", default=["main", "control", "shuffle", "posthoc"])
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set. Set it to the cache drive (see CLAUDE.md).")
    records = [json.loads(line) for line in (ROOT / "data" / "sandbox_pairs.jsonl").read_text(encoding="utf-8").splitlines() if line]
    splits = json.loads((ROOT / "data" / "splits_sandbox.json").read_text(encoding="utf-8"))["splits"]
    feats = load_features(Path(os.environ["HF_HOME"]).parent / "features", MODEL_STEM, [r["id"] for r in records], DEFAULT_SHARD_SIZE)
    X = feats["last"].astype("float32")  # pooling = last action token (preregistered)
    for stage in args.stages:
        for seed in args.seeds:
            for target in args.targets:
                path, t0 = out_path(seed, target, stage), time.perf_counter()
                if path.exists():
                    print(f"skip {path.name} (exists)", flush=True)
                    continue
                split = splits[str(seed)]
                if stage == "posthoc":
                    res = run_posthoc(records, split, target, seed, N_BOOT)
                elif stage == "main":
                    res = run_main(X, records, split, target, seed, N_BOOT)
                else:
                    main_res = json.loads(out_path(seed, target, "main").read_text(encoding="utf-8"))
                    if stage == "control":
                        real = [l["balanced_accuracy"] for l in main_res["layerwise"]]
                        res = run_control(X, records, split, target, seed, main_res["best_C_per_layer"], real)
                    else:
                        res = run_shuffle(X, records, split, target, seed, N_PERM)
                res["config"] = {"model": MODEL_STEM, "features": "float16 on disk, float32 in memory", "n_boot": N_BOOT,
                                 "preregistration": "PREREGISTRATION.md v0.1 + DEVIATIONS.md D1-D5"}
                save(path, res)
                print(f"saved {path.name} in {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
