"""RQ1 on ScienceWorld, same protocol as scripts/10_rq1_probes.py (DEVIATIONS D8, D14). CPU only, resumable.

    python scripts/22_rq1_sciworld.py                       # subsets verified (primary) + all (sensitivity), seeds 0-2
    python scripts/22_rq1_sciworld.py --subsets verified --seeds 0 --targets binary --stages main
Splits: data/splits_sciworld.json (episode-level). Features: <cache>/features/feats_qwen2.5-7b-instruct_sciworld_*.npz.
Writes results/rq1_sciworld/<subset>_seed<S>_<target>_<stage>.json; an existing file is skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.featstore import DEFAULT_SHARD_SIZE, load_features  # noqa: E402
from src.rq1 import EPISODE_RE, episode_overlap, group_ids, run_control, run_main, run_posthoc, run_shuffle  # noqa: E402

STEM = "qwen2.5-7b-instruct_sciworld"
N_BOOT, N_PERM = 1000, 5
OUT = ROOT / "results" / "rq1_sciworld"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["verified", "all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--targets", nargs="+", default=["3class", "binary"])
    ap.add_argument("--stages", nargs="+", default=["main", "control", "shuffle", "posthoc"])
    a = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set.")
    records = [json.loads(l) for l in (ROOT / "data" / "sciworld_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    splits = json.loads((ROOT / "data" / "splits_sciworld.json").read_text(encoding="utf-8"))["splits"]
    # D19: groups are episodes. Fail fast if any scenario_id does not match the episode pattern, and refuse to run if any
    # (task, variation) pair is on both sides of a split.
    group_ids(records)
    overlap = {str(sd): episode_overlap(records, splits[str(sd)]) for sd in (0, 1, 2)}
    (ROOT / "results" / "splits_sciworld_episode_check.json").write_text(json.dumps(
        {"group_key": "scenario_id with the trailing -p<k> removed (src.rq1.EPISODE_RE)", "episode_regex": EPISODE_RE.pattern, "per_seed": overlap}, indent=1), encoding="utf-8")
    for sd, o in overlap.items():
        print(f"seed {sd}: {o['n_train_task_variation_pairs']} train / {o['n_test_task_variation_pairs']} test (task, variation) pairs, "
              f"shared {o['shared_task_variation_pairs']}", flush=True)
        if o["shared_task_variation_pairs"]:
            sys.exit(f"seed {sd}: episodes on both sides of the split: {o['shared']}")
    feats = load_features(Path(os.environ["HF_HOME"]).parent / "features", STEM, [r["id"] for r in records], DEFAULT_SHARD_SIZE)
    X_all = feats["last"].astype("float32")  # last action token, as preregistered
    OUT.mkdir(parents=True, exist_ok=True)
    for stage in a.stages:
        for subset in a.subsets:
            keep = [i for i, r in enumerate(records) if subset == "all" or r["verified"]]
            X, recs = X_all[keep], [records[i] for i in keep]
            for seed in a.seeds:
                for target in a.targets:
                    path, t0 = OUT / f"{subset}_seed{seed}_{target}_{stage}.json", time.perf_counter()
                    if path.exists():
                        continue
                    split = splits[str(seed)]
                    if stage == "main":
                        res = run_main(X, recs, split, target, seed, N_BOOT)
                    elif stage == "posthoc":
                        res = run_posthoc(recs, split, target, seed, N_BOOT)
                    else:
                        main_res = json.loads((OUT / f"{subset}_seed{seed}_{target}_main.json").read_text(encoding="utf-8"))
                        if stage == "control":
                            real = [l["balanced_accuracy"] for l in main_res["layerwise"]]
                            res = run_control(X, recs, split, target, seed, main_res["best_C_per_layer"], real)
                        else:
                            res = run_shuffle(X, recs, split, target, seed, N_PERM)
                    res["config"] = {"model": STEM, "subset": subset, "n_records": len(recs), "n_boot": N_BOOT,
                                     "split": "data/splits_sciworld.json (episode level)",
                                     "cv_bootstrap_shuffle_groups": "episode (DEVIATIONS D19)"}
                    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
                    print(f"saved {path.name} in {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
