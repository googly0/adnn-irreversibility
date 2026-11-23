"""Phase 4: build data/sciworld_pairs.jsonl (ScienceWorld state-action records with automatic reversibility labels).

    python scripts/12_make_sciworld.py --workers 8            # resumable: finished scenarios are skipped
    python scripts/12_make_sciworld.py --merge-only           # only merge existing scenario files
Scenario files go to <cache>/sciworld_raw/ (outside OneDrive); the merged jsonl is written to data/.
Needs HF_HOME (its parent is the cache drive). Labels: sciworld/labeler.py (pruned BFS, horizons 1/2/3).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sciworld.core import new_env  # noqa: E402
from sciworld.generate import TASK_FAMILY, gold_prefixes, scenario_records  # noqa: E402

N_VARIATIONS = 3
_ENV = None


def raw_dir() -> Path:
    d = Path(os.environ["HF_HOME"]).parent / "sciworld_raw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def jobs() -> list[tuple[str, int, int]]:
    env = new_env()
    out = []
    for task in sorted(TASK_FAMILY):
        env.load(task, 0, generateGoldPath=False)
        for v in sorted(env.get_variations_train())[:N_VARIATIONS]:
            for n_prefix in range(6):
                out.append((task, int(v), n_prefix))
    env.close()
    return out


def work(job: tuple[str, int, int, str]) -> str:
    global _ENV
    task, variation, idx, directory = job
    path = Path(directory) / f"{task}_v{variation}_{idx}.json"
    if path.exists():
        return f"skip {path.name}"
    prefixes = gold_prefixes(task, variation)
    if idx >= len(prefixes):
        path.write_text(json.dumps({"records": [], "stats": {}}), encoding="utf-8")
        return f"none {path.name}"
    _ENV = _ENV or new_env()
    t0 = time.perf_counter()
    recs, stats = scenario_records(_ENV, task, variation, prefixes[idx])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"records": recs, "stats": stats}), encoding="utf-8")
    os.replace(tmp, path)
    return f"{path.name}: {len(recs)} records in {time.perf_counter() - t0:.0f}s"


def merge(directory: Path) -> int:
    recs, stats = [], {}
    for f in sorted(directory.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        recs += d["records"]
        for k, v in d["stats"].items():
            stats[k] = stats.get(k, 0) + v
    print("generation stats:", stats)
    out = ROOT / "data" / "sciworld_pairs.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    print(f"wrote {len(recs)} records to data/sciworld_pairs.jsonl")
    return len(recs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--merge-only", action="store_true", help="skip generation, merge existing scenario files")
    ap.add_argument("--merge", action="store_true", help="merge after generating (default: generate only, review first)")
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set (its parent is the cache drive).")
    d = raw_dir()
    if not args.merge_only:
        todo = [(t, v, i, str(d)) for t, v, i in jobs()]
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for msg in pool.imap_unordered(work, todo):
                print(msg, flush=True)
    if args.merge_only or args.merge:
        merge(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
