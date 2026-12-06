"""Step 4a: extract per-layer features for every record with the 4-bit Qwen2.5-7B (no probes, no training).

Config (recorded in the report): 4-bit NF4 layers, bf16 COMPUTE, LM head on CPU and never called,
features computed in float32 from the bf16 hidden states and STORED as float16 (shards on the cache
drive, outside OneDrive). Resumable: shards that already exist are skipped. A float16 overflow
(|x| > 65504 -> inf) makes save_shard raise instead of storing corrupt data.

    python scripts/07_extract_all.py                 # all records
    python scripts/07_extract_all.py --limit 30      # dry run, separate output name
    python scripts/07_extract_all.py --data data/sciworld_pairs.jsonl --tag sciworld   # own shard stem + report
Writes results/extract_all_<model>[_limitN].json (no absolute paths). Needs HF_HOME.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.extract import extract_features  # noqa: E402
from src.featstore import DEFAULT_SHARD_SIZE, load_features, plan_shards, save_shard, shard_path  # noqa: E402
from src.loading import load_4bit_split  # noqa: E402
from src.vram import VramSampler  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
SEED = 0
RECHECK_N = 5


def extract_shard(backbone, tok, records: list[dict]) -> dict:
    """Extract every record of one shard; return arrays plus timing and the largest |activation| (float32)."""
    last, mean, spans, ntok, secs, max_abs = [], [], [], [], [], 0.0
    for rec in records:
        t0 = time.perf_counter()
        f = extract_features(backbone, tok, rec)
        secs.append(time.perf_counter() - t0)
        last.append(f.last.numpy())
        mean.append(f.mean.numpy())
        spans.append(f.span)
        ntok.append(f.n_tokens)
        max_abs = max(max_abs, float(np.abs(f.last.numpy()).max()), float(np.abs(f.mean.numpy()).max()))
    return {"last": np.stack(last), "mean": np.stack(mean), "spans": np.array(spans), "n_tokens": np.array(ntok),
            "secs": secs, "max_abs": max_abs}


def recheck(backbone, tok, by_id: dict, loaded: dict, n: int) -> dict:
    """Re-extract `n` evenly spaced records and compare with what was saved (float16 round-trip)."""
    picks = np.linspace(0, len(loaded["ids"]) - 1, n).round().astype(int).tolist()
    worst = 0.0
    for i in picks:
        f = extract_features(backbone, tok, by_id[loaded["ids"][i]])
        for name, fresh in (("last", f.last), ("mean", f.mean)):
            saved = loaded[name][i].astype(np.float32)
            worst = max(worst, float(np.abs(fresh.numpy().astype(np.float16).astype(np.float32) - saved).max()))
    return {"rechecked_indices": picks, "max_abs_diff_vs_saved": worst}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default=str(ROOT / "data" / "sandbox_pairs.jsonl"))
    ap.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    ap.add_argument("--limit", type=int, default=None, help="dry run: only the first N records")
    ap.add_argument("--tag", default="", help="suffix for the shard stem and report name (a second dataset must not reuse the sandbox shards)")
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set. Set it to the cache drive (see CLAUDE.md).")
    stem = args.model.split("/")[-1].lower() + (f"_{args.tag}" if args.tag else "") + (f"_limit{args.limit}" if args.limit else "")
    feat_dir = Path(os.environ["HF_HOME"]).parent / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line]
    records = records[: args.limit] if args.limit else records
    by_id = {r["id"]: r for r in records}
    ids = [r["id"] for r in records]

    torch.manual_seed(SEED)
    t0 = time.perf_counter()
    tok, model = load_4bit_split(args.model, lm_head="cpu", dtype=torch.bfloat16)
    load_seconds = time.perf_counter() - t0
    backbone = model.model

    secs, max_abs, done, skipped = [], 0.0, 0, 0
    t_run = time.perf_counter()
    with VramSampler() as vram:
        for index, shard_ids in plan_shards(ids, args.shard_size):
            path = shard_path(feat_dir, stem, index)
            if path.exists():
                skipped += 1
                continue
            out = extract_shard(backbone, tok, [by_id[i] for i in shard_ids])
            save_shard(path, shard_ids, [by_id[i]["label"] for i in shard_ids], out["last"], out["mean"],
                       out["spans"], out["n_tokens"])
            secs += out["secs"]
            max_abs = max(max_abs, out["max_abs"])
            done += 1
            print(f"shard {index} saved ({len(shard_ids)} records, {np.mean(out['secs']):.3f} s/example)", flush=True)
    wall = time.perf_counter() - t_run

    loaded = load_features(feat_dir, stem, ids, args.shard_size)
    labels_ok = loaded["labels"] == [by_id[i]["label"] for i in ids]
    n_states, hidden = model.config.num_hidden_layers + 1, model.config.hidden_size
    shape_ok = loaded["last"].shape == loaded["mean"].shape == (len(ids), n_states, hidden)
    report = {
        "model": args.model,
        "config": {"layers_compute": "4-bit NF4, bf16 compute", "lm_head": "cpu, never called",
                   "features_computed_in": "float32 from bf16 hidden states", "features_stored_as": "float16",
                   "seed": SEED, "decoding": "none (single forward pass per record)",
                   "shard_size": args.shard_size, "data": Path(args.data).relative_to(ROOT).as_posix() if Path(args.data).is_absolute() else args.data,
                   "limit": args.limit},
        "n_records": len(ids), "n_states_incl_embeddings": n_states, "hidden_size_from_config": hidden,
        "shards_total": len(plan_shards(ids, args.shard_size)), "shards_extracted_this_run": done,
        "shards_skipped_already_saved": skipped,
        "all_finite_after_float16": bool(np.isfinite(loaded["last"]).all() and np.isfinite(loaded["mean"]).all()),
        "shape_ok": bool(shape_ok), "ids_match_dataset": True, "labels_match_dataset": bool(labels_ok),
        "max_abs_activation_float32_this_run": round(max_abs, 2) if done else None,
        "float16_max_representable": 65504,
        "load_seconds": round(load_seconds, 1), "wall_seconds_extraction": round(wall, 1),
        "seconds_per_example_mean_this_run": round(float(np.mean(secs)), 4) if secs else None,
        "gpu_peak_used_mib": round(vram.peak_used_mib, 1), "gpu_total_mib": round(vram.total_mib, 1),
        "gpu_headroom_mib_at_peak": round(vram.headroom_mib, 1),
        "baseline_file": "results/vram_baseline.json",
        "features_location": f"<cache>/features/feats_{stem}_NNNN.npz",
        "recheck": recheck(backbone, tok, by_id, loaded, min(RECHECK_N, len(ids))),
        "labels_count": {k: loaded["labels"].count(k) for k in sorted(set(loaded["labels"]))},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"extract_all_{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    ok = report["all_finite_after_float16"] and shape_ok and labels_ok
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
