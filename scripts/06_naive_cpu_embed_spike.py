"""Reproduce the VRAM spike from mapping embed_tokens to "cpu" with plain accelerate.

Same model, dtype, records and extract_features as scripts/03_verify_extraction.py --load-4bit,
but the embedding is left as accelerate loads it (weight offloaded to CPU, module executed on the
GPU, so the whole table is copied to VRAM on every forward pass). Compare its peak with the
real-CPU-embedding run in results/extraction_smoke_qwen2.5-7b-instruct.json.

Writes results/embed_spike_<model>.json (no absolute paths). Needs HF_HOME.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.extract import extract_features, input_device  # noqa: E402
from src.loading import load_4bit_split  # noqa: E402
from src.vram import MIB, VramSampler  # noqa: E402

spec = importlib.util.spec_from_file_location("verify03", ROOT / "scripts" / "03_verify_extraction.py")
verify03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify03)  # reuse pick_records so the SAME records are used


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set. Set it to the cache drive (see CLAUDE.md).")
    stem = args.model.split("/")[-1].lower()

    tok, model = load_4bit_split(args.model, lm_head="cpu", dtype=torch.bfloat16, cpu_embedding=False)
    backbone = model.model
    records = [json.loads(line) for line in (ROOT / "data" / "sandbox_pairs.jsonl").read_text(encoding="utf-8").splitlines() if line]
    records = verify03.pick_records(records, 10)
    used_after_load = round((lambda f, t: (t - f) / MIB)(*torch.cuda.mem_get_info()), 1)

    torch.cuda.reset_peak_memory_stats()
    secs = []
    with VramSampler() as vram:
        for rec in records:
            t0 = time.perf_counter()
            extract_features(backbone, tok, rec)
            secs.append(time.perf_counter() - t0)
    report = {
        "model": args.model,
        "setup": "naive accelerate: device_map embed_tokens='cpu' (offloaded; module executes on GPU), 4-bit NF4, bf16",
        "embedding_weight_device": str(backbone.get_input_embeddings().weight.device),
        "input_ids_sent_to": str(input_device(backbone)),
        "n_records": len(records),
        "gpu_used_mib_after_load": used_after_load,
        "gpu_peak_used_mib_during_extraction": round(vram.peak_used_mib, 1),
        "gpu_total_mib": round(vram.total_mib, 1),
        "gpu_headroom_mib_at_peak": round(vram.headroom_mib, 1),
        "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 1),
        "extraction_seconds_mean_excluding_first": round(float(np.mean(secs[1:])), 4),
        "compare_with": "results/extraction_smoke_qwen2.5-7b-instruct.json",
        "embedding_table_mib_expected": round(model.config.vocab_size * model.config.hidden_size * 2 / MIB, 1),
    }
    (ROOT / "results" / f"embed_spike_{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
