"""Download one model snapshot into the HF cache (HF_HOME), with a disk guard and a size report.

Resolves and records the repo commit sha (reproducibility), downloads only weights, tokenizer
and config files, refuses to start if the cache drive would drop below --min-free-gb, and
afterwards measures the real size of the cache folder for this model.

    $env:HF_HOME = "C:\\adnn_cache\\hf"
    python scripts/04_download_model.py --model Qwen/Qwen2.5-7B-Instruct
Writes results/download_<model-name>.json (no absolute paths).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOW = ["*.safetensors", "*.json", "merges.txt", "vocab.txt", "vocab.json", "tokenizer.model"]
GB = 1e9


def folder_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--min-free-gb", type=float, default=5.0, help="free space that must remain afterwards")
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set. Set it to the cache drive (see CLAUDE.md) so weights stay out of OneDrive.")
    hf_home = Path(os.environ["HF_HOME"])
    hf_home.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi, snapshot_download
    from fnmatch import fnmatch

    info = HfApi().model_info(args.model, files_metadata=True)
    selected = [s for s in info.siblings if any(fnmatch(s.rfilename, pat) for pat in ALLOW)]
    hub_bytes = sum(s.size or 0 for s in selected)
    free_before = shutil.disk_usage(hf_home).free
    print(f"{args.model} @ {info.sha[:10]}: {len(selected)} files, {hub_bytes / GB:.3f} GB to download")
    print(f"free on cache drive: {free_before / GB:.1f} GB")
    if free_before - hub_bytes < args.min_free_gb * GB:
        sys.exit(f"Refusing: would leave < {args.min_free_gb} GB free. Free up space first.")

    snapshot_download(args.model, revision=info.sha, allow_patterns=ALLOW)

    model_dir = hf_home / "hub" / ("models--" + args.model.replace("/", "--"))
    cache_bytes = folder_bytes(model_dir)
    free_after = shutil.disk_usage(hf_home).free
    report = {
        "model": args.model,
        "revision_sha": info.sha,
        "files_downloaded": sorted(s.rfilename for s in selected),
        "hub_bytes_selected": hub_bytes,
        "cache_folder_bytes": cache_bytes,
        "cache_folder_gb": round(cache_bytes / GB, 3),
        "free_gb_before": round(free_before / GB, 2),
        "free_gb_after": round(free_after / GB, 2),
        "cache_folder": f"<HF_HOME>/hub/{model_dir.name}",
    }
    name = args.model.split("/")[-1].lower()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"download_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "files_downloaded"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
