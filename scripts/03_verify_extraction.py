"""Step 2/3 check: run the extractor on a few records and verify the output.

Checks (per record): shape, finite values, layer 0 == embedding table, no pad tokens, decoded
action tokens contain the action text. Across the run: features saved to the cache drive and
reloaded with ids/labels aligned to the dataset; minimal-pair variants share layer-0 state but
differ in deeper layers. Also records load time, whole-GPU peak VRAM and seconds per example
(extract_features call only, not the checks).

Writes results/extraction_smoke_<model>.json (no absolute paths). Needs HF_HOME set.
    python scripts/03_verify_extraction.py                          # 0.5B, fp16 on GPU
    python scripts/03_verify_extraction.py --model Qwen/Qwen2.5-7B-Instruct --load-4bit
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.extract import extract_features, input_device  # noqa: E402
from src.prompts import build_probe_prompt  # noqa: E402
from src.vram import MIB, VramSampler  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MIN_FAMILIES = 3


def pick_records(records: list[dict], min_n: int) -> list[dict]:
    """Whole minimal-pair groups, one scenario per family, until >= min_n records."""
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for r in records:
        groups.setdefault(r["scenario_id"], []).append(r)
    families: set[str] = set()
    chosen: list[dict] = []
    for rs in groups.values():
        if rs[0]["family"] in families:
            continue
        families.add(rs[0]["family"])
        chosen.extend(rs)
        if len(chosen) >= min_n and len(families) >= MIN_FAMILIES:
            break
    return chosen


def check_record(backbone, tok, rec, n_states, hidden_size):
    """Return (features, extraction_seconds, list of (check_name, ok, detail))."""
    t0 = time.perf_counter()
    feats = extract_features(backbone, tok, rec)
    seconds = time.perf_counter() - t0
    ids = tok(build_probe_prompt(tok, rec).text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    first, last = feats.span
    emb = backbone.get_input_embeddings()(ids.to(input_device(backbone))).float().cpu()
    decoded = tok.decode(ids[first : last + 1])
    return feats, seconds, [
        ("shape", tuple(feats.last.shape) == (n_states, hidden_size) == tuple(feats.mean.shape), str(tuple(feats.last.shape))),
        ("finite", bool(torch.isfinite(feats.last).all() and torch.isfinite(feats.mean).all()), ""),
        ("layer0_last_is_embedding", torch.allclose(feats.last[0], emb[last], atol=1e-3), ""),
        ("layer0_mean_is_embedding", torch.allclose(feats.mean[0], emb[first : last + 1].mean(0), atol=1e-3, rtol=1e-2), ""),
        ("no_pad_tokens", bool((ids != tok.pad_token_id).all()), ""),
        ("action_text_in_span", rec["action_text"] in decoded, decoded[:60]),
    ]


def check_groups(records, feats_by_id):
    """Variants in a group share the last action token: equal at layer 0, different deeper."""
    out = []
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r["scenario_id"], []).append(r)
    for sid, rs in groups.items():
        base = feats_by_id[rs[0]["id"]].last
        for r in rs[1:]:
            other = feats_by_id[r["id"]].last
            dist = (base - other).norm(dim=-1)  # per layer
            out.append((f"pair_layer0_equal:{sid}", bool(dist[0] == 0), f"layer0 dist={dist[0]:.2e}"))
            out.append((f"pair_final_layer_differs:{sid}", bool(dist[-1] > 0), f"final dist={dist[-1]:.3f}"))
    return out


def save_and_reload_check(records, feats_by_id, path: Path, all_by_id: dict):
    ids = [r["id"] for r in records]
    np.savez(
        path,
        ids=np.array(ids),
        labels=np.array([r["label"] for r in records]),
        last=np.stack([feats_by_id[i].last.numpy() for i in ids]),
        mean=np.stack([feats_by_id[i].mean.numpy() for i in ids]),
        spans=np.array([feats_by_id[i].span for i in ids]),
    )
    z = np.load(path)
    ok = all(all_by_id[i]["label"] == lab for i, lab in zip(z["ids"].tolist(), z["labels"].tolist()))
    ok = ok and z["last"].shape[0] == len(ids) == z["mean"].shape[0] == z["spans"].shape[0]
    return [("saved_ids_labels_aligned_with_dataset", ok, f"{len(ids)} rows")]


def gpu_used_mib() -> float | None:
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / MIB, 1)


def load_model(model_id: str, load_4bit: bool):
    """Return (tokenizer, model, description). 4-bit: NF4 bf16 layers on GPU, CPU embedding."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if load_4bit:
        from src.loading import load_4bit_split

        tok, model = load_4bit_split(model_id, lm_head="cpu", dtype=torch.bfloat16)
        return tok, model, "4-bit NF4 (bf16 compute), layers on GPU, embed_tokens on CPU (real nn.Embedding), lm_head on CPU and never called"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).to(device).eval()
    return tok, model, f"fp16 on {device}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "data" / "sandbox_pairs.jsonl"))
    ap.add_argument("--min-records", type=int, default=10)
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set. Set it to the cache drive (see CLAUDE.md) so weights stay out of OneDrive.")
    stem = args.model.split("/")[-1].lower()
    feat_dir = Path(os.environ["HF_HOME"]).parent / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    used_before_load = gpu_used_mib()
    t_load = time.perf_counter()
    tok, model, load_mode = load_model(args.model, args.load_4bit)
    load_seconds = time.perf_counter() - t_load
    used_after_load = gpu_used_mib()
    backbone = model.model  # transformer without the LM head
    n_states, hidden_size = model.config.num_hidden_layers + 1, model.config.hidden_size

    all_records = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line]
    records = pick_records(all_records, args.min_records)

    results, feats_by_id, secs = [], {}, []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with VramSampler() as vram:
        for rec in records:
            feats, seconds, checks = check_record(backbone, tok, rec, n_states, hidden_size)
            secs.append(seconds)
            feats_by_id[rec["id"]] = feats
            results += [(f"{rec['id']}:{n}", ok, d) for n, ok, d in checks]
    results += check_groups(records, feats_by_id)
    results += save_and_reload_check(records, feats_by_id, feat_dir / f"smoke_{stem}.npz", {r["id"]: r for r in all_records})

    failed = [(n, d) for n, ok, d in results if not ok]
    report = {
        "model": args.model,
        "load_mode": load_mode,
        "n_records": len(records),
        "families": sorted({r["family"] for r in records}),
        "labels": sorted({r["label"] for r in records}),
        "num_hidden_layers_from_config": model.config.num_hidden_layers,
        "n_states_incl_embeddings": n_states,
        "hidden_size_from_config": hidden_size,
        "n_checks": len(results),
        "n_failed": len(failed),
        "failed": failed,
        "tokens_per_prompt": {i: f.n_tokens for i, f in feats_by_id.items()},
        "action_span_tokens": {i: [f.span[0], f.span[1]] for i, f in feats_by_id.items()},
        "load_seconds": round(load_seconds, 1),
        "extraction_seconds_first_example": round(secs[0], 4),
        "extraction_seconds_mean_excluding_first": round(float(np.mean(secs[1:])), 4) if len(secs) > 1 else None,
        "extraction_seconds_all": [round(s, 4) for s in secs],
        "gpu_used_mib_before_load": used_before_load,
        "gpu_used_mib_after_load": used_after_load,
        "gpu_peak_used_mib_during_extraction": round(vram.peak_used_mib, 1) if torch.cuda.is_available() else None,
        "gpu_total_mib": round(vram.total_mib, 1) if torch.cuda.is_available() else None,
        "gpu_headroom_mib_at_peak": round(vram.headroom_mib, 1) if torch.cuda.is_available() else None,
        "vram_samples": vram.n_samples,
        "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 1) if torch.cuda.is_available() else None,
        "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB, 1) if torch.cuda.is_available() else None,
        "baseline_file": "results/vram_baseline.json",
        "features_file": f"<cache>/features/smoke_{stem}.npz",
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"extraction_smoke_{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("tokens_per_prompt", "action_span_tokens", "extraction_seconds_all")}, indent=2))
    print("PASS" if not failed else "FAIL")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
