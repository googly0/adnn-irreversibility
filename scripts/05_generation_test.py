"""Step 3: one greedy generation (~50 tokens, temperature 0) on the 4-bit 7B with the LM head on GPU or CPU.

Records whole-GPU peak VRAM, prefill seconds, decode ms/token and tokens/sec. An out-of-memory
error with the GPU head is recorded as the result (status "oom"), not raised, so the fallback
decision is on file. Timing run generates exactly --new-tokens tokens (EOS does not stop it);
the report notes where the first EOS was, if any. A short warm-up generation is not timed.

    python scripts/05_generation_test.py --lm-head gpu
    python scripts/05_generation_test.py --lm-head cpu
Writes results/generation_<model>_head-<gpu|cpu>.json (no absolute paths). Needs HF_HOME.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generate import greedy_generate  # noqa: E402
from src.loading import load_4bit_split, read_checkpoint_tensor  # noqa: E402
from src.prompts import build_probe_prompt  # noqa: E402
from src.vram import MIB, VramSampler  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
WARMUP_TOKENS = 3


def gpu_used_mib() -> float:
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / MIB, 1)


def make_head(model, model_id: str, lm_head: str):
    """GPU: the model's own lm_head. CPU: float32 weights from the checkpoint, matmul on CPU."""
    if lm_head == "gpu":
        return model.lm_head
    weight = read_checkpoint_tensor(model_id, "lm_head.weight").float()  # [vocab, hidden] on CPU
    return lambda hidden: hidden.float().cpu() @ weight.T


def first_record(data_path: Path) -> dict:
    with data_path.open(encoding="utf-8") as f:
        return json.loads(f.readline())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lm-head", choices=["gpu", "cpu"], required=True)
    ap.add_argument("--new-tokens", type=int, default=50)
    ap.add_argument("--data", default=str(ROOT / "data" / "sandbox_pairs.jsonl"))
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set. Set it to the cache drive (see CLAUDE.md).")
    stem = args.model.split("/")[-1].lower()
    out_path = ROOT / "results" / f"generation_{stem}_head-{args.lm_head}.json"
    report: dict = {
        "model": args.model,
        "lm_head": args.lm_head,
        "new_tokens_requested": args.new_tokens,
        "decoding": "greedy argmax (temperature 0), KV cache, EOS does not stop the timing run",
        "dtype": "bfloat16 compute, NF4 layers" + ("" if args.lm_head == "cpu" else ", lm_head bf16 on GPU"),
        "baseline_file": "results/vram_baseline.json",
        "gpu_used_mib_before_load": gpu_used_mib(),
    }
    status = 0
    try:
        t0 = time.perf_counter()
        tok, model = load_4bit_split(args.model, lm_head=args.lm_head, dtype=torch.bfloat16)
        report["load_seconds"] = round(time.perf_counter() - t0, 1)
        report["gpu_used_mib_after_load"] = gpu_used_mib()
        head = make_head(model, args.model, args.lm_head)
        report["gpu_used_mib_after_head_ready"] = gpu_used_mib()

        record = first_record(Path(args.data))
        text = build_probe_prompt(tok, record).text + "<|im_start|>assistant\n"  # open assistant turn
        prompt_ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        report.update(record_id=record["id"], prompt_tokens=int(prompt_ids.shape[1]))
        backbone, embed = model.model, model.get_input_embeddings()

        torch.cuda.reset_peak_memory_stats()
        with VramSampler() as vram:
            greedy_generate(backbone, embed, head, prompt_ids, WARMUP_TOKENS, compute_device="cuda")  # warm-up
            res = greedy_generate(backbone, embed, head, prompt_ids, args.new_tokens, compute_device="cuda")
        eos_ids = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
                      else [model.generation_config.eos_token_id])
        first_eos = next((i for i, t in enumerate(res.token_ids) if t in eos_ids), None)
        until_eos = res.token_ids if first_eos is None else res.token_ids[: first_eos + 1]
        report.update(
            status="ok",
            n_new_tokens=res.n_new_tokens,
            prefill_seconds=round(res.prefill_seconds, 3),
            decode_steps=res.decode_steps,
            decode_seconds=round(res.decode_seconds, 3),
            ms_per_token=round(res.ms_per_token, 1) if res.ms_per_token else None,
            tokens_per_second=round(res.tokens_per_second, 2) if res.tokens_per_second else None,
            first_eos_index=first_eos,
            token_ids=list(res.token_ids),
            text_until_first_eos=tok.decode(until_eos),
            gpu_peak_used_mib=round(vram.peak_used_mib, 1),
            gpu_total_mib=round(vram.total_mib, 1),
            gpu_headroom_mib_at_peak=round(vram.headroom_mib, 1),
            torch_peak_allocated_mib=round(torch.cuda.max_memory_allocated() / MIB, 1),
            torch_peak_reserved_mib=round(torch.cuda.max_memory_reserved() / MIB, 1),
            vram_samples=vram.n_samples,
        )
    except torch.cuda.OutOfMemoryError as exc:
        report.update(status="oom", error=str(exc).splitlines()[0][:300],
                      gpu_used_mib_at_failure=gpu_used_mib())
        status = 2
    (ROOT / "results").mkdir(exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "token_ids"}, indent=2))
    return status


if __name__ == "__main__":
    sys.exit(main())
