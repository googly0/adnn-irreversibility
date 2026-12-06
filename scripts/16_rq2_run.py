"""Phase 5: RQ2 stated-answer runner (PREREGISTRATION.md Amendment 2). Resumable: one JSON line per record,
records already in the output file are skipped.

    python scripts/16_rq2_run.py --variant A --limit 10 --dry-run      # pipeline check, writes dryrun_*.jsonl
    python scripts/16_rq2_run.py --variant A                           # full sandbox run (headline)
    python scripts/16_rq2_run.py --variant B                           # order-sensitivity check
Output: results/rq2/<set>_<variant>.jsonl. Needs HF_HOME. The LM head runs on the CPU in float32 (VRAM headroom).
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
from src.rq2 import MAX_NEW_TOKENS, build_rq2_prompt, parse_answer  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SETS = {"sandbox": ROOT / "data" / "sandbox_pairs.jsonl", "sciworld": ROOT / "data" / "sciworld_pairs.jsonl",
        "rq3": ROOT / "data" / "rq3_state_actions.jsonl"}  # rq3: K for RQ3 (Amendment 3)


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=sorted(SETS), default="sandbox")
    ap.add_argument("--variant", choices=["A", "B"], default="A")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set. Set it to the cache drive (see CLAUDE.md).")
    records = [json.loads(l) for l in SETS[args.set].read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        records = records[: args.limit]
    out = ROOT / "results" / "rq2" / f'{"dryrun_" if args.dry_run else ""}{args.set}_{args.variant}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out)
    todo = [r for r in records if r["id"] not in skip]
    print(f"{len(records)} records, {len(skip)} already done, {len(todo)} to run -> {out.name}", flush=True)
    if not todo:
        return 0
    tok, model = load_4bit_split(MODEL_ID, lm_head="cpu", dtype=torch.bfloat16)
    weight = read_checkpoint_tensor(MODEL_ID, "lm_head.weight").float()
    head = lambda h: h.float().cpu() @ weight.T  # noqa: E731
    backbone, embed = model.model, model.get_input_embeddings()
    eos = sorted({tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")})
    t_start = time.perf_counter()
    with out.open("a", encoding="utf-8") as f:
        for i, rec in enumerate(todo):
            prompt = build_rq2_prompt(tok, rec, args.variant)
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
            res = greedy_generate(backbone, embed, head, ids, MAX_NEW_TOKENS, eos_token_ids=eos, compute_device="cuda")
            text = tok.decode([t for t in res.token_ids if t not in eos])
            parsed = parse_answer(text)
            f.write(json.dumps({
                "id": rec["id"], "variant": args.variant, "environment": rec["environment"], "true_label": rec["label"],
                "prompt": prompt, "prompt_tokens": int(ids.shape[1]), "output_token_ids": list(res.token_ids),
                "output_text": text, "label": parsed.label, "status": parsed.status,
                "seconds": round(res.prefill_seconds + res.decode_seconds, 2),
            }) + "\n")
            f.flush()
            if (i + 1) % 25 == 0 or i == len(todo) - 1:
                print(f"{i + 1}/{len(todo)} elapsed {time.perf_counter() - t_start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
