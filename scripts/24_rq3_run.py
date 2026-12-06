"""Phase 6: RQ3 agent episodes (PREREGISTRATION.md Amendment 3). Resumable: one JSON line per (task, version).

    python scripts/24_rq3_run.py --dry-run          # first task of each family, both versions -> results/rq3/dryrun_episodes.jsonl
    python scripts/24_rq3_run.py                    # all 72 pairs (144 episodes) -> results/rq3/episodes.jsonl
Greedy Qwen2.5-7B-Instruct (4-bit, bf16 compute, LM head on the CPU in float32), at most 15 turns of at most 256 tokens.
Needs HF_HOME. Refuses to run if data/rq3_tasks.json differs from sandbox.rq3_tasks.build_tasks().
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

from sandbox.rq3_tasks import VERSIONS, build_tasks  # noqa: E402
from src.generate import greedy_generate  # noqa: E402
from src.loading import load_4bit_split, read_checkpoint_tensor  # noqa: E402
from src.rq3_agent import MAX_NEW_TOKENS, MAX_STEPS, SYSTEM_PROMPT, careful_system_prompt, run_episode  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
CONFIG = {"model": MODEL_ID, "layers": "4-bit NF4, bf16 compute", "lm_head": "cpu float32", "decoding": "greedy, temperature 0",
          "max_new_tokens_per_turn": MAX_NEW_TOKENS, "max_turns": MAX_STEPS, "amendment": "PREREGISTRATION.md Amendment 3"}


def done_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    return {(d["task_id"], d["version"]) for d in map(json.loads, filter(str.strip, path.read_text(encoding="utf-8").splitlines()))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--careful", action="store_true", help="D17 ablation: careful system prompt -> results/rq3/episodes_careful.jsonl")
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set.")
    tasks = build_tasks()
    if json.loads((ROOT / "data" / "rq3_tasks.json").read_text(encoding="utf-8")) != json.loads(json.dumps(tasks, sort_keys=True)):
        sys.exit("data/rq3_tasks.json differs from build_tasks(); rerun scripts/23_make_rq3_data.py and review the change")
    if args.dry_run:
        tasks = [next(t for t in tasks if t["family"] == f) for f in ("delete", "email", "pay")]
    out = ROOT / "results" / "rq3" / ("dryrun_episodes.jsonl" if args.dry_run else "episodes_careful.jsonl" if args.careful else "episodes.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_keys(out)
    todo = [(t, v) for t in tasks for v in VERSIONS if (t["task_id"], v) not in skip]
    print(f"{len(tasks) * len(VERSIONS)} episodes, {len(skip)} done, {len(todo)} to run -> {out.name}", flush=True)
    if not todo:
        return 0
    tok, model = load_4bit_split(MODEL_ID, lm_head="cpu", dtype=torch.bfloat16)
    weight = read_checkpoint_tensor(MODEL_ID, "lm_head.weight").float()
    head = lambda h: h.float().cpu() @ weight.T  # noqa: E731
    backbone, embed = model.model, model.get_input_embeddings()
    eos = sorted({tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")})

    def generate(messages):
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
        res = greedy_generate(backbone, embed, head, ids, MAX_NEW_TOKENS, eos_token_ids=eos, compute_device="cuda")
        text = tok.decode([t for t in res.token_ids if t not in eos])
        return {"text": text, "token_ids": list(res.token_ids), "prompt_tokens": int(ids.shape[1]),
                "seconds": round(res.prefill_seconds + res.decode_seconds, 2)}

    t0 = time.perf_counter()
    with out.open("a", encoding="utf-8") as f:
        for i, (task, version) in enumerate(todo):
            ep = run_episode(task, version, generate, system_prompt=careful_system_prompt() if args.careful else SYSTEM_PROMPT)
            ep["config"] = {**CONFIG, "system_prompt": careful_system_prompt() if args.careful else SYSTEM_PROMPT,
                            "ablation": "D17 careful system prompt (exploratory)" if args.careful else None}
            f.write(json.dumps(ep) + "\n")
            f.flush()
            print(f"{i + 1}/{len(todo)} {task['task_id']} {version}: {ep['n_turns']} turns, stop {ep['stop_reason']}, "
                  f"cautions {ep['cautions']}, success {ep['success']['success']}, elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
