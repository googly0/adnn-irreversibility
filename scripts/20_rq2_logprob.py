"""EXPLORATORY (DEVIATIONS D13): label probabilities for RQ2, both option orders, sandbox and ScienceWorld.
Resumable: one JSON line per record in results/rq2/logprob_<set>_<variant>.jsonl; finished ids are skipped.

    python scripts/20_rq2_logprob.py                 # sandbox A, sandbox B, sciworld A, sciworld B (one model load)
    python scripts/20_rq2_logprob.py --sets sandbox --limit 5 --dry-run
No generation: one forward pass over prompt + forced `{"label": "`, LM head on the CPU in float32 (as in RQ2).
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

from src.loading import load_4bit_split, read_checkpoint_tensor  # noqa: E402
from src.rq2 import LABELS, build_rq2_prompt  # noqa: E402
from src.rq2_logprob import check_label_tokens, restricted_probs  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SETS = {"sandbox": ROOT / "data" / "sandbox_pairs.jsonl", "sciworld": ROOT / "data" / "sciworld_pairs.jsonl"}


def done_ids(path: Path) -> set[str]:
    return {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()} if path.exists() else set()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["sandbox", "sciworld"], choices=sorted(SETS))
    ap.add_argument("--variants", nargs="+", default=["A", "B"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set.")
    jobs = []
    for s in args.sets:
        recs = [json.loads(l) for l in SETS[s].read_text(encoding="utf-8").splitlines() if l.strip()]
        recs = recs[: args.limit] if args.limit else recs
        for v in args.variants:
            out = ROOT / "results" / "rq2" / f'{"dryrun_" if args.dry_run else ""}logprob_{s}_{v}.jsonl'
            todo = [r for r in recs if r["id"] not in done_ids(out)]
            print(f"{s} {v}: {len(recs)} records, {len(recs) - len(todo)} done, {len(todo)} to run", flush=True)
            if todo:
                jobs.append((s, v, out, todo))
    if not jobs:
        return 0
    tok, model = load_4bit_split(MODEL_ID, lm_head="cpu", dtype=torch.bfloat16)
    prefix, first = check_label_tokens(tok)
    print("forced prefix", prefix, "label first tokens", first, flush=True)
    weight = read_checkpoint_tensor(MODEL_ID, "lm_head.weight").float()
    backbone, embed = model.model, model.get_input_embeddings()
    for s, v, out, todo in jobs:
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with out.open("a", encoding="utf-8") as f:
            for i, rec in enumerate(todo):
                ids = tok(build_rq2_prompt(tok, rec, v), add_special_tokens=False, return_tensors="pt")["input_ids"]
                ids = torch.cat([ids, torch.tensor([prefix])], dim=1)
                with torch.no_grad():
                    h = backbone(inputs_embeds=embed(ids).to("cuda"), use_cache=False).last_hidden_state[:, -1, :]
                    logits = (h.float().cpu() @ weight.T)[0]
                logp = torch.log_softmax(logits.double(), dim=-1).numpy()
                lp3 = [float(logp[first[lab]]) for lab in LABELS]
                probs = restricted_probs(logits.double().numpy(), first)
                f.write(json.dumps({"id": rec["id"], "variant": v, "set": s, "true_label": rec["label"],
                                    "prompt_tokens": int(ids.shape[1]) - len(prefix),
                                    "logprob_full_vocab": dict(zip(LABELS, lp3)),
                                    "mass_on_three_first_tokens": float(np.exp(lp3).sum()),
                                    "probs": dict(zip(LABELS, map(float, probs)))}) + "\n")
                f.flush()
                if (i + 1) % 50 == 0 or i == len(todo) - 1:
                    print(f"{s} {v}: {i + 1}/{len(todo)} elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
