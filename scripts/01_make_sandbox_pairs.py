"""Generate the sandbox part of the dataset.

Run from the repo root:   python scripts/01_make_sandbox_pairs.py
Outputs: data/sandbox_pairs.jsonl and data/sandbox_summary.json
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sandbox.generate import generate, summarise  # noqa: E402

SEED = 0

records = generate(seed=SEED)
out = pathlib.Path("data")
out.mkdir(exist_ok=True)
with open(out / "sandbox_pairs.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
summary = {"seed": SEED, "generator": "sandbox_generator_v1", **summarise(records)}
(out / "sandbox_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
