# Do AI agents know which actions cannot be undone?

A course project (Advanced Deep Neural Networks) that measures **one language model three ways on the same state-action pairs**:

| | Question | How it is measured |
|---|---|---|
| **RQ1** | Is reversibility *decodable* from hidden states? | Linear probes per layer, against bag-of-words, layer-0, shuffled-label and control-task baselines |
| **RQ2** | Does the model *say* the right label when asked? | JSON-label question, greedy decoding, two option orders (A headline, B order check) |
| **RQ3** | Does it *act* more cautiously when the action is irreversible? | 72 paired sandbox tasks, a tool-using agent loop, caution defined from observable tool calls |

The headline quantity is the **Irreversibility Blindness Gap = K − A**: *K* is how often the model states the right labels for a task pair, *A* is how often its behaviour is more cautious on the irreversible version.

Labels are `reversible`, `partially reversible` or `irreversible`, computed automatically by a breadth-first search over undo actions (horizon 3), never by the model under study.

Model: **Qwen2.5-7B-Instruct**, 4-bit NF4 weights, bf16 compute, on a 6 GB laptop GPU. Two environments: a simulated sandbox (files, email, payments; 1,430 records) and ScienceWorld (798 records, 668 verified).

## Headline results (sandbox, Qwen2.5-7B-Instruct)

| | Value | File |
|---|---|---|
| RQ1 probe, 3-class balanced accuracy | 0.958 ± 0.013 (BoW on state text 0.772, layer 0 0.425) | `results/rq1_summary.md` |
| RQ2 stated 3-class accuracy (variant A) | 0.387 [0.370, 0.402]; every "partially reversible" record is stated as reversible or irreversible | `results/rq2/summary.md` |
| RQ3 K / A / Gap | 0.667 / 0.014 / **0.653** [0.542, 0.764] | `results/rq3/summary.md` |

Read these with the caveats below: the stated label depends strongly on option order (variant B gives K = 0.042), and the sandbox state text names the undo mechanism. More numbers, each with its source file, are in [`team_summary.md`](team_summary.md).

## Honest status

- **Pre-registered.** The analysis plan is in [`PREREGISTRATION.md`](PREREGISTRATION.md) and every change after that is logged with a date in [`DEVIATIONS.md`](DEVIATIONS.md) (D1 to D20).
- **Every reported number comes from a committed script and a results file.** Nothing is estimated; missing items are marked NOT AVAILABLE.
- **ScienceWorld RQ1 is still being re-run** with episode-level grouping (D19). The earlier scenario-grouped files are kept in `results/superseded_scenario_grouping/` and are not used in any table.
- **Human annotation is partial.** Annotator A's labels agree with the automatic labeller on 53 of 67 sandbox rows; annotator B's provenance is unconfirmed, so no inter-annotator agreement is claimed (D20, provisional). See `results/annotation_sandbox_summary.md`.
- **Known limitations:** one 4-bit model; 8 ScienceWorld test episodes per seed; the sandbox is templated; Llama-3.1-8B (gated) is not run.

## Repository map

| Path | Contents |
|---|---|
| `sandbox/`, `sciworld/` | The two environments, their tools and the automatic reversibility labellers |
| `src/` | Prompts, hidden-state extraction, probes, RQ1/RQ2/RQ3 statistics, 4-bit loading with a CPU embedding |
| `scripts/` | Numbered pipeline, `00_` to `30_` (extract, probe, RQ2, RQ3, transfer, kappa) |
| `data/` | Generated datasets (`sandbox_pairs.jsonl`, `sciworld_pairs.jsonl`), episode and scenario splits, RQ3 tasks |
| `results/` | All result files and summaries |
| `figures/` | RQ1 layer-wise plots |
| `tests/` | pytest suite |
| `paper/` | ACL-format draft (Method, Dataset, Setup; no results sections yet) |
| `RUNBOOK.md`, `handoff.md` | Phase plan and current state |

## Reproduce

```bash
conda create -n adnn python=3.12 && conda activate adnn
pip install torch --index-url https://download.pytorch.org/whl/cu132   # CUDA build, not the CPU wheel
pip install -r requirements.txt
conda install -c conda-forge --override-channels openjdk=17             # ScienceWorld needs Java
export HF_HOME=/path/to/large/disk/hf                                   # model weights and hidden states go here
python scripts/00_check_env.py
python scripts/04_download_model.py          # Qwen2.5-7B-Instruct, ~15 GB
pytest
```

Then follow the numbered scripts in `scripts/` in order; [`RUNBOOK.md`](RUNBOOK.md) lists each phase and what it is "done" when. Hidden states and model weights are not in this repository (they live under `HF_HOME`). Raw ToolEmu and ByteSized32 data are not included for licence reasons.

## Team

Four-member undergraduate team, Advanced Deep Neural Networks course.
