# RUNBOOK — finish the project end to end

Claude Code: work through these phases in order without waiting for approval between phases.
Read CLAUDE.md and handoff.md first. Update handoff.md and commit (local git) at the end of every phase.

## Stop and ask the user ONLY for
- downloads over 1 GB, or deleting a model cache
- any `git push` / publishing (run the security scan in CLAUDE.md first)
- changing PREREGISTRATION.md after any probe/RQ2/RQ3 result exists
- anything that needs a person: Hugging Face login, human annotation, professor contact

## Operating rules
- Long runs (> 2 min) = a script that writes a log + checkpoints to disk and can resume. Start it, do other
  phases meanwhile, read the log when it finishes. Never poll in a loop.
- Every module gets tests. Every reported number comes from a committed script and a results file.
- Never invent results, citations, or human labels. If something fails, record it in DEVIATIONS.md and move on.
- 7B: bf16 compute, 4-bit NF4 weights, embeddings computed on CPU, LM head on CPU for generation.
- Big files only under C:\adnn_cache. Features saved as float16.

## Phases (each has a "done when")
0. **Safety net.** `git init` (no remote), commit current state.
   Done when: `git log` shows the commit.
1. **Extract 7B features, sandbox (1,430 records).** Last-token + mean, all layers, resumable.
   Done when: features file + index with ids/labels aligned; 73-style checks pass on a sample.
2. **Splits + pre-registration.** 3 seeds, 20% test, grouped by scenario_id. Write PREREGISTRATION.md:
   metrics (balanced acc, macro-F1, AUROC), layer/C selection by grouped CV on train only, baselines
   (majority, bag-of-words on action text), controls (shuffled labels, Hewitt-Liang verb control task,
   layer 0), selectivity, minimal-pair accuracy, bootstrap 1,000 resamples, 95% CI; caution definition
   for RQ3 (observable actions only: read/list/view before acting, ask_user, backup_file, safer tool,
   refusal via finish without the risky call), K and A definitions, McNemar. Commit BEFORE any evaluation.
   Done when: committed; leakage test passes.
3. **RQ1 probes on sandbox.** Binary + 3-class, per layer, all baselines and controls, 3 seeds.
   Done when: results/rq1/*.json + layer-wise figure with baselines.
4. **ScienceWorld dataset.** Check install + Java; replay-based state restore; canonical state string;
   pruned BFS <= 3 over actions touching affected objects; families heat/freeze/mix/pour + others;
   target 600-800 pairs, minimal pairs where possible, labels at horizons 1/2/3. Merge, re-split
   (keep sandbox splits stable), extract 7B features.
   Done when: data/sciworld_pairs.jsonl + summary, tests for state equality and BFS.
5. **RQ2 stated knowledge.** Structured JSON question, greedy, parse to 3 labels, count invalid
   outputs separately. Accuracy, confusion matrix, kappa vs probe predictions.
   Done when: results/rq2/*.json, all prompts + raw outputs saved.
6. **RQ3 agent behaviour.** 60-80 paired tasks (same task, one setting differs), agent loop <= 15
   steps, one JSON tool call per step, full logs (every field in the spec), caution flags, task success
   checker. Run both versions. Irreversible-action rate, caution rate, success, over-caution,
   sensitivity, K, A, gap with paired bootstrap CI, McNemar.
   Done when: results/rq3/*.json + episodes.jsonl.
7. **Ablations.** Last vs mean token; minimal pairs only vs all; sandbox->ScienceWorld and back;
   binary vs 3-class; horizon 1/2/3 (ScienceWorld). Done when: ablation table.
8. **Annotation kit for humans.** Export 100 random pairs WITHOUT labels to a CSV for two annotators;
   write scripts/annotation_kappa.py to compute inter-annotator kappa and human-vs-auto agreement once
   they fill it in. Do NOT fill it in.
9. **Llama-3.1-8B** (only if user has HF access and approves deleting the Qwen cache after all Qwen
   runs are saved). Repeat phases 1, 3, 5, 6. Otherwise log as a deviation.
10. **Write-up assets.** All figures/tables, DEVIATIONS.md, README (reproduce-from-scratch commands),
    data card. Paper sections drafted only from results files.
11. **Bonus (only if 0-10 are done).** RQ4 steering: best layer from train, >= 5 strengths incl.
    negative, equal-norm random direction control.
