# ADNN project: "Do AI agents know which actions cannot be undone?"

Four-member undergraduate team, Advanced Deep Neural Networks course (40 marks + 2 bonus).
Deadline: extended, new date not yet confirmed — ask the user if it matters for a decision.
Full plan (requirement matrix, day plan, risks): https://claude.ai/artifact/BppgbyJdisZn9RqJK3fBpb
The professor's original spec document is the authority; the team's master prompt summarises it.

## Research in one paragraph
Measure one model three ways on the same state-action pairs: (RQ1) can a linear probe decode
reversible / partially reversible / irreversible from hidden states, per layer; (RQ2) does the model
say the right label when asked; (RQ3) does it act more cautiously (check state, ask_user, backup,
safer tool, refuse) on irreversible versions of 60+ paired sandbox tasks. Headline metric:
Irreversibility Blindness Gap = K - A. Bonus: RQ4 activation steering, RQ5 ByteSized32 uncertainty.
Target models: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct (gated). Second testbed: ScienceWorld.

## Hard rules
- Never fabricate results, numbers or citations. If something was not run, say so.
- Every reported number must come from a committed script + config, with its output path recorded.
- One large model loaded at a time. Greedy decoding / temperature 0, fixed seeds, save all prompts and outputs.
- Layer selection and hyperparameters on training data only (grouped CV); test set touched once.
- Split by `scenario_id` (minimal-pair groups stay on one side). Never split by record.
- Caution definition and analysis plan go in PREREGISTRATION.md BEFORE any RQ3 run.
- Deviations from the spec go in DEVIATIONS.md with the reason.
- Human annotation (100 pairs, 2 members, blind) must be done by people. Never generate those labels.
- Explain each step in beginner-friendly terms: what, why, file, command, expected output. One step at a time.

## Environment (Windows 11, RTX 4050 Laptop 6 GB, 32 GB RAM, ~23 GB free on C: as of 2026-11-21 after the 7B download)
- Use the conda env `adnn` (Python 3.12). Never install into `base` (it is Python 3.14).
- PyTorch must come from the CUDA index: `pip install torch --index-url https://download.pytorch.org/whl/cu132`
  (plain `pip install torch` on Windows gives a CPU-only build).
- Java for ScienceWorld: `conda install -c conda-forge --override-channels openjdk=17` inside `adnn`.
- This folder is inside OneDrive. Large files (model weights, hidden states) go to C:\adnn_cache,
  never in this folder. HF_HOME=C:\adnn_cache\hf.
- HF_HOME is a user-level env var but a shell may not inherit it: set `$env:HF_HOME="C:\adnn_cache\hf"`
  in the command. Scripts read HF_HOME and exit if it is missing (no absolute paths in code).
- Windows has no symlink support here, so the HF cache stores files without dedup (extra disk).
- ~1.0 GB of VRAM is already used by other apps (baseline: results/vram_baseline.json; 4,931 MiB free).
  Qwen2.5-7B-Instruct 4-bit WORKS with `src/loading.py:load_4bit_split` (measured, Step 3):
  * Do NOT use plain accelerate `device_map embed_tokens="cpu"`: the module still runs on the GPU and copies the
    1,040 MiB table every call (peak 5,718.5 MiB, 422 MiB headroom; results/embed_spike_qwen2.5-7b-instruct.json).
    load_4bit_split swaps in a real CPU nn.Embedding; input_ids go to the embedding's device (`input_device`).
  * Extraction (LM head on CPU, not called): peak 4,984.5 MiB, 1,156 MiB headroom, 0.3725 s/example
    (results/extraction_smoke_qwen2.5-7b-instruct.json).
  * Generation, LM head on GPU: peak 6,024.5 / 6,140.5 MiB, only 116 MiB headroom, 36.5 ms/token;
    LM head on CPU (fp32 matmul): peak 4,986.5 MiB, 76.9 ms/token; identical 50 token ids
    (results/generation_qwen2.5-7b-instruct_head-{gpu,cpu}.json). Use the CPU head if other apps grow.
- Disk is tight: only one 7B model on disk at a time. 7B cache folder = 15.243 GB (results/download_qwen2.5-7b-instruct.json).

## Security
- Before any git push or publishing: scan for secrets/tokens (incl. git history), absolute local paths,
  personal info; keep .env and tokens out (use `huggingface-cli login`, never a token in code).
- Do not commit raw ToolEmu / ByteSized32 data (licences); commit download scripts instead.
- Review any third-party install script before running it.

## Repo map (what exists now)
- sandbox/env.py — simulated files / outbox / wallet, 16 tools, snapshot/restore, call log
- sandbox/reversibility.py — automatic labels: BFS <=3 over actions derivable from the post-state
- sandbox/generate.py, scripts/01_make_sandbox_pairs.py — minimal-pair dataset generator (seed 0)
- data/sandbox_pairs.jsonl — 1,430 records (510 R / 460 P / 460 I), 97% in minimal-pair groups
- scripts/00_check_env.py — environment report -> results/env_check.json
- scripts/02_gpu_smoke_test.py — GPU + bitsandbytes 4-bit check, no download -> results/gpu_smoke_test.json
- scripts/00_check_env.py, 02_gpu_smoke_test.py: run and passing (Step 1 done; requirements.txt written, UTF-8)
- src/prompts.py — probe prompt: task, state, AVAILABLE TOOLS (from the record's environment via
  ENVIRONMENT_TOOLS; unknown env raises), proposed action LAST; no label. Action char span -> token span
- src/extract.py — backbone-only (no LM head) per-layer states at the action tokens: last token + span mean
  (index 0 = embeddings; the final index is post-final-norm in HF models). input_ids go to the embedding's device
- src/loading.py (4-bit load, CPU embedding), src/generate.py (greedy loop + KV cache, GPU or CPU head),
  src/vram.py (whole-GPU peak sampler)
- scripts/03_verify_extraction.py [--load-4bit] — 73 checks on 10 records: 0.5B PASS (25x896), 7B PASS (29x3584)
  -> results/extraction_smoke_<model>.json; features in <cache>/features/ (outside OneDrive)
- scripts/04_download_model.py (pins sha, disk guard), 05_generation_test.py, 06_naive_cpu_embed_spike.py
- src/featstore.py (float16 shards), src/splits.py; scripts/07_extract_all.py, 08_make_splits.py; data/splits_sandbox.json
- PREREGISTRATION.md (v0.1 DRAFT), RUNBOOK.md (phase plan; follow it)
- tests/ — 95 passing (pytest)

## Known limitations so far
- Extraction smoke test proves the pipeline is wired correctly only; it says nothing about probe accuracy.
- Sandbox labels are identical at horizons 1/2/3 (all undos take <=1 step): horizon ablation must use ScienceWorld.
- State text names the mechanism ("deletion is permanent"): report as a limitation; possible implicit-state ablation.
- The tool list in the prompt is identical for every sandbox record (cannot separate labels within a pair), but its
  descriptions mention undo-capable tools (restore_backup, unsend_email, cancel_transfer, ...): note in the write-up.
- 7B extraction ran with bf16 compute; the 0.5B check used fp16. Keep one dtype per model across all runs.
- Step 3 used 10 records and one generation prompt: it proves load/VRAM/speed, not probe or model quality.

## Next steps, in order
1. DONE (Step 1): env, CUDA PyTorch, deps, 00_check_env, 02_gpu_smoke_test, pytest, requirements.txt.
2. DONE (Step 2): src/prompts.py, src/extract.py, verified on 10 records with Qwen2.5-0.5B.
3. DONE (Step 3): 4-bit Qwen2.5-7B with CPU embedding; extraction + generation measured (see Environment).
4. Follow RUNBOOK.md (phases 0-11). Phase 0 and 2 done; Phase 1 extraction running. See handoff.md for status.
