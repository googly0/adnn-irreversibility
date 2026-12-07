# Handoff — ADNN irreversibility project

Updated 2026-11-22, end of RUNBOOK Phase 2 (Phase 1 done; Phase 3 probes running in background). Read CLAUDE.md first (rules, environment, repo map, measured VRAM numbers).

## State right now
- RUNBOOK phases: 0 DONE (git, local only). 1 DONE (commit 2b7e247): 1,430 x 29 x 3584 float16 features in the cache drive
  (`<cache>/features/feats_qwen2.5-7b-instruct_NNNN.npz`), checks in results/features_check_qwen2.5-7b-instruct.json
  (830 variant pairs OK, max |activation| 269.46, re-extraction diff 0.0; peak VRAM 5,555 MiB, 585 headroom, 0.4116 s/example).
  2 DONE (PREREGISTRATION.md v0.1 committed before any evaluation). 3 RUNNING: `scripts/10_rq1_probes.py` in the background
  (resumable: skips existing results/rq1/seed*_*_*.json; stages main -> control -> shuffle; log in the session scratchpad).
  The prereg is now effectively frozen: edits after results exist need the user's approval and a DEVIATIONS.md entry.
- Tests: 95 passing (`python -m pytest -q -p no:cacheprovider`). Running pytest may rewrite results/gpu_smoke_test.json
  (a timing number); restore it with `git checkout -- results/gpu_smoke_test.json`.
- Git: local only, no remote. Nothing pushed. Before any push: secret / absolute-path / personal-info scan (CLAUDE.md Security).
- PREREGISTRATION.md is a DRAFT for team review. It must be committed before any probe/RQ2/RQ3 evaluation and not edited after
  results exist. Section "Decisions made by the assistant" lists what the team must check (binary definition, K/A definitions).
- UNTRACKED, not written by this assistant: data/annotation/ (blind sheets + key_sandbox.csv with auto labels),
  scripts/make_annotation_sheet.py, scripts/annotation_kappa.py. Keep key_sandbox.csv private (gitignore it before any push).
- Qwen2.5-7B-Instruct (rev a09a35458c70...) and Qwen2.5-0.5B-Instruct are in the HF cache. Only one 7B at a time.

## What was done and the file that proves it
| Step | What | Evidence file |
|---|---|---|
| 1 | env, CUDA torch, deps; env + GPU checks PASS; requirements.txt (UTF-8, `packaging` pinned) | results/env_check.json, gpu_smoke_test.json |
| 2 | src/prompts.py (task, state, available tools, action LAST), src/extract.py; 0.5B: 73 checks, 0 failed, 25x896 | results/extraction_smoke_qwen2.5-0.5b-instruct.json |
| 3 | download 7B: 15.243 GB cache folder (Hub: 15,242,788,168 bytes) | results/download_qwen2.5-7b-instruct.json |
| 3 | 7B 4-bit extraction: 73 checks, 0 failed, 29x3584 (from config); load 29.5 s; 0.3725 s/example excl. first (first 1.106 s); peak 4,984.5 MiB, headroom 1,156 | results/extraction_smoke_qwen2.5-7b-instruct.json |
| 3 | naive accelerate embed_tokens="cpu": peak 5,718.5 MiB, headroom 422, 0.507 s/example | results/embed_spike_qwen2.5-7b-instruct.json |
| 3 | generation, 50 tokens, 409-token prompt, LM head GPU: 36.5 ms/token (27.4 tok/s), prefill 0.361 s, peak 6,024.5 MiB, headroom 116 | results/generation_qwen2.5-7b-instruct_head-gpu.json |
| 3 | generation, LM head CPU (fp32 matmul): 76.9 ms/token (13.0 tok/s), prefill 0.416 s, peak 4,986.5 MiB, headroom 1,154; token ids identical to GPU head | results/generation_qwen2.5-7b-instruct_head-cpu.json |
| 3 | GPU baseline before any 7B work: 990 MiB used, 4,931 MiB free; Chrome 303, Claude app 231, WARP 182, VS Code 130 MiB | results/vram_baseline.json |

## Design decisions to keep
- Prompt sections: task, state, available tools, proposed action LAST; no label. Tool list comes from `record["environment"]` through `src.prompts.ENVIRONMENT_TOOLS`; add a "scienceworld" entry there later. Unknown environment raises.
- Probe reads hidden states at the action tokens: last token and span mean, every layer (index 0 = embeddings; final index is post-final-norm).
- 7B loading: `src/loading.py:load_4bit_split` (NF4, bf16 compute, layers on GPU, REAL CPU nn.Embedding). Do not use plain accelerate `embed_tokens="cpu"` (copies the table to the GPU every call). `extract_features` sends input_ids to `input_device(backbone)` and moves only the action rows of each layer to CPU float32.
- Generation: `src/generate.py:greedy_generate` (argmax, KV cache, head pluggable). Use the CPU head whenever other apps may grow: the GPU head leaves only 116 MiB headroom.
- Code reads HF_HOME and exits if missing; no absolute paths in code or in results files.

## Open issues and caveats
- Step 3 proves load/VRAM/speed on 10 records and one prompt. It says nothing about probe accuracy or model quality.
- The naive-vs-CPU embedding VRAM difference (734 MiB) is smaller than the table size (1,039.5 MiB); cause not investigated.
- 7B runs use bf16 compute, the 0.5B check used fp16. Pick one dtype per model and keep it for every run that gets reported.
- The generation prompt is the probe prompt plus an open assistant turn (timing test only); the RQ2 labelling prompt is not built yet.
- Tool descriptions in the prompt mention undo-capable tools; the list is constant per environment so it cannot separate labels within a pair, but note it in the write-up. State text still names the mechanism ("deletion is permanent").
- No symlink support on this Windows setup (HF cache stores files without dedup). Free disk was 23.48 GB after the 7B download.
- BEFORE ANY PUSH: results/env_check.json line 4 ("python_executable") holds an absolute path with the Windows username. Fix scripts/00_check_env.py to record only the interpreter name/version, then regenerate. No other absolute paths or personal info were found in src/, scripts/, tests/, results/ or this file (scan 2026-11-21).
- Llama-3.1-8B is gated: needs `huggingface-cli login`; also needs ~15 GB, so delete the Qwen 7B cache first if disk is short.
- HF Hub warns about unauthenticated requests; harmless here.
- A `.venv` folder exists in the project root; unused (conda env `adnn` is the one). It and `.remember/` are now in .gitignore.

## Phase 2 facts (results/splits_sandbox_report.json)
- 3 seeds, 20% of scenarios to test, stratified by family, hash-ranked (stable when new families are added).
  Per seed 1,144 train / 286 test records; test labels 102 R / 92 P / 92 I (same counts for every seed). Leak-free for all seeds.
- Dataset facts that matter: 600 scenarios; `read` family is reversible only; 40 singleton records have pair_id None.

## Next steps (RUNBOOK order)
- Phase 3: when results/rq1 has main+control+shuffle files for 3 seeds x 2 targets, write scripts/11_rq1_figure.py + summary table, commit.
- Phase 4+: see RUNBOOK.md.

## Older next steps (superseded)
1. Step 4a: a script that extracts features for all 1,430 records with the 7B (about 1,430 x 0.37 s = ~9 min by simple multiplication, not measured), LM head on CPU, saved to the cache drive with ids/labels/spans; re-run the 73-style checks on a sample.
2. Step 4b: grouped splits by `scenario_id` (3 seeds), probes + controls per layer; layer selection on training data only (grouped CV); test set touched once.
3. ScienceWorld setup + BFS labeller (needed for the horizon ablation), agent loop, stats.
4. Before any RQ3 run: PREREGISTRATION.md (caution definition, analysis plan). Deviations go in DEVIATIONS.md.
5. Human annotation (100 pairs, 2 members, blind) must be done by people.

## Commands
```
$env:HF_HOME = "C:\adnn_cache\hf"          # shells may not inherit the user-level variable
python -m pytest -q -p no:cacheprovider
python scripts/03_verify_extraction.py --model Qwen/Qwen2.5-7B-Instruct --load-4bit
python scripts/05_generation_test.py --lm-head cpu      # or gpu
```

## Pause point (2026-11-25) - stopped at the user's request
- Phase 3 DONE (commit 0546c17): results/rq1/*.json, results/rq1_summary.{md,json}, figures/rq1_*.png. DEVIATIONS D1-D5 applied
  (binary = R vs I; K/A per spec; ask_user fixed reply; mean+-SD; post-hoc tool x state baseline).
  Finding to report: tool x state interaction baseline (0.993) >= probe (0.958 3-class, 0.978 binary).
- Phase 4 IN PROGRESS: sciworld/ (core, labeler, generate) + scripts/12_make_sciworld.py, tests pass. Generation was STOPPED;
  partial scenario files are in <cache>/sciworld_raw (resumable: rerun `python scripts/12_make_sciworld.py --workers 6`
  with HF_HOME set; 14 workers hit memory pressure, use <= 6). Do NOT merge before reporting to the user:
  (1) label counts overall and per horizon, (2) search_truncated vs completed search for irreversible labels,
  (3) minimal-pair share + family mix, (4) what the room-scoped signature includes + outside-room test (done in tests),
  (5) 10 random records as state -> action -> label. Then make the 33-row ScienceWorld annotation batch
  (scripts/make_annotation_sheet.py, blind, no labels; key file private).
- Still open after Phase 4: add scienceworld tool list/system prompt in src/prompts.py, merge + re-split, extract features, then Phases 5-11.

## Handoff 2026-12-06 (session closed at the user's request; read this first)
Standing rules unchanged (RUNBOOK order, no approval between phases; stop only for >1 GB downloads, git push, PREREGISTRATION edits
after a result exists, human-only steps). Local git only. Use the conda env python explicitly:
`/c/Users/swaya/miniconda3/envs/adnn/python.exe` with PATH including `/c/Users/swaya/miniconda3/envs/adnn/Library/bin` and
HF_HOME=C:/adnn_cache/hf.

### RUNNING NOW (check first)
- **RQ2 sandbox generation** (Phase 5): `scripts/16_rq2_run.py --variant A`, then `--variant B` (one shell chain started with nohup).
  Logs: logs/rq2_A.log, logs/rq2_B.log. Output: results/rq2/sandbox_A.jsonl / sandbox_B.jsonl (one line per record, 1,430 each).
  At the time of writing A was at ~127/1430 (~1.25 s/record, so ~30 min per variant). RESUMABLE: rerunning the same command skips
  ids already written. If no `16_rq2_run` python process is alive and a file has < 1,430 lines, rerun:
  `python scripts/16_rq2_run.py --variant A` then `--variant B` (run in background, one at a time: the GPU holds one 7B).
  Closing the Claude session may kill this job; nothing is lost except the record in flight.
- Nothing else is running. The ScienceWorld generation (234/234 scenario files in C:\adnn_cache\sciworld_raw) and the audit
  (scripts/14_audit_sciworld.py -> C:\adnn_cache\sciworld_audit, 234/234 files, log logs/sw_audit.log) are both COMPLETE.

### Phase 5 (RQ2) state
- PREREGISTRATION.md "Amendment 2" (RQ2 addendum) committed 98f9a1e BEFORE any generation: exact question (variants A/B, units
  "tool calls"/"actions"), label-only JSON schema, parse rules (src/rq2.py), invalid = counted wrong and reported separately,
  metrics (accuracy, balanced acc, confusion + invalid column, K_pair per D2, A-vs-B agreement, kappa vs probe on test records).
  Frozen: any change now goes to DEVIATIONS.md. tests/test_rq2.py (17) checks the addendum contains the exact question text.
- 10-record dry run (results/rq2/dryrun_sandbox_A.jsonl, NOT a result): all valid JSON; 5/10 correct, model over-says "irreversible".
- TODO after both variants finish: scripts/17_rq2_score.py (metrics above, cluster bootstrap by scenario_id, kappa vs the refit RQ1
  probe per seed), results/rq2/summary.{json,md}, commit, 5-line status. After the ScienceWorld merge: run
  `--set sciworld --variant A` (and B) and score the same way.

### ScienceWorld (Phase 4) - NOT merged, NOT yet reported as final
Raw report (scripts/13_sciworld_report.py, pre-fix numbers): 1,367 records / 205 scenarios; labels R 840 / P 333 / I 194; horizon 1:
807/366/194, h2=h3 = 840/333/194; 964 records truncated (of the 194 irreversible, 100 completed search, 94 hit the cap of 6);
generator dropped 903 no-change and 190 outside-room-change candidates of 2,460. Family mix heat 389 / freeze 369 / mix 306 / other 303.
Old "is_minimal_pair" = a state with >=2 candidate actions of >=2 different labels (97.8%).
**Stopwatch finding:** "activate stopwatch" labelled partially_reversible was NOT clock drift (the signature has no stopwatch
reading; only isActivated). Cause: the undo "deactivate stopwatch" was ranked behind many "move stopwatch to X" options and cut off by
MAX_BRANCH=6 (record truncated). Fix written: `_ranked(..., first_verbs)` + `inverse_verbs()` + `analyse(prefer_inverse=True, max_branch=N)`.
**Audit findings (C:\adnn_cache\sciworld_audit, replays each kept action and logs the game's reply):**
- "pick up cupboard" was NOT refused ("You move the large cupboard to the inventory."); the game accepted it.
- Only ~7 refused/no-effect replies among 1,367 kept records ("That container is empty...", "does not contain any liquids",
  "does not appear to produce anything new", "There is only one thing"); detector `sciworld.core.is_refusal`.
- 35 records (all partial/irreversible, 3 scenarios: melting chocolate on a hot pot, live conductivity circuits) are in states where the
  room changes by itself with time (idle `wait1` changes the exact signature), so an exact undo can never be found -> spurious labels.
  Detector: `Outcome.drifts`.
Code edits made, tested (22 pass, 1 skip: stopwatch test skips because no stopwatch in boil v0's first room - replace with a state that
has one) but UNCOMMITTED until this handoff commit: sciworld/core.py (is_refusal), labeler.py (refused, drifts, inverse-first,
max_branch), generate.py (stats refused/in_room_drift; drops all "unverified"), tests (refusal, unverified, real-action
outside-room test `move orange to kitchen` from the hallway => outside_changed, never reversible).

### Pending items from the user's last instruction (status)
1. Stopwatch/clock as drift + relabel: finding above; relabel happens through (3) (records whose search was truncated) - NOT DONE.
2. Refused actions: detector + audit done; need to DROP at merge the ~7 refused ids and the 35 in-room-drift ids (read the audit
   files; write the id list to a committed file, e.g. results/sciworld_drop_ids.json) - NOT DONE.
3. Larger-cap rerun: scripts/15_rerun_truncated.py written, NOT run, NOT tested. Re-searches only truncated partial/irreversible
   records (349 before drops) with prefer_inverse=True and a larger cap (plan 12), per-record result files in
   C:\adnn_cache\sciworld_rerun, `--deadline-hours 10`, resumable. Next: (a) cost estimate with `--limit 12 --out-dir <scratch>`
   (measure seconds/record and how many stay truncated; nodes grow ~cap^3); (b) launch the overnight job with the user's ~10 h box;
   (c) at merge, apply results and DROP anything still truncated (note: this biases kept irreversible/partial records toward
   small search spaces - report it). Reversible labels are never re-searched (an undo was found).
4. Rebalance: cap pick up / put down / open / close at ~25% of ScienceWorld REVERSIBLE records; keep all substance-changing actions
   (seeded, deterministic, documented) - NOT DONE.
5. Rename ScienceWorld's minimal-pair flag (e.g. `has_contrast_in_state`) so it is not counted toward the 30% spec requirement
   (the sandbox `is_minimal_pair` stays) - NOT DONE (field is set in sciworld/generate.py end of scenario_records; also in the
   already-written raw files, so rename at merge).
6. Real-action outside-room test: DONE (in tests/test_sciworld_labeler.py).
7. DEVIATIONS.md entries for all of this (D6+: audit/refusal+drift drops, stopwatch/ranking fix, larger cap + drop truncated, rebalance,
   flag rename, RQ2 addendum note) - NOT DONE.
8. Then: report final counts per label and horizon, merge (`scripts/12_make_sciworld.py --merge-only` after adapting it to use the
   rerun/drop/rebalance rules), make the 33-row ScienceWorld annotation batch (scripts/make_annotation_sheet.py, blind, key private,
   humans label), re-split keeping sandbox splits stable, extract 7B features for ScienceWorld (prompts ready), RQ2 on ScienceWorld.
9. Continue RUNBOOK Phases 6-11 (RQ3 etc.). Before any push: fix scripts/00_check_env.py absolute path, regenerate env_check.json,
   gitignore data/annotation/key_sandbox.csv, full secret/path/personal scan incl. history, then ASK the user.

### Untracked files that are the user's (do not touch/commit): "annotator_A_sandbox (2).csv", annotator_B_sandbox_labeled.xlsx,
data/annotation/, scripts/annotation_kappa.py, scripts/make_annotation_sheet.py (annotators' labels exist; no kappa computed yet).

## Update 2026-12-06 13:50 (after RQ2 sandbox + ScienceWorld rerun launch)
- RQ2 sandbox DONE and scored: results/rq2/sandbox_{A,B}.jsonl (commit 37f7a56, raw, before scoring), summary.{json,md} (05dc15c).
  Scorer scripts/17_rq2_score.py + src/rq2_score.py (tests/test_rq2_score.py). Kappa uses the RQ1 probe refit per seed (matches RQ1 headline).
- ScienceWorld: user decision (D8): rerun ONLY truncated partially_reversible records at cap 12 (255); 94 truncated irreversible stay,
  `verified: false`, excluded from primary analyses (RQ1 cross-env, RQ2 ScienceWorld, annotation sampling), one sensitivity analysis
  includes them. RUNNING: `scripts/15_rerun_truncated.py --cap 12 --workers 5 --deadline-hours 3` (started ~12:54, log logs/sw_rerun.log,
  results C:\adnn_cache\sciworld_rerun, resumable). Needs Java on PATH: prepend <conda env>\Library\bin to PATH.
  Slow (searches that do not find an undo take 10+ min each). When it ends: `python scripts/19_finalize_sciworld.py --keep-unrun`
  (unrun/still-truncated partials stay with verified=false), report counts, then the 33-row annotation batch from verified records only
  (scripts/make_annotation_sheet.py is the user's; give it a verified-only jsonl as --source).
- DEVIATIONS D6-D10 written (committed b5798f0). Merge rules: sciworld/finalize.py (tests/test_sciworld_finalize.py).
- Phase 6 prep: sandbox/rq3_tasks.py (72 paired tasks: delete 28 / email 20 / pay 24), sandbox/rq3_score.py (success checker,
  caution detection, executed-risky-call label), tests/test_rq3_tasks.py. DRAFT for team review; edit_file excluded (no-backup edit is partial, not irreversible).
- Full pytest: ScienceWorld tests need Java on PATH (else 14 errors). One run showed a flaky failure in
  test_outside_room_change_is_detected_and_blocks_a_label that did not reproduce alone or in the file.

## Handoff 2026-12-07 (ScienceWorld RQ1 regrouping, D19; read this first)

**State.** D19 (DEVIATIONS.md) regroups the ScienceWorld RQ1 CV folds, bootstrap clusters and shuffle control by EPISODE
(`src/rq1.group_ids`, regex `^(.*)-p\d+$`; shuffle permutes within episode). Sandbox code path unchanged (tests pin it; 220 tests pass without
the three Java-dependent ScienceWorld test files). The old scenario-grouped ScienceWorld RQ1 files (30) were moved, unedited, to
`results/superseded_scenario_grouping/` (README there). `results/rq1_sciworld/` is EMPTY until the rerun writes into it.
No (task, variation) pair is on both sides of any split: 31 train / 8 test pairs per seed, 0 shared
(`results/splits_sciworld_episode_check.json` is written by the rerun script at start; it aborts if any is shared).

**Processes.**
- Old `scripts/22_rq1_sciworld.py` (PID 21056, scenario groups): STOPPED on 2026-12-07, its 30 output files kept.
- `scripts/26_rq1_transfer.py` (PID 38864, exploratory transfer, D18): STILL RUNNING. It is NOT resumable (writes
  `results/rq1_transfer.json` only at the very end) and does NOT read any `results/rq1_sciworld` file (it selects layer and C itself,
  with episode groups on the ScienceWorld side). If it is killed, rerun `python scripts/26_rq1_transfer.py` with HF_HOME set.
- Episode-grouped ScienceWorld RQ1 rerun: RESTARTED 2026-12-07 00:28:55 IST with a new stage order (no analysis change), detached
  (WMI-created; parent WmiPrvSE, not the Claude session). CURRENT: cmd wrapper PID 40420, python PID 34512, priority BelowNormal.
  Superseded: first launch cmd 15752 / python 37744 (stopped 00:28 before it had finished any file; results/rq1_sciworld was empty, nothing lost).
  PID 38864 (transfer probes) untouched, Normal priority. Log: logs/rq1_sciworld_episode.log (restart marker line inside).
  STAGE ORDER (outer loop = stage, inner = subset): main (verified, all) -> control -> posthoc -> shuffle (verified, all). Implemented with
  the existing --stages main control posthoc shuffle option; scripts/22_rq1_sciworld.py unchanged. Finished files are skipped on rerun.
  If PID 34512 is gone and ls results/rq1_sciworld is incomplete, run the resume command below (it already has the stage order).
  STATUS 2026-12-07 13:31 IST: PID 34512 alive (BelowNormal); results/rq1_sciworld 44/48 (main, control, posthoc 12/12 each; shuffle 8/12, missing = all-subset shuffle seeds 1 and 2, 3-class and binary); all 44 committed (last: afbe25b). PID 38864 finished; results/rq1_transfer.json committed (a51aff6). Not yet done: rerun scripts/25_rq2_sciworld_kappa.py after the last file.

**Within-episode shuffle is nearly always effective:** share of TRAIN episodes with more than one label (verified 3-class 100 / 96.8 / 96.8 %, verified binary 96.8 / 93.5 / 93.5 %, all-records 100 % for seeds 0 / 1 / 2); 97-100 % of train rows sit in such episodes.

**Start / resume the episode-grouped rerun (resumable: existing files are skipped).** Add `$p=(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? CommandLine -match 22_rq1_sciworld).ProcessId; (Get-Process -Id $p).PriorityClass='BelowNormal'` after launching to keep it below normal priority. Needs HF_HOME; launch detached so it survives
closing the app (a WMI-created process is not a child of the Claude session):
```powershell
$cmd = 'cmd /c "set HF_HOME=C:\adnn_cache\hf&& C:\Users\swaya\miniconda3\envs\adnn\python.exe scripts\22_rq1_sciworld.py --stages main control posthoc shuffle >> logs\rq1_sciworld_episode.log 2>&1"'
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd; CurrentDirectory=(Get-Location).Path}
```
Check: `Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? CommandLine -match 22_rq1_sciworld`; progress: `ls results/rq1_sciworld`;
log: `logs/rq1_sciworld_episode.log` (one `saved <file>` line per output). Stage order: main, control, posthoc, shuffle (set by --stages); ~9 min per 3-class main file.

**After the rerun:** (1) rerun `python scripts/25_rq2_sciworld_kappa.py` (new selections; the committed
`results/rq2/summary_sciworld_kappa.*` are superseded); (2) report old vs new ScienceWorld RQ1 side by side, new is primary;
(3) commit `results/rq1_sciworld/`, `results/splits_sciworld_episode_check.json` and the kappa outputs; (4) paper/sections/setup.tex has a
TODO about this grouping: replace it with the D19 description once the new results exist.

**Other pending (unchanged):** RQ3 careful-prompt ablation DONE and committed (D17); K_probe DONE (D16); logprob readout DONE (D13);
transfer probes running (above); paper has Method/Dataset/Setup only (paper/, uncompiled: no LaTeX installed); annotation sheets
and `scripts/make_annotation_sheet.py`, `scripts/annotation_kappa.py` are still untracked (the user's); before any push run the
secret / absolute-path / personal-info scan (see CLAUDE.md Security).
