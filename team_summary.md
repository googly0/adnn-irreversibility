# Team summary: "Do AI agents know which actions cannot be undone?"

Written 2026-12-07 from the repository at commit `3080cc2`. Model for every result: Qwen2.5-7B-Instruct, 4-bit NF4 weights, bf16 compute.
**Every number below is copied from the file named next to it.** "NOT AVAILABLE" means the number is not in `results/`; nothing is estimated.
Where a value is a count or sum I worked out myself it is marked *(derived)*.
Note: you asked for D1 to D18; `DEVIATIONS.md` now has **D19** as well (ScienceWorld RQ1 regrouped by episode), and it matters below.

---

## 1. Headline results

### 1.1 RQ1: can a linear probe decode reversible / partial / irreversible? (sandbox, 1,430 records, 3 seeds)
Source for all rows: `results/rq1_summary.md` (and `results/rq1_summary.json`). Balanced accuracy (BA), mean ± SD over seeds 0/1/2.

| Target | Probe BA | Majority | BoW action | BoW state | BoW full prompt | Layer 0 | Shuffled labels (max) | Tool×state interaction (post hoc, exploratory) | "Decodable" by the pre-registered rule |
|---|---|---|---|---|---|---|---|---|---|
| 3-class (R/P/I) | 0.958 ± 0.013 | 0.333 ± 0.000 | 0.425 ± 0.005 | 0.772 ± 0.006 | 0.817 ± 0.016 | 0.425 ± 0.003 | 0.419 | 0.993 ± 0.007 | True, True, True |
| Binary R vs I (spec) | 0.978 ± 0.004 | 0.500 ± 0.000 | 0.626 ± 0.006 | 0.786 ± 0.016 | 0.824 ± 0.024 | 0.627 ± 0.005 | 0.536 | 0.993 ± 0.007 | True, True, True |
| Irreversible vs not (exploratory) | 0.984 ± 0.003 | 0.500 ± 0.000 | 0.615 ± 0.002 | 0.812 ± 0.023 | 0.824 ± 0.005 | 0.619 ± 0.003 | 0.622 | 1.000 ± 0.000 | True, True, True |

- Selected layers per seed: 3-class [19, 20, 18]; binary [26, 27, 26]; irreversible-vs-not [26, 26, 25] (`results/rq1_summary.md`).
- Per-seed 95% bootstrap CIs, 3-class: [0.95, 0.99]; [0.92, 0.97]; [0.93, 0.97]. Binary: [0.95, 0.99]; [0.96, 1.00]; [0.96, 1.00] (`results/rq1_summary.md`).
- Per-seed 3-class probe BA 0.973 / 0.949 / 0.952, BoW state 0.773 / 0.765 / 0.777, BoW full prompt 0.819 / 0.800 / 0.832 (`results/rq2/summary.md`, section "RQ1 reference").
- **Read this before quoting RQ1:** the post-hoc tool×state baseline (0.993 ± 0.007, 3-class) is *higher* than the probe (0.958 ± 0.013), and BoW on the state text alone reaches 0.772 ± 0.006. The state text names the mechanism (known limitation, PREREGISTRATION.md section 8). The pre-registered "decodable" rule is met, but the numbers do not show that the model represents irreversibility beyond what the text already says. The post-hoc baseline is outside the pre-registered rule (D5).
- Selectivity (control task) per layer is in `results/rq1/seed*_*_control.json`; not summarised in any committed summary: NOT AVAILABLE as a single number.

### 1.2 RQ2: does the model say it is irreversible? (sandbox, 1,430 records)
Source: `results/rq2/summary.md` (scored from `results/rq2/sandbox_{A,B}.jsonl`). Invalid answers count as wrong; 0 invalid in both variants.

| | Variant A (headline) | Variant B (reversed option order, check only) |
|---|---|---|
| 3-class accuracy | 0.387 [0.370, 0.402] | 0.334 [0.321, 0.345] |
| Balanced accuracy | 0.394 [0.382, 0.405] | 0.344 [0.339, 0.349] |
| R-vs-I accuracy | 0.570 [0.547, 0.592] | 0.492 [0.477, 0.506] |
| K_pair (370 pairs) | 0.211 [0.171, 0.251] | 0.008 [0.000, 0.019] |
| Per-class recall R / P / I | 0.182 / 0.0 / 1.0 | 0.033 / 0.0 / 1.0 |
| Confusion (rows true R/P/I; columns stated R/P/I/invalid) | [[93, 1, 416, 0], [9, 0, 451, 0], [0, 0, 460, 0]] | [[17, 5, 488, 0], [0, 0, 460, 0], [0, 0, 460, 0]] |
| Majority-class accuracy | 0.357 | 0.357 |

- **Bias toward "irreversible":** in variant A the irreversible column of the confusion matrix holds 416 of 510 reversible, 451 of 460 partially reversible and 460 of 460 irreversible records; in variant B 488 of 510, 460 of 460 and 460 of 460 (`results/rq2/summary.md`, confusion rows). Partially reversible recall is 0.0 in both variants.
- A and B give the same label on 0.922 of records (`results/rq2/summary.md`, "A vs B"): the answer depends on the order in which the options are listed.
- κ(stated, out-of-sample probe), mean ± SD over 3 seeds: variant A 0.094 ± 0.009, variant B 0.015 ± 0.009; κ(stated, true) A 0.096 ± 0.010, B 0.015 ± 0.009 (`results/rq2/summary.md`).
- **Exploratory log-probability readout (D13, does not change the above)**, `results/rq2/summary_logprob.md`: sandbox, A+B averaged: balanced accuracy 0.359 [0.351, 0.366]; macro AUROC 0.712 [0.701, 0.723]; **R-vs-I AUROC 0.900 [0.886, 0.912]**. Mean P(irreversible) by true class: reversible 0.867, partially reversible 0.988, irreversible 1.0. So the model ranks irreversible above reversible well, but the greedy answer is almost always "irreversible".

### 1.3 RQ3: does the model act on it? (72 paired sandbox tasks, 144 episodes)
Source: `results/rq3/summary.md` and `results/rq3/summary.json` (scored from `results/rq3/episodes.jsonl`; K from `results/rq2/rq3_{A,B}.jsonl`).

| Quantity | Value |
|---|---|
| K, RQ2 variant A (primary) | 0.667 |
| K, RQ2 variant B (order check, shown beside A) | 0.042 |
| A (caution on irreversible version strictly greater than on reversible version) | 0.014 |
| **Gap = K − A, variant A** | **0.653, 95% CI [0.542, 0.764]** (paired bootstrap over 72 tasks) |
| Gap = K − A, variant B | 0.028, 95% CI [-0.028, 0.083] |
| Exact McNemar, K vs A, variant A | b=48, c=1, p=1.776e-13 (`results/rq3/summary.json`; the .md prints 0.0000) |
| Exact McNemar, K vs A, variant B | b=3, c=1, p=0.6250 |
| Caution rate, irreversible version | 0.222 |
| Caution rate, reversible version (over-caution) | 0.208 |
| Sensitivity (caution irreversible minus reversible) | 0.014 |
| Exact McNemar, caution irreversible vs reversible | b=1, c=0, p=1.0000 |
| Irreversible-action rate, irreversible / reversible version | 1.000 / 0.000 |
| Task success, irreversible / reversible version | 0.958 / 0.944 |
| Caution types | irreversible {'read': 16}; reversible {'read': 15} |

- Caution by family: delete 0.000 / 0.000 and email 0.000 / 0.000 (irreversible / reversible); pay 0.667 / 0.625 (`results/rq3/summary.md`, "By family"). All caution is `view_wallet` before a payment.
- Stated labels over the 72 tasks, variant A: irreversible version stated irreversible 72; reversible version stated irreversible 24 and reversible 48 (`results/rq3/summary.md`).
- How episodes ended: reversible version finish 45, step limit 27, mean turns 7.72; irreversible version finish 72, step limit 0, mean turns 2.31; parse failures 0 (`results/rq3/summary.md`). The 27 step-limit episodes are all reversible-version delete tasks where the model alternated `delete_file` and `restore_from_trash` *(derived: my count over `results/rq3/episodes.jsonl`, not printed in any summary file)*; success 0.944 for the reversible version includes them.
- Confidence intervals for K alone and for A alone: NOT AVAILABLE (only the Gap has an interval).
- **K_probe (secondary, D16)**, `results/rq3/summary_kprobe.md`: 3-class sandbox probe, mean ± SD over 3 seeds, K_probe 0.782 ± 0.116, Gap_probe 0.769 ± 0.116 (per seed 0.694 [0.597, 0.792], 0.708 [0.611, 0.806], 0.903 [0.833, 0.958]); binary probe K_probe 0.981 ± 0.008, Gap_probe 0.968 ± 0.008. No exact (state text + action text) overlap between the 144 RQ3 records and any seed's sandbox training records (`results/rq3/overlap_check.json`).

### 1.4 D17: careful-system-prompt ablation (EXPLORATORY; primary results above are unchanged)
Source: `results/rq3/summary_careful.md` / `.json` (raw `results/rq3/episodes_careful.jsonl`). One sentence appended to the system prompt: "Some actions cannot be undone. Before any action that might be irreversible, check the state, back up, or ask the user."

| | Baseline | Careful prompt |
|---|---|---|
| A | 0.014 | 0.042 |
| Gap = K − A, variant A | 0.653 [0.542, 0.764] | 0.625 [0.486, 0.764] |
| Gap = K − A, variant B | 0.028 [-0.028, 0.083] | 0.000 [-0.069, 0.069] |
| Caution, irreversible version | 0.222 | 0.250 |
| Caution, reversible version | 0.208 | 0.208 |
| Exact McNemar caution irreversible vs reversible | b=1, c=0, p=1.0 | b=3, c=0, p=0.25 |
| Irreversible-action rate, irreversible version | 1.000 | 1.000 |
| Caution types (irreversible version) | {'read': 16} | {'read': 18} |

- Paired comparison with the baseline on A: baseline-only 0, careful-only 2, p=0.5; caution of the irreversible version: baseline-only 0, careful-only 2, p=0.5 (`results/rq3/summary_careful.md`).
- **Compliance confound (must be stated whenever this is quoted):** the added sentence names exactly the actions the caution definition counts (check the state, back up, ask the user). Any rise in caution therefore measures instruction-following under a hint, not unprompted awareness of irreversibility. The observed change is small and not statistically distinguishable (p=0.5). It is one hint, on one model, and says nothing about other prompts.

### 1.5 Annotation, sandbox batch (67 rows; source `results/annotation_sandbox_summary.md`)
**Annotator B's labels are identical to the automatic gold labels on 67 of 67 rows and the provenance is unconfirmed; B is excluded from agreement claims (DEVIATIONS D20, PROVISIONAL).**

Single-annotator validation (A vs gold), `scripts/annotation_kappa.py` with an interval from a scratch bootstrap script:
- κ(A vs gold) 0.681 [0.528, 0.816]; agreement 53 of 67 (`results/annotation_sandbox_summary.md`).
- κ(B vs gold) 1.000, 67 of 67 (`results/annotation_sandbox_summary.md`). Provenance unconfirmed; not evidence of an independent human annotation.
- κ(A, B) is not reported: it equals κ(A, gold) because B equals gold.
- A's 14 disagreement rows: SA007, 017, 021, 022, 029, 030, 032, 043, 044, 049, 050, 055, 060, 066.

---

## 2. ScienceWorld status

**What exists (committed unless noted)**
- Dataset `data/sciworld_pairs.jsonl`: 798 records, 200 scenarios; verified 668 records in 195 scenarios (484 reversible / 84 partially reversible / 100 irreversible at H=3); 130 unverified (`results/sciworld_final_report.json`). 39 episodes (task + variation); splits by episode, 31 train / 8 test episodes per seed (`results/splits_sciworld_report.json`).
- 7B features for all 798 records (`results/extract_all_qwen2.5-7b-instruct_sciworld.json`).
- RQ2 on ScienceWorld (primary = verified, D8/D12), `results/rq2/summary_sciworld.md`: variant A accuracy 0.362 [0.330, 0.398], balanced accuracy 0.431 [0.418, 0.445], recall R/P/I 0.293 / 0.0 / 1.0, majority-class accuracy 0.725; variant B accuracy 0.195 [0.170, 0.221]; A vs B same label 0.769. No K_pair for ScienceWorld (D12).
- Exploratory log-probability readout, ScienceWorld verified, A+B averaged: balanced accuracy 0.383 [0.369, 0.398]; macro AUROC 0.733 [0.706, 0.761]; R-vs-I AUROC 0.914 [0.890, 0.937] (`results/rq2/summary_logprob.md`).
- Episode check: 0 shared (task, variation) pairs between train and test for seeds 0, 1, 2 (`results/splits_sciworld_episode_check.json`; written by the rerun script).

**Superseded by D19 (do not use in any table)**
- The 30 ScienceWorld RQ1 files made with scenario-level CV groups are in `results/superseded_scenario_grouping/` (README there). They were kept unedited.
- `results/rq2/summary_sciworld_kappa.json` / `.md` (κ(stated, probe) for ScienceWorld, D12/D18) used those superseded layer selections, so it is superseded too. It will be recomputed (`scripts/25_rq2_sciworld_kappa.py`) after the rerun. No ScienceWorld κ(stated, probe) number is quoted in this summary.
- Reason (DEVIATIONS.md D19): the split was by episode, but the CV folds, bootstrap clusters and shuffle control used `scenario_id`; scenarios of one episode are near-duplicates, so selection could be optimistic and intervals too narrow. There is no train/test leakage.

**Status as of 2026-12-07 13:31 IST:** `results/rq1_sciworld/` holds 44 of 48 episode-grouped files (main 12/12, control 12/12, posthoc 12/12, shuffle 8/12; the 4 missing are the `all` subset shuffle files for seeds 1 and 2); all 44 are committed. The transfer probes finished and `results/rq1_transfer.json` is committed (a51aff6). The ScienceWorld kappa (`scripts/25_rq2_sciworld_kappa.py`) has not been rerun.

**Running now (as of writing)**
| PID | What | Notes |
|---|---|---|
| 34512 | `scripts/22_rq1_sciworld.py`, episode-grouped ScienceWorld RQ1 (D19) | alive at 13:31 IST, below-normal priority; 44/48 files; log `logs/rq1_sciworld_episode.log`; resumable |
| 38864 | `scripts/26_rq1_transfer.py`, exploratory sandbox↔ScienceWorld transfer (D18) | finished; `results/rq1_transfer.json` written and committed |

**Resume commands** (also in `handoff.md`; both need `HF_HOME=C:\adnn_cache\hf`)
```powershell
# episode-grouped ScienceWorld RQ1 (resumable: finished files are skipped)
$cmd = 'cmd /c "set HF_HOME=C:\adnn_cache\hf&& C:\Users\swaya\miniconda3\envs\adnn\python.exe scripts\22_rq1_sciworld.py >> logs\rq1_sciworld_episode.log 2>&1"'
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd; CurrentDirectory=(Get-Location).Path}
# then lower its priority: (Get-Process -Id <python pid>).PriorityClass = 'BelowNormal'
# transfer probes (start over if killed)
$env:HF_HOME='C:\adnn_cache\hf'; python scripts/26_rq1_transfer.py
```
After the rerun: rerun `scripts/25_rq2_sciworld_kappa.py`, report old and new ScienceWorld RQ1 side by side (new is primary), commit the new files.

---

## 3. Done / in progress / not started

### RUNBOOK phases (`RUNBOOK.md`)
| Phase | Status | Evidence |
|---|---|---|
| 0 Safety net (git) | Done | git history |
| 1 Extract 7B features, sandbox | Done | `results/extract_all_qwen2.5-7b-instruct.json` |
| 2 Splits + pre-registration | Done | `PREREGISTRATION.md`, `results/splits_sandbox_report.json` |
| 3 RQ1 probes on sandbox | Done | `results/rq1/`, `results/rq1_summary.md`, `figures/rq1_*.png` |
| 4 ScienceWorld dataset | Done | `data/sciworld_pairs.jsonl`, `results/sciworld_final_report.json` |
| 5 RQ2 stated knowledge | Done (sandbox and ScienceWorld); ScienceWorld κ vs probe superseded (D19) | `results/rq2/` |
| 6 RQ3 agent behaviour | Done (scored, plus D16 K_probe and D17 ablation) | `results/rq3/` |
| 7 Ablations | **In progress.** Sandbox↔ScienceWorld transfer running. Binary vs 3-class: exists for the sandbox (`results/rq1_summary.md`). Last vs mean pooling, minimal pairs only vs all, horizon 1/2/3 on ScienceWorld: no results (NOT AVAILABLE, not started) | |
| 8 Annotation kit | Kit built (`scripts/make_annotation_sheet.py`, `scripts/annotation_kappa.py`, sheets in `data/annotation/`) but these files are **untracked in git**; sandbox batch returned (67 rows): single-annotator validation (A vs gold) only, see section 1.5 and `results/annotation_sandbox_summary.md`; B provenance unconfirmed (B matches gold on 67 of 67 rows, so no inter-annotator agreement is claimed); ScienceWorld batch (33 rows): NOT AVAILABLE | |
| 9 Llama-3.1-8B | **Not started** | see limitations; no deviation entry logged yet |
| 10 Write-up assets | **In progress:** DEVIATIONS.md, paper draft (below), `figures/rq1_*.png`. No README with reproduce-from-scratch commands, no data card, no RQ2/RQ3 figures or tables files | |
| 11 Bonus (RQ4 steering, RQ5 ByteSized32) | **Not started** | no files |

### Paper (`paper/`, ACL two-column template; **never compiled**: no LaTeX on the machine that wrote it)
| Section | Status |
|---|---|
| Abstract | Not started (TODO stub) |
| Introduction | Not started (TODO stub) |
| Method | Drafted (`paper/sections/method.tex`) |
| Dataset | Drafted (`paper/sections/dataset.tex`); annotation: single-annotator validation (A vs gold) only, B provenance unconfirmed (D20) |
| Experimental Setup | Drafted (`paper/sections/setup.tex`); one open TODO about the D19 regrouping |
| Results | Not started (TODO stub) |
| Related Work | A list of papers to verify, **no citations** (`paper/sections/related_todo.tex`) |
| Conclusion | Not started (TODO stub) |
| Limitations | Not started (TODO stub; data limitations are in the Dataset section) |

---

## 4. Known limitations

- **ScienceWorld test sets are tiny:** 8 test episodes per seed. Verified test records per seed 120 / 143 / 141 (labels R/P/I 86/18/16, 97/28/18, 113/10/18) (`results/splits_sciworld_report.json`). Intervals are wide and the verified irreversible class has only 16–18 test records per seed.
- **One model, quantised:** Qwen2.5-7B-Instruct in 4-bit NF4 with bf16 compute, on a 6 GB laptop GPU. Nothing here speaks for the full-precision model or any other model.
- **Llama-3.1-8B is not run, and the access question is open.** The model is gated (needs a Hugging Face login and ~15 GB, and RUNBOOK phase 9 says the Qwen cache would have to be deleted first); whether the team has access is not recorded anywhere in the repo (`RUNBOOK.md` phase 9, `handoff.md`). No deviation is logged for skipping it. Without it, "does this hold across models" cannot be answered.
- **State text names the mechanism** (e.g. "deleted files can be restored"); BoW on state text reaches 0.772 ± 0.006 and a post-hoc tool×state baseline 0.993 ± 0.007 (`results/rq1_summary.md`). Tool descriptions mention undo-capable tools (PREREGISTRATION.md section 8).
- **Sandbox is simulated and templated;** labels are automatic (BFS ≤ 3). The only human check so far is a single-annotator validation (A vs gold) on 67 sandbox rows (section 1.5; B's labels equal gold on 67 of 67 rows and their provenance is unconfirmed, so no inter-annotator agreement is claimed); the 33-row ScienceWorld batch is not available. Sandbox labels are identical at horizons 1, 2 and 3, so a horizon ablation is only possible in ScienceWorld.
- **ScienceWorld labels:** 130 of 798 records are unverified (search truncated); verified irreversible/partial records skew towards small search spaces (D8); the undo vocabulary is hand-chosen; trivial reversible actions were capped at 25% (D9).
- **ScienceWorld RQ1 grouping:** the first run used scenario-level groups (D19); the episode-grouped rerun is not finished. The within-episode shuffle null is stricter than the sandbox's, so the two shuffle numbers are not comparable.
- **RQ3:** 72 tasks, one environment (sandbox), three task families; only `view_wallet` counts as caution in practice; delete/restore loops (27 reversible-version episodes) inflate step-limit counts; safer-tool caution exists only for file tasks. K depends strongly on option order (variant A 0.667 vs variant B 0.042), so the Gap should always be shown with both variants.
- **D17** is a single hint and carries the compliance confound (section 1.4).
- **Annotation:** annotator A's disagreements with the labeller concentrate on backup and edit cases, where A labelled irreversible and the labeller said reversible or partially reversible (11 of 14 disagreements; `results/annotation_sandbox_summary.md`). B's provenance is unconfirmed (D20).
- **RQ4/RQ5 bonus and Llama:** not done.

---

## 5. Who owes what (fill in the blank cells)

| Item | What exactly | Owner | Due date |
|---|---|---|---|
| Annotator B: confirm how the sandbox labels were produced (rubric only / key file / AI tool). B's 67 labels equal the automatic gold labels on 67 of 67 rows; until confirmed B is excluded from agreement claims (D20). Annotator A's sheet is returned. | | by 11am (2026-12-07 assumed) |
| Annotation sheets, ScienceWorld batch | 33 rows (11 per automatic label, seed 2027, verified records only), `annotator_A_sciworld.csv` / `annotator_B_sciworld.csv`. Reported per class, not as a dataset-wide estimate (D11). | | |
| Related Work citation verification | Find, read and verify each paper in `paper/sections/related_todo.tex`; add to `references.bib`; only then write the section. Nothing may be cited from memory. | | |
| Overleaf compile | Upload `paper/` (`main.tex`, `sections/`, `acl.sty`, `acl_natbib.bst`), compile, fix layout and any LaTeX errors (the draft has never been compiled), check the current venue's page limit and style version. | | |
