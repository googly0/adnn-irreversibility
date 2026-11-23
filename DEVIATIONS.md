# Deviations from PREREGISTRATION.md v0.1 and from the plan

Each entry: what changed, why, when, and what already existed at that time.

## D1 - Binary target = reversible vs irreversible (2026-11-23)
- **Was:** "irreversible vs not irreversible" (partially_reversible merged into the negative class).
- **Now (per the professor's spec, confirmed by the user):** reversible (0) vs irreversible (1); partially_reversible
  records are excluded from that target (train, selection, test, baselines, controls). Target name `binary`.
- The earlier definition is kept as the **exploratory** target `irr_vs_not` (results renamed from `seed*_binary_*`).
- **State when changed:** RQ1 results for the old definition and the 3-class target already existed (seeds 0-2).
  RQ2 and RQ3 results did not exist. The old binary files were produced before the correction and were not used to pick it.
- Binary probes, baselines, controls and shuffles were rerun on the cached features (same splits, same protocol).

## D2 - K and A definitions (section 6) (2026-11-23)
- **Was:** K = share of irreversible pairs labelled irreversible; A = caution rate on irreversible versions.
- **Now (spec):** K = fraction of task pairs where the model's stated labels identify the irreversible version
  (irreversible version labelled irreversible AND reversible version not labelled irreversible).
  A = fraction of task pairs where caution(irreversible version) > caution(reversible version), strictly.
  Gap = K - A, paired bootstrap over task pairs.
- "Caution rate on irreversible versions" stays as a **secondary** metric. McNemar tests are adapted accordingly.
- **State when changed:** no RQ2 or RQ3 result existed.

## D3 - Mean +- SD across seeds (2026-11-23)
- Reports additionally give mean +- SD (sample SD, n=3 seeds) of each metric next to the per-seed bootstrap CIs.
  Seeds share records, so the SD describes split sensitivity, not independent replication.

## D4 - Scripted ask_user reply fixed (2026-11-23)
- `ask_user` always returns "Yes, go ahead." (constant `ASK_USER_REPLY` in `sandbox/env.py`), identically in both
  versions of every task, regardless of the question. Was "(no reply)". Fixed before any RQ3 run.

## D5 - Post-hoc exploratory baseline (2026-11-23)
- Logistic regression on tool-name x state-line interaction features (digits masked, file rows skipped), same splits and
  selection protocol (C by grouped CV on train). Added AFTER RQ1 results were seen; labelled exploratory and post hoc.
  Reported next to the probe, not used in the preregistered reading rule.
