# SUPERSEDED: ScienceWorld RQ1 outputs with scenario-level groups

Moved here on 2026-12-07 (DEVIATIONS.md D19). Nothing was edited or deleted; these are the 30 files that
`scripts/22_rq1_sciworld.py` had written to `results/rq1_sciworld/` when it was stopped (PID 21056).

**What they are.** ScienceWorld RQ1 stages `main` and `control` for both subsets (verified, all) and both targets, three seeds,
plus the `shuffle` stage for the verified subset. The `shuffle` stage of the `all` subset and the `posthoc` stage were never written.

**Why superseded.** The train/test split was by episode (D14, no episode on both sides), but inside the training split the CV folds
that choose the layer and C, the test bootstrap clusters and the shuffled-label permutation were grouped by `scenario_id`. Scenarios
of one episode (the same task and variation after different numbers of gold steps) are near-duplicate states, so they could fall
in different CV folds: cross-validated scores and the selected layer/C can be optimistic, and the intervals too narrow. The
replacement run groups by episode (`^(.*)-p\d+$`), permutes shuffled labels within episodes, and writes to `results/rq1_sciworld/`.

**Rule.** The episode-grouped result is primary regardless of outcome. These files are not used in any table, figure or paper
number. They are kept so the size of the effect of the grouping can be reported.

**Derived files also superseded:** `results/rq2/summary_sciworld_kappa.json` and `.md` (kappa(stated, probe)) used the layers and C
selected in these files; they are recomputed from the new main files.
