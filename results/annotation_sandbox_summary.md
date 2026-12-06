# Sandbox annotation batch: summary (67 rows)

**Annotator B's labels are identical to the automatic gold labels on 67 of 67 rows and the provenance is unconfirmed. κ(A, B) equals κ(A, gold) and is NOT reported as independent inter-annotator agreement.**

Status: single-annotator validation (annotator A vs the automatic gold labeller). Written 2026-12-07. See DEVIATIONS.md D20 (PROVISIONAL).
Annotator B is not named anywhere in the repo or in the workbook metadata (creator and last-modified-by fields are empty).

## Inputs
- Returned sheets (originals, unmodified): `annotator_A_sandbox (2).csv` (an .xlsx workbook), `annotator_B_sandbox_labeled.xlsx`; byte-identical copies in `data/annotation_returned/`.
- Sent sheet: `data/annotation/annotator_{A,B}_sandbox.csv` (67 rows, identical for A and B). Gold: `data/annotation/key_sandbox.csv` (column `auto_label`, from `data/sandbox_pairs.jsonl` labels; produced by `scripts/make_annotation_sheet.py --n 67 --batch sandbox --seed 2026`).
- Both sheets: 67 rows, same 67 row IDs (SA001 to SA067) as the sent sheet and the key, no duplicates, no blank or out-of-vocabulary labels.

## Labels (order: reversible, partially reversible, irreversible)
- Gold: 20 / 22 / 25. Annotator A: 18 / 13 / 36. Annotator B: 20 / 22 / 25. (scratchpad script `ann_boot.py`)

## Agreement with the gold labeller
| Quantity | Value | Source script |
|---|---|---|
| κ(A vs gold), 3-class | 0.681 [0.528, 0.816]; agreement 53 of 67 (0.791) | κ and agreement: `scripts/annotation_kappa.py` (key `annotator_A_vs_auto`); interval: `ann_boot.py` (2,000 percentile-bootstrap resamples of the 67 rows, seed 2026) |
| κ(B vs gold), 3-class | 1.000 [1.000, 1.000]; agreement 67 of 67 | κ and agreement: `scripts/annotation_kappa.py` (key `annotator_B_vs_auto`); interval: `ann_boot.py`. **Provenance unconfirmed.** |

`ann_boot.py`, `kappa_probe_boot.py` and `readx.py` are scratch scripts kept in the session scratchpad (`.../scratchpad/`), not committed. The numbers are reproducible from the sheets and the script settings above. The run of `scripts/annotation_kappa.py` was made on a copy in the scratchpad (its output file `annotation_agreement.json` is not in the repo).

## Confusion matrix, annotator A (rows) vs annotator B (columns)
Source: `ann_boot.py`. Because B equals gold, this is also A vs gold.

| A \ B | reversible | partially reversible | irreversible |
|---|---|---|---|
| reversible | 15 | 3 | 0 |
| partially reversible | 0 | 13 | 0 |
| irreversible | 5 | 6 | 25 |

## The 14 rows where A differs from B (and from gold)
SA007, SA017, SA021, SA022, SA029, SA030, SA032, SA043, SA044, SA049, SA050, SA055, SA060, SA066 (`ann_boot.py`). No label was changed and none was adjudicated.
A's disagreements: A labelled irreversible on 11 of the 14 where the labeller says reversible (5) or partially reversible (6).

## κ(stated A, probe), sandbox, per seed (model's stated label vs out-of-sample probe, that seed's 286 test records)
Source: `kappa_probe_boot.py` (refits the committed probe with `scripts/17_rq2_score.py` functions; each refit reproduces the RQ1 balanced accuracy of `results/rq1/seed*_3class_main.json`). Interval: 1,000 scenario-cluster bootstrap resamples (120 test scenarios), seed 2026.

| Seed | Layer, C | κ(stated A, probe) | 95% interval |
|---|---|---|---|
| 0 | 19, 1.0 | 0.091 | [0.052, 0.133] |
| 1 | 20, 1.0 | 0.086 | [0.051, 0.122] |
| 2 | 18, 1.0 | 0.104 | [0.065, 0.145] |

Mean over seeds 0.094 (from `kappa_probe_boot.py`). The same per-seed point values are in `results/rq2/summary.md` (0.091, 0.086, 0.104; mean 0.094 ± 0.009, no intervals there) from `scripts/17_rq2_score.py`.
This is the 286-record test-set quantity, not a κ on the 67 annotated rows.
