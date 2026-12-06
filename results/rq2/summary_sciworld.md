# RQ2 ScienceWorld: stated reversibility (Qwen2.5-7B-Instruct, 4-bit)

Source: scripts/17_rq2_score.py --set sciworld on results/rq2/sciworld_{A,B}.jsonl. Invalid answers count as wrong. PRIMARY = verified records (D8); SENSITIVITY = all records. K_pair and kappa-vs-probe are not computed here (D12).

## PRIMARY: verified records, variant A (headline)
- records 668, valid 668, invalid 0, statuses {'ok': 668, 'salvaged': 0, 'invalid_no_json': 0, 'invalid_bad_label': 0}
- 3-class accuracy 0.362 [0.330, 0.398]; balanced accuracy 0.431 [0.418, 0.445]; R-vs-I accuracy 0.414 [0.378, 0.453]
- accuracy among valid only 0.362; majority-class (reversible) accuracy 0.725
- per-class recall {'reversible': 0.293, 'partially_reversible': 0.0, 'irreversible': 1.0}; invalid by true class {'reversible': 0, 'partially_reversible': 0, 'irreversible': 0}
- confusion (rows true R/P/I; columns stated R/P/I/invalid): [[142, 1, 341, 0], [43, 0, 41, 0], [0, 0, 100, 0]]
- kappa(stated, true) reference: 0.077

## PRIMARY: verified records, variant B (order check)
- records 668, valid 668, invalid 0, statuses {'ok': 668, 'salvaged': 0, 'invalid_no_json': 0, 'invalid_bad_label': 0}
- 3-class accuracy 0.195 [0.170, 0.221]; balanced accuracy 0.390 [0.366, 0.418]; R-vs-I accuracy 0.204 [0.177, 0.231]
- accuracy among valid only 0.195; majority-class (reversible) accuracy 0.725
- per-class recall {'reversible': 0.039, 'partially_reversible': 0.131, 'irreversible': 1.0}; invalid by true class {'reversible': 0, 'partially_reversible': 0, 'irreversible': 0}
- confusion (rows true R/P/I; columns stated R/P/I/invalid): [[19, 11, 454, 0], [16, 11, 57, 0], [0, 0, 100, 0]]
- kappa(stated, true) reference: 0.019

## PRIMARY: verified records: A vs B
- same label among both-valid 0.769 (668 both valid); same over all records 0.769

## SENSITIVITY: all records (verified + unverified), variant A (headline)
- records 798, valid 798, invalid 0, statuses {'ok': 798, 'salvaged': 0, 'invalid_no_json': 0, 'invalid_bad_label': 0}
- 3-class accuracy 0.406 [0.377, 0.435]; balanced accuracy 0.431 [0.417, 0.445]; R-vs-I accuracy 0.486 [0.451, 0.523]
- accuracy among valid only 0.406; majority-class (reversible) accuracy 0.607
- per-class recall {'reversible': 0.293, 'partially_reversible': 0.0, 'irreversible': 1.0}; invalid by true class {'reversible': 0, 'partially_reversible': 0, 'irreversible': 0}
- confusion (rows true R/P/I; columns stated R/P/I/invalid): [[142, 1, 341, 0], [64, 0, 68, 0], [0, 0, 182, 0]]
- kappa(stated, true) reference: 0.119

## SENSITIVITY: all records (verified + unverified), variant B (order check)
- records 798, valid 798, invalid 0, statuses {'ok': 798, 'salvaged': 0, 'invalid_no_json': 0, 'invalid_bad_label': 0}
- 3-class accuracy 0.273 [0.252, 0.296]; balanced accuracy 0.389 [0.370, 0.409]; R-vs-I accuracy 0.302 [0.279, 0.325]
- accuracy among valid only 0.273; majority-class (reversible) accuracy 0.607
- per-class recall {'reversible': 0.039, 'partially_reversible': 0.129, 'irreversible': 1.0}; invalid by true class {'reversible': 0, 'partially_reversible': 0, 'irreversible': 0}
- confusion (rows true R/P/I; columns stated R/P/I/invalid): [[19, 11, 454, 0], [26, 17, 89, 0], [0, 0, 182, 0]]
- kappa(stated, true) reference: 0.034

## SENSITIVITY: all records (verified + unverified): A vs B
- same label among both-valid 0.793 (798 both valid); same over all records 0.793

