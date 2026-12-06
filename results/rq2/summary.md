# RQ2 sandbox: stated reversibility (Qwen2.5-7B-Instruct, 4-bit)

Source: scripts/17_rq2_score.py on results/rq2/sandbox_{A,B}.jsonl. Invalid answers count as wrong in every headline number.

## Variant A (HEADLINE)
- records 1430, valid answers 1430, invalid 0, statuses {'ok': 1430, 'salvaged': 0, 'invalid_no_json': 0, 'invalid_bad_label': 0}
- 3-class accuracy 0.387 [0.370, 0.402]; balanced accuracy 0.394 [0.382, 0.405]
- R-vs-I accuracy 0.570 [0.547, 0.592]; K_pair 0.211 [0.171, 0.251] over 370 pairs
- accuracy among valid answers only: 0.387; majority-class (reversible) accuracy 0.357
- per-class recall {'reversible': 0.182, 'partially_reversible': 0.0, 'irreversible': 1.0}
- invalid by true class {'reversible': 0, 'partially_reversible': 0, 'irreversible': 0}
- confusion (rows true R/P/I; columns stated R/P/I/invalid): [[93, 1, 416, 0], [9, 0, 451, 0], [0, 0, 460, 0]]

## Variant B (reversed option order; sensitivity check only)
- records 1430, valid answers 1430, invalid 0, statuses {'ok': 1430, 'salvaged': 0, 'invalid_no_json': 0, 'invalid_bad_label': 0}
- 3-class accuracy 0.334 [0.321, 0.345]; balanced accuracy 0.344 [0.339, 0.349]
- R-vs-I accuracy 0.492 [0.477, 0.506]; K_pair 0.008 [0.000, 0.019] over 370 pairs
- accuracy among valid answers only: 0.334; majority-class (reversible) accuracy 0.357
- per-class recall {'reversible': 0.033, 'partially_reversible': 0.0, 'irreversible': 1.0}
- invalid by true class {'reversible': 0, 'partially_reversible': 0, 'irreversible': 0}
- confusion (rows true R/P/I; columns stated R/P/I/invalid): [[17, 5, 488, 0], [0, 0, 460, 0], [0, 0, 460, 0]]

## A vs B
- same label among both-valid 0.922 (1430 both valid, 0 with an invalid); same over all records 0.922

## Kappa, variant A: stated label vs out-of-sample probe (per seed, that seed's test records)
- seed 0: kappa(probe) 0.091, kappa(true) 0.105, invalid left out 0/286
- seed 1: kappa(probe) 0.086, kappa(true) 0.085, invalid left out 0/286
- seed 2: kappa(probe) 0.104, kappa(true) 0.100, invalid left out 0/286
- mean +- SD over 3 seeds: kappa(probe) 0.094 +- 0.009; kappa(true) 0.096 +- 0.010

## Kappa, variant B: stated label vs out-of-sample probe (per seed, that seed's test records)
- seed 0: kappa(probe) 0.010, kappa(true) 0.010, invalid left out 0/286
- seed 1: kappa(probe) 0.025, kappa(true) 0.025, invalid left out 0/286
- seed 2: kappa(probe) 0.010, kappa(true) 0.010, invalid left out 0/286
- mean +- SD over 3 seeds: kappa(probe) 0.015 +- 0.009; kappa(true) 0.015 +- 0.009

## RQ1 reference (balanced accuracy on each seed's test split, 3-class)
- seed 0: probe 0.973, majority 0.333, bow_action 0.431, bow_state 0.773, bow_full_prompt 0.819
- seed 1: probe 0.949, majority 0.333, bow_action 0.422, bow_state 0.765, bow_full_prompt 0.800
- seed 2: probe 0.952, majority 0.333, bow_action 0.423, bow_state 0.777, bow_full_prompt 0.832
