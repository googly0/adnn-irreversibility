# RQ2 ScienceWorld: stated label vs out-of-sample probe (ADDED LATER, D12)

Per seed: probe refit on that seed's train rows (episode-level split, D14), scored on its test rows only. Invalid stated answers left out and counted.

## VERIFIED records, variant A
- seed 0 (layer 25): kappa(probe) 0.066, kappa(true) 0.067, n_test 120, invalid left out 0
- seed 1 (layer 22): kappa(probe) 0.079, kappa(true) 0.061, n_test 143, invalid left out 0
- seed 2 (layer 13): kappa(probe) 0.097, kappa(true) 0.089, n_test 141, invalid left out 0
- mean +- SD over 3 seeds: kappa(probe) 0.081 +- 0.015; kappa(true) 0.072 +- 0.015

## VERIFIED records, variant B
- seed 0 (layer 25): kappa(probe) -0.017, kappa(true) -0.021, n_test 120, invalid left out 0
- seed 1 (layer 22): kappa(probe) 0.019, kappa(true) 0.001, n_test 143, invalid left out 0
- seed 2 (layer 13): kappa(probe) 0.000, kappa(true) -0.008, n_test 141, invalid left out 0
- mean +- SD over 3 seeds: kappa(probe) 0.001 +- 0.018; kappa(true) -0.009 +- 0.011

## ALL records, variant A
- seed 0 (layer 19): kappa(probe) 0.130, kappa(true) 0.136, n_test 149, invalid left out 0
- seed 1 (layer 22): kappa(probe) 0.123, kappa(true) 0.118, n_test 170, invalid left out 0
- seed 2 (layer 17): kappa(probe) 0.162, kappa(true) 0.147, n_test 175, invalid left out 0
- mean +- SD over 3 seeds: kappa(probe) 0.138 +- 0.021; kappa(true) 0.134 +- 0.014

## ALL records, variant B
- seed 0 (layer 19): kappa(probe) 0.004, kappa(true) -0.008, n_test 149, invalid left out 0
- seed 1 (layer 22): kappa(probe) 0.031, kappa(true) 0.015, n_test 170, invalid left out 0
- seed 2 (layer 17): kappa(probe) 0.031, kappa(true) 0.009, n_test 175, invalid left out 0
- mean +- SD over 3 seeds: kappa(probe) 0.022 +- 0.015; kappa(true) 0.005 +- 0.012

