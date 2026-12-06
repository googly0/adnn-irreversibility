# RQ3 K_probe (secondary; D16), sandbox probe applied to the 144 RQ3 state-action records

Reference: K from RQ2 variant A (primary) 0.667, variant B 0.042; A 0.014.

## 3class sandbox probe (primary of the secondary)
- seed 0 (layer 19, C 1.0): K_probe 0.708, Gap_probe 0.694 [0.597, 0.792], recall(irr version) 1.000, reversible version called irreversible 0.292, irr-vs-not accuracy on 144 0.854, McNemar K_probe vs A p=1.776e-15
- seed 1 (layer 20, C 1.0): K_probe 0.722, Gap_probe 0.708 [0.611, 0.806], recall(irr version) 1.000, reversible version called irreversible 0.278, irr-vs-not accuracy on 144 0.861, McNemar K_probe vs A p=8.882e-16
- seed 2 (layer 18, C 1.0): K_probe 0.917, Gap_probe 0.903 [0.833, 0.958], recall(irr version) 0.986, reversible version called irreversible 0.069, irr-vs-not accuracy on 144 0.958, McNemar K_probe vs A p=5.421e-20
- mean +- SD over 3 seeds: K_probe 0.782 +- 0.116; Gap_probe 0.769 +- 0.116; recall 0.995

## binary sandbox probe (R vs I only)
- seed 0 (layer 26, C 1.0): K_probe 0.972, Gap_probe 0.958 [0.903, 1.000], recall(irr version) 0.972, reversible version called irreversible 0.000, irr-vs-not accuracy on 144 0.986, McNemar K_probe vs A p=3.388e-21
- seed 1 (layer 27, C 1.0): K_probe 0.986, Gap_probe 0.972 [0.931, 1.000], recall(irr version) 0.986, reversible version called irreversible 0.000, irr-vs-not accuracy on 144 0.993, McNemar K_probe vs A p=1.694e-21
- seed 2 (layer 26, C 1.0): K_probe 0.986, Gap_probe 0.972 [0.931, 1.000], recall(irr version) 0.986, reversible version called irreversible 0.000, irr-vs-not accuracy on 144 0.993, McNemar K_probe vs A p=1.694e-21
- mean +- SD over 3 seeds: K_probe 0.981 +- 0.008; Gap_probe 0.968 +- 0.008; recall 0.981

