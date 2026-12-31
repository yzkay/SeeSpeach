# Does training on clean + noisy copies help when tracking is messy?

**Hypothesis:** Training with noisy copies and the agreement penalty beats training without noise on messy clips.

**Verdict: supported** on messy clips (pass mark: +1.0 points and at least 5 of 6 pairs).

## % right on messy clips

| Arm | Group 1, seed 0 | Group 2, seed 0 | Group 3, seed 0 | Group 1, seed 1 | Group 2, seed 1 | Group 3, seed 1 | Mean | Gain over no noise | Pairs won |
|---|---|---|---|---|---|---|---|---|---|
| noise + agreement | 82.1 | 85.2 | 80.7 | 83.1 | 86.2 | 79.8 | 82.8 | +12.9 | 6 of 6 |
| noise, no agreement | 82.3 | 86.6 | 78.6 | 82.3 | 86.7 | 79.3 | 82.6 | +12.7 | 6 of 6 |
| no noise | 70.5 | 74.3 | 66.4 | 71.4 | 71.3 | 65.6 | 69.9 | | |

## % right on clean clips

| Arm | Group 1, seed 0 | Group 2, seed 0 | Group 3, seed 0 | Group 1, seed 1 | Group 2, seed 1 | Group 3, seed 1 | Mean | Gain over no noise | Pairs won |
|---|---|---|---|---|---|---|---|---|---|
| noise + agreement | 89.1 | 92.6 | 90.3 | 88.8 | 93.3 | 90.3 | 90.7 | -0.2 | 2 of 6 |
| noise, no agreement | 90.1 | 92.6 | 91.2 | 89.8 | 93.5 | 90.1 | 91.2 | +0.3 | 4 of 6 |
| no noise | 89.5 | 93.7 | 90.7 | 90.3 | 92.2 | 89.0 | 90.9 | | |

Data: `practice.npz`. Shared settings: `--epochs 25 --max-len 32 --batch 32 --amp --dim 64`.
