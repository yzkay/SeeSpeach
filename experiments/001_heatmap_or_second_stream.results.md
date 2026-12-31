# Does the heatmap itself help, or just having a second stream?

**Hypothesis:** Points + heatmap beats a control with the same two-stream shape that reads the points twice.

**Verdict: supported** on clean clips (pass mark: +1.0 points and at least 5 of 6 pairs).

## % right on clean clips

| Arm | Group 1, seed 0 | Group 2, seed 0 | Group 3, seed 0 | Group 1, seed 1 | Group 2, seed 1 | Group 3, seed 1 | Mean | Gain over points twice | Pairs won |
|---|---|---|---|---|---|---|---|---|---|
| points + heatmap | 92.2 | 94.8 | 89.6 | 89.8 | 93.8 | 90.8 | 91.8 | +3.4 | 6 of 6 |
| points twice | 86.0 | 90.4 | 88.2 | 87.2 | 91.6 | 87.3 | 88.5 | | |

## % right on messy clips

| Arm | Group 1, seed 0 | Group 2, seed 0 | Group 3, seed 0 | Group 1, seed 1 | Group 2, seed 1 | Group 3, seed 1 | Mean | Gain over points twice | Pairs won |
|---|---|---|---|---|---|---|---|---|---|
| points + heatmap | 84.3 | 86.4 | 81.3 | 83.9 | 87.1 | 83.5 | 84.4 | +4.6 | 6 of 6 |
| points twice | 81.1 | 80.5 | 78.5 | 79.8 | 83.0 | 75.9 | 79.8 | | |

Data: `practice.npz`. Shared settings: `--epochs 25 --max-len 32 --batch 32 --amp --dim 64`.
