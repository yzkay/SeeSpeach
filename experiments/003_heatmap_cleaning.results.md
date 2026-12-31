# Does cleaning the heatmap by blurring it over time help?

**Hypothesis:** Heatmaps blurred over 5 frames beat the same heatmaps without the blur on messy clips.

**Verdict: inconclusive** on messy clips (pass mark: +1.0 points and at least 5 of 6 pairs).

## % right on messy clips

| Arm | Group 1, seed 0 | Group 2, seed 0 | Group 3, seed 0 | Group 1, seed 1 | Group 2, seed 1 | Group 3, seed 1 | Mean | Gain over not blurred | Pairs won |
|---|---|---|---|---|---|---|---|---|---|
| blurred | 84.3 | 86.4 | 81.3 | 83.9 | 87.1 | 83.5 | 84.4 | +0.8 | 4 of 6 |
| not blurred | 84.5 | 84.8 | 81.5 | 83.1 | 86.3 | 81.5 | 83.6 | | |

## % right on clean clips

| Arm | Group 1, seed 0 | Group 2, seed 0 | Group 3, seed 0 | Group 1, seed 1 | Group 2, seed 1 | Group 3, seed 1 | Mean | Gain over not blurred | Pairs won |
|---|---|---|---|---|---|---|---|---|---|
| blurred | 92.2 | 94.8 | 89.6 | 89.8 | 93.8 | 90.8 | 91.8 | +0.3 | 3 of 6 |
| not blurred | 92.3 | 94.0 | 89.7 | 89.8 | 93.4 | 90.1 | 91.6 | | |

Data: `practice.npz`. Shared settings: `--epochs 25 --max-len 32 --batch 32 --amp --dim 64`.
