# First comparison, on practice data (2026-12-31)

**This is not the Kaggle set.** It checks that the code works and gives a first hint about the models.

- **Data:** 2,387 clips from `scripts/build_practice.py`: 67 Korean signs and 20 Brazilian signs, 32 signers. The 3 locked signers were not scored.
- **Training:** 25 epochs, batch 32, clips resampled to at most 32 frames, one run per cell. Models were shrunk to run on a CPU: width 96 for one stream, 64 per stream for two. `old_cnn` stayed full size.
- **Correction:** `old_cnn` was first a guess at the lost code (88.1 mean). It is now the real CNN_Final from `legacy/model.ipynb`, with padding left out and slower batch norm averages, and was re-run.
- **Scores:** % of signs right on signers the model never saw, from the last epoch. "Messy" adds jitter, skipped frames and a lost hand to the clips, the same kinds of noise used in training.

| Model | Group 1 | Group 2 | Group 3 | Mean | Top 5 | Messy |
|---|---|---|---|---|---|---|
| old_cnn | 82.8 | 85.6 | 83.1 | 83.8 | 97.4 | 75.3 |
| cnn_transformer | 87.1 | 90.3 | 89.2 | 88.8 | 98.1 | 80.4 |
| two_stream_concat | 89.1 | 92.6 | 90.3 | 90.6 | 98.4 | 82.7 |
| two_stream_cross | 89.0 | 93.4 | 92.0 | 91.5 | 98.2 | 83.5 |
| heatmap_concat | 92.2 | 94.8 | 89.6 | 92.2 | 98.8 | 84.0 |
| heatmap_cross | 91.0 | 93.5 | 92.2 | 92.2 | 98.3 | 85.5 |

## Reading it

- Every two-stream model beat both one-stream models on average, by 1.8 to 8.4 points.
- `heatmap_cross` beat the first four models on all 3 groups, but over `two_stream_cross` the margin was only 0.1 and 0.2 points on two of them.
- `heatmap_concat` and `heatmap_cross` tie at 92.2, so the gain can't be credited to cross-attention.
- By the strict rule, with all six models in, the winner is `two_stream_concat`: every model after it lost at least one group to a simpler one.
- Each group has about 700 clips, so differences of about 1 point are within what chance or a different random start can produce.
- The Brazilian signs are close to solved (93.6-97.2). Most of the difference comes from the Korean signs (83.0-87.6).

## Reproduce

```bash
python scripts/build_practice.py data/practice_parts data/practice.npz
C="--epochs 25 --max-len 32 --batch 32 --amp"
R="python scripts/compare.py --data data/practice.npz --out runs/practice --jobs 4 --threads 1"
$R --models old_cnn -- $C
$R --models cnn_transformer -- $C --dim 96
$R --models two_stream_concat two_stream_cross heatmap_concat heatmap_cross -- $C --dim 64
```
