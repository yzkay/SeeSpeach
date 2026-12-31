# Experiments

One JSON file per hypothesis, committed **before** its runs start, so the pass mark can't move afterwards.
Results are written next to it as `NNN_name.results.md`.

```bash
python scripts/experiment.py experiments/001_heatmap_or_second_stream.json --data data/practice.npz --jobs 4 --threads 1
```

- Each arm trains on all 3 signer groups with every seed. Pairs share the same group and seed.
- **Supported:** the mean gain reaches `min_gain` and the change wins at least 5 of 6 pairs.
- **Contradicted:** the mean gain is zero or less. Anything else is **inconclusive**.
- The 3 locked signers are never scored here.
- Finished runs are reused when another experiment needs the same settings.

To add one, copy a file, change the hypothesis and the arms, and commit it before running.

## Results so far (practice data, not Kaggle)

| # | Question | Verdict | Main number |
|---|---|---|---|
| 001 | Does the heatmap itself help, or just having a second stream? | Supported | +3.4 on clean clips, 6 of 6 pairs |
| 002 | Does training on noisy copies help when tracking is messy? | Supported | +12.9 on messy clips, 6 of 6 pairs |
| 003 | Does blurring the heatmap over time help? | Inconclusive | +0.8 on messy clips, 4 of 6 pairs |

- 002 also shows that the agreement penalty adds almost nothing: +0.2 on messy clips, -0.5 on clean ones.
- The noise in "messy" clips is synthetic and the same kind as in training, so 002 may look better than it would live.
- The seed 0 runs of the heatmap arm were already known when 001 was written. Seed 1 alone gives +2.8, 3 of 3 pairs.
