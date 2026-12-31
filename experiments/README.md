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
