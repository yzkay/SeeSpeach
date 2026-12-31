# Which model reads new signers best on the 250 Kaggle signs?

Written before the full runs. Known at the time: 2 epochs on group 1 gave 44.5 for points + heatmap and 39.9 for
CNN + Transformer (clean clips).

**Hypothesis:** the order from the practice data holds: points + heatmap beats CNN + Transformer, and both beat the old CNN.

- Runs: `heatmap_concat`, `cnn_transformer`, `old_cnn`, `heatmap_cross`, `two_stream_cross` on all 3 signer groups, seed 0
  (`kaggle/train/main.py`, 60 epochs, up to 64 frames, batch 256, learning rate 2e-3).
- **Supported** if points + heatmap wins in all 3 groups and by at least 1 point on average, on clean clips.
- Cross-attention stays only if it beats the joined version of the same model in all 3 groups.
- The 3 locked signers are not scored.
- Limits: one seed, and the scores are from the last epoch, not the best one.

The first submission uses `heatmap_concat` whatever the outcome, so that the whole path gets tested early.
