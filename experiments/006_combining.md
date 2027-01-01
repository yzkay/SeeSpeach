# Does the heatmap model know something the plain model doesn't?

Written before these runs. Known at the time: on group 1 the plain CNN + Transformer got 75.4 and the heatmap model 74.3.

**Hypothesis:** averaging the two beats averaging two copies of the plain model that differ only in their random seed.
Averaging any two models helps a little, so the second copy is the fair control.

- Compare `cnn_transformer+heatmap_concat` with `cnn_transformer+plain_s1` (`scripts/combine.py`, equal weights).
- All runs: 60 epochs, settings of experiment 004. The second copy is trained by `kaggle/seeds/main.py`.
- **Supported** if the mix with the heatmap wins in all 3 groups and by at least 0.5 points on average, on clean clips.
- The 3 locked signers are not scored.
