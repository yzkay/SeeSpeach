# Does the body + close-up hands model hold its lead, and does longer training add to it?

Written before these runs. Known at the time (mean of 3 groups): `two_stream_cross` 73.3 and `cnn_transformer` 72.5 at 60 epochs,
`cnn_transformer` with hidden parts and 180 epochs 73.3.

**Hypothesis:** the lead holds with a second seed, and hidden parts with 180 epochs lift the hands model as well.

- `hands_s1`: seed 1, 60 epochs. The lead **holds** if it beats `cnn_transformer` with seed 1 (experiment 006) in all 3 groups.
- `hands_long`: hidden parts, 180 epochs. **Supported** if it beats `two_stream_cross` from 004 in all 3 groups and by at least
  1 point on average, on clean clips.
- Run by `kaggle/hands/main.py`. The 3 locked signers are not scored.
