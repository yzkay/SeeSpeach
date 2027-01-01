# Did the heatmap model lose because its points stream is narrower?

Written before these runs. In experiment 004 the plain model is 192 wide, while the heatmap model has two streams of 128.
The heatmap model is not smaller overall (2.0 against 1.8 million weights), but it reads the points through a narrower stream.
Known at the time, group 1 only: plain 75.4, heatmap 74.3.

**Hypothesis:** with both streams 192 wide, the heatmap model beats the plain model of the same total size.

| Arm | Width | Weights |
|---|---|---|
| `heat192` | 192 per stream | 4.1 million |
| `plain296`, the fair control | 296 | 4.0 million |
| `cnn_transformer` from 004 | 192 | 1.8 million |

- **Supported** if `heat192` beats `plain296` in all 3 groups and by at least 1 point on average, on clean clips.
- If `heat192` beats only the 192-wide plain model, the gain comes from being bigger, not from the heatmap.
- 60 epochs, other settings as in 004, seed 0 (`kaggle/width/main.py`). The 3 locked signers are not scored.
