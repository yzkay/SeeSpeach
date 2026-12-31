# Does longer training or hiding parts of the body help with new signers?

Written before the runs. Known at the time: points + heatmap, 60 epochs, gets 74.3 on group 1 and 69.4 on group 2, while the
submission model reached 95 on its own training clips. So the models memorise, and new signers are the limit.

**Hypothesis:** hiding a finger, a body part and a stretch of time in the noisy copy raises accuracy on new signers,
and 180 epochs help only together with it.

- Control: `cnn_transformer`, 60 epochs, from experiment 004. It trains twice as fast as the heatmap model.
- Arms: `hide` (60 epochs), `long` (180), `long_hide` (180). All 3 signer groups, seed 0 (`kaggle/recipe/main.py`).
- An arm is **supported** if it beats the control in all 3 groups and by at least 1 point on average, on clean clips.
- The best supported arm is then used for the heatmap model. That it carries over is an assumption until that run is scored.
- The 3 locked signers are not scored. One seed.
