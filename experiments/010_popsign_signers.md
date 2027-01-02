# Do PopSign's new signers lift accuracy on Kaggle's unseen signers?

Written before the download and the runs. PopSign ASL v1.0 (Georgia Tech, CC BY 4.0) records the same 250 signs with 47 signers.
Matching one sign's movement (`scripts/popsign_check.py`) suggests that Kaggle's 21 signers, the 3 locked ones included, are
among those 47. Every likely match is left out, and so is anyone in doubt, which leaves 20 people
(`scripts/popsign_signers.json`). All their clips of the 250 signs are used, about 74,000, from the v2.1 single videos.

**Hypothesis:** adding them to the 12 training signers raises accuracy by at least 3 points, as the curve in 009 suggests.

- `plain_pop` and `hands_pop`: `cnn_transformer` and `two_stream_cross` with the extra signers, 60 epochs, seed 0, same 3 test
  groups (`kaggle/people/main.py`). Controls: the same models in 004.
- **Supported** if both models gain in all 3 groups and by at least 3 points on average, on clean clips.
- Extra signers only ever train. The split into locked signers and groups does not change, and a test checks that.
- Risks: a missed match would inflate a group's score, so a group whose gain is far above the others gets checked. PopSign clips
  were tracked with a newer MediaPipe than Kaggle's. Twice the clips at 60 epochs also means twice the training steps.
