# How much would more signers help?

Written before these runs. Known at the time: 12 training signers give 72.5 with the plain model; longer training, hiding and
averaging each add less than 2 points.

**Hypothesis:** the number of signers is the main limit, so accuracy on new signers is still climbing at 12.

- `signers6` and `signers9`: the plain CNN + Transformer on 6 and 9 of the 12 training signers, same test groups as before,
  with more epochs so that all sizes take about the same number of training steps (`kaggle/curve/main.py`).
- **Supported** if going from 9 to 12 signers adds at least 1.5 points on average and helps in all 3 groups.
  Then more signers, such as PopSign's, are worth the effort. If the curve is flat, they are not.
- One seed and one choice of signers per size, so a single group can mislead.
