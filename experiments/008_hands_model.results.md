# Results of 008

% right on clean clips of signers the model never trained on. Body + close-up hands model (`two_stream_cross`).

| Arm | Group 1 | Group 2 | Group 3 | Mean | Messy |
|---|---|---|---|---|---|
| Plain model, seed 1 (control, from 006) | 75.8 | 71.0 | 70.6 | 72.5 | 62.7 |
| Hands model, seed 1 | 76.7 | 71.8 | 71.8 | 73.4 | 63.6 |
| Hands model, seed 0 (control, from 004) | 76.7 | 71.2 | 72.0 | 73.3 | 63.6 |
| Hands model, hiding + 180 epochs | 77.8 | 72.3 | 72.0 | **74.0** | 64.1 |

**Verdict, second seed: the lead holds.** The hands model beats the plain one in all 3 groups, by 1.0 points on average, about as with
seed 0.

**Verdict, longer training: not supported.** It won all 3 groups, but group 3 by only 0.05 points, and the mean gain of 0.8
missed the 1-point pass mark. It also takes 3 times as long. As in 005, the gain is small.
