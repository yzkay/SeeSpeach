# Results of 005

% right on clean clips of signers the model never trained on. Plain CNN + Transformer, one seed.

| Arm | Group 1 | Group 2 | Group 3 | Mean | Gain | Messy |
|---|---|---|---|---|---|---|
| 60 epochs (control, from 004) | 75.4 | 70.8 | 71.1 | 72.5 | | 62.7 |
| Hiding, 60 epochs | 75.6 | 70.5 | 69.9 | 72.0 | -0.5 | 61.6 |
| 180 epochs | 76.1 | 71.3 | 71.4 | 72.9 | +0.5 | 63.6 |
| Hiding, 180 epochs | 76.5 | 72.1 | 71.3 | **73.3** | +0.8 | 63.3 |

**Verdict: not supported.** Both 180-epoch arms won all 3 groups but missed the 1-point pass mark. Two seeds of the control
differ by 0.2 to 0.5 per group (006), so a gain this small is real at best and never large.
