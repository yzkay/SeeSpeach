# Results of 006

| Averaged | Group 1 | Group 2 | Group 3 | Mean | Messy |
|---|---|---|---|---|---|
| cnn_transformer | 75.4 | 70.8 | 71.1 | 72.4 | 62.7 |
| cnn_transformer, seed 1 | 75.8 | 71.0 | 70.6 | 72.5 | 62.8 |
| two plain models (control) | 76.3 | 71.8 | 71.6 | **73.3** | 63.8 |
| plain + heatmap | 76.2 | 71.4 | 71.5 | 73.0 | 63.7 |
| plain + body-and-hands, not planned beforehand | 77.3 | 72.4 | 72.6 | 74.1 | 64.8 |

**Verdict: contradicted.** The heatmap model adds no more than a second copy of the plain model.
