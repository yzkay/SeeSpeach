# Results of 004

% right on clean clips of signers the model never trained on. 60 epochs, one seed.

| Model | Group 1 | Group 2 | Group 3 | Mean | Top 5 | Messy |
|---|---|---|---|---|---|---|
| two_stream_cross (body + close-up hands) | 76.7 | 71.2 | 72.0 | **73.3** | 89.7 | 63.6 |
| cnn_transformer | 75.4 | 70.8 | 71.1 | 72.5 | 89.6 | 62.7 |
| heatmap_cross | 74.4 | 69.5 | 70.2 | 71.4 | 88.9 | 61.5 |
| heatmap_concat | 74.3 | 69.4 | 69.9 | 71.2 | 89.0 | 61.6 |
| old_cnn | 69.3 | 65.0 | 64.7 | 66.3 | 86.2 | 58.2 |

**Verdict: the heatmap part is contradicted.** Points + heatmap lost to CNN + Transformer in all 3 groups, the opposite of the
practice data. Both beat the old CNN, as expected.

- Cross-attention won all 3 groups for the heatmap model, but by only 0.2 on average. The hands model has no joined version
  in this experiment, so its gain can't be credited to cross-attention.
- The winner leads by 0.8 from one seed. Experiment 008 repeats it.
