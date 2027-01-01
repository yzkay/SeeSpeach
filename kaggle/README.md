# Running on Kaggle's free hours

Twelve private script notebooks, each fed by the output of the one before. Nothing from the competition data leaves Kaggle.

| Folder | Hardware | Does |
|---|---|---|
| `data` | CPU | Builds `clips.npz` from the competition files |
| `train` | 2 x T4 GPU | Compares the models on the 3 signer groups, two runs at a time |
| `recipe` | 2 x T4 GPU | Tests longer training and hidden body parts (experiments/005) |
| `seeds` | 2 x T4 GPU | A second copy of CNN + Transformer, for averaging (experiments/006) |
| `width` | 2 x T4 GPU | Is the heatmap model just too narrow? (experiments/007) |
| `hands` | 2 x T4 GPU | Body + close-up hands model, longer and with a second seed (experiments/008) |
| `curve` | 2 x T4 GPU | How much do more signers help? (experiments/009) |
| `people` | 2 x T4 GPU | Adds PopSign's new signers to training (experiments/010) |
| `final` | 2 x T4 GPU | Trains the submission model on every unlocked signer |
| `tpu` | TPU v5e-8 | 200 epochs of the heatmap model with [TorchTPU](https://torchtpu.readthedocs.io/), one run per chip |
| `export` | CPU | Converts the run(s) in `RUNS` to `submission.zip` and times it |
| `submit` | CPU, no internet | Hands `submission.zip` to the competition |

```bash
kaggle kernels push -p kaggle/data
kaggle kernels push -p kaggle/train --accelerator NvidiaTeslaT4
kaggle kernels status minhnguyen5/seespeech-train
kaggle quota
```

Each script downloads the code from GitHub at `COMMIT` (a branch or commit), so push first. A training run that hits
the time limit continues if the notebook's own earlier output is added to `kernel_sources`.

The command line gives the `tpu` notebook no TPU ([kaggle-cli issue 1294](https://github.com/Kaggle/kaggle-cli/issues/1294)):
push it, let that first version stop by itself, then choose TPU v5e-8 on the website and use Save & Run All.
