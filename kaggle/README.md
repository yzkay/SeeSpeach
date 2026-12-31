# Running on Kaggle's free hours

Five private script notebooks, each fed by the output of the one before. Nothing from the competition data leaves Kaggle.

| Folder | Hardware | Does |
|---|---|---|
| `data` | CPU | Builds `clips.npz` from the competition files |
| `train` | 2 x T4 GPU | Trains the runs listed in `JOBS`, two at a time |
| `tpu` | TPU v5e-8 | The same with [TorchTPU](https://torchtpu.readthedocs.io/), one run per chip |
| `export` | CPU | Converts the run(s) in `RUNS` to `submission.zip` and times it |
| `submit` | CPU, no internet | Hands `submission.zip` to the competition |

```bash
kaggle kernels push -p kaggle/data
kaggle kernels push -p kaggle/train --accelerator NvidiaTeslaT4
kaggle kernels push -p kaggle/tpu --accelerator TpuV5E8
kaggle kernels status minhnguyen5/seespeech-train
kaggle quota
```

Each script downloads the code from GitHub at `COMMIT` (a branch or commit), so push first. A training run that hits
the time limit continues if the notebook's own earlier output is added to `kernel_sources`.
