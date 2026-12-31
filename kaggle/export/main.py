import subprocess
import sys
from pathlib import Path

COMMIT = "main"
CODE = Path("/tmp/SeeSpeach")


def sh(*cmd, **k):
    print("$", *cmd, flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **k)


def find(name):
    """Kaggle has changed where it mounts inputs, so look for the file."""
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        raise SystemExit(f"no {name} under /kaggle/input")
    return hits[0]


sh("git", "clone", "-q", "https://github.com/yzkay/SeeSpeach", CODE)
sh("git", "checkout", "-q", COMMIT, cwd=CODE)
import time
import zipfile

import numpy as np

RUNS = ["final"]
runs = [find(f"{r}/last.pt").parent for r in RUNS]
sh(sys.executable, "-m", "seespeech.export_tflite", "--out", "/kaggle/working/submission.zip", "--run", *runs, cwd=CODE)

import tensorflow as tf

model = zipfile.ZipFile("/kaggle/working/submission.zip").read("model.tflite")
run = tf.lite.Interpreter(model_content=model, num_threads=1).get_signature_runner("serving_default")
for frames in (1, 22, 64, 140, 300):
    x = np.random.rand(frames, 543, 3).astype(np.float32)
    y = run(inputs=x)["outputs"]
    t = time.time()
    for _ in range(10):
        run(inputs=x)
    print(f"{frames} frames: {100 * (time.time() - t):.0f} ms, {y.shape}, sums to {y.sum():.3f}")
