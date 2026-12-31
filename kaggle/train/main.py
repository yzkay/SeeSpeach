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
import queue
import shutil
import threading
import time

import torch

COMMON = "--max-len 64 --batch 256 --lr 2e-3 --epochs 60"
JOBS = {f"{m}_f{k}": f"--model {m} --fold {k}"  # experiments/004. Taken from the top by whichever GPU is free.
        for m in ("heatmap_concat", "cnn_transformer", "old_cnn", "heatmap_cross", "two_stream_cross") for k in (0, 1, 2)}
HOURS = 11.3  # Kaggle stops a notebook at 12; every epoch is saved
start, out = time.time(), Path("/kaggle/working/runs")
data = find("clips.npz")
for old in Path("/kaggle/input").rglob("last.pt"):  # continue earlier runs
    if old.parent.name in JOBS:
        shutil.copytree(old.parent, out / old.parent.name, dirs_exist_ok=True)
todo = queue.Queue()
for job in JOBS.items():
    todo.put(job)


def worker(gpu):
    while time.time() - start < HOURS * 3600:
        try:
            name, options = todo.get_nowait()
        except queue.Empty:
            return
        (out / name).mkdir(parents=True, exist_ok=True)
        left = HOURS * 3600 - (time.time() - start)
        with open(out / name / "out.txt", "a") as log:
            try:
                for module, extra in (("train", ["--out", out / name, *COMMON.split(), *options.split()]),
                                      ("evaluate", ["--run", out / name])):
                    if module == "evaluate" and "--fold all" in options:
                        continue  # trained on every unlocked signer, so nobody is left to score
                    subprocess.run([sys.executable, "-m", f"seespeech.{module}", "--data", data, "--device", f"cuda:{gpu}",
                                    *extra], cwd=CODE, check=True, timeout=left, stdout=log, stderr=subprocess.STDOUT)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                print(f"{name}: {type(e).__name__}", flush=True)
        print(f"--- {name}\n" + "\n".join((out / name / "out.txt").read_text().splitlines()[-8:]), flush=True)


def report():
    """Print each finished epoch, so the notebook log shows how it goes."""
    shown = {}
    while True:
        time.sleep(20)
        for f in sorted(out.glob("*/log.jsonl")):
            lines = f.read_text().splitlines()
            for line in lines[shown.get(f, 0):]:
                print(f.parent.name, line, flush=True)
            shown[f] = len(lines)


threading.Thread(target=report, daemon=True).start()
threads = [threading.Thread(target=worker, args=(g,)) for g in range(torch.cuda.device_count())]
[t.start() for t in threads]
[t.join() for t in threads]
print(f"{(time.time() - start) / 3600:.2f} hours", flush=True)
