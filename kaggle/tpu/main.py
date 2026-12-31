import os
import queue
import shutil
import subprocess
import sys
import threading
import time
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

# The 8 TPU chips each train one run. TorchTPU needs PyTorch 2.11 to 2.15, so it gets its own environment.
COMMON = "--max-len 64 --batch 256 --lr 2e-3 --epochs 60"
JOBS = {f"{m}_f{k}": f"--model {m} --fold {k}" for m in ("heatmap_concat", "cnn_transformer") for k in (0, 1, 2)}
JOBS |= {f"{m}_f0": f"--model {m} --fold 0" for m in ("heatmap_cross", "two_stream_cross")}
HOURS = 8.4  # Kaggle stops a TPU notebook at 9; every epoch is saved
start, out = time.time(), Path("/kaggle/working/runs")
data = find("clips.npz")
for old in Path("/kaggle/input").rglob("last.pt"):  # continue earlier runs
    if old.parent.name in JOBS:
        shutil.copytree(old.parent, out / old.parent.name, dirs_exist_ok=True)

print(sys.version, os.cpu_count(), "CPUs", {k: v for k, v in os.environ.items() if "TPU" in k or "PJRT" in k}, flush=True)
sh(sys.executable, "-m", "pip", "install", "-q", "uv")
sh("uv", "venv", "-q", "--python", "3.12", "/tmp/env")
PY = "/tmp/env/bin/python"
sh("uv", "pip", "install", "-q", "--python", PY, "torch==2.15.0", "--index-url", "https://download.pytorch.org/whl/cpu")
sh("uv", "pip", "install", "-q", "--python", PY, "torch_tpu==0.3.0", "numpy")


def one_chip(i, full):
    """Environment that shows a process only chip i."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TPU_", "PJRT_", "CLOUD_TPU", "XRT_"))}
    env |= {"TPU_VISIBLE_DEVICES": str(i), "TORCH_TPU_DEFER_AND_FUSE": "1", "PYTHONUNBUFFERED": "1"}
    if full:
        env |= {"TPU_CHIPS_PER_PROCESS_BOUNDS": "1,1,1", "TPU_PROCESS_BOUNDS": "1,1,1", "CLOUD_TPU_TASK_ID": "0",
                "TPU_PROCESS_PORT": str(8476 + i), "TPU_PROCESS_ADDRESSES": f"localhost:{8476 + i}"}
    return env


TEST = "import torch; x = torch.ones(64, 64, device='tpu'); print('sum', (x @ x).sum().item(), torch.accelerator.device_count())"


def working_chips(full):
    """Every chip at the same time, as in training."""
    procs = [subprocess.Popen([PY, "-c", TEST], env=one_chip(i, full), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for i in range(8)]
    good = []
    for i, p in enumerate(procs):
        try:
            text = p.communicate(timeout=240)[0]
        except subprocess.TimeoutExpired:
            p.kill()
            text = "timed out\n" + p.communicate()[0]
        if p.returncode == 0 and "sum 262144.0" in text:
            good.append(i)
        else:
            print(f"chip {i}, full={full}:", text[-1500:], flush=True)
    return good


chips, full = working_chips(True), True
if len(chips) < 8:
    other = working_chips(False)
    if len(other) > len(chips):
        chips, full = other, False
print("working chips:", chips, "full settings:", full, flush=True)
if not chips:
    raise SystemExit("no TPU chip could be used")

todo = queue.Queue()
for job in JOBS.items():
    todo.put(job)
threads = str(max(1, os.cpu_count() // len(chips)))


def worker(chip):
    while time.time() - start < HOURS * 3600:
        try:
            name, options = todo.get_nowait()
        except queue.Empty:
            return
        (out / name).mkdir(parents=True, exist_ok=True)
        with open(out / name / "out.txt", "a") as log:
            try:
                for module, extra in (("train", ["--out", out / name, "--device", "tpu", *COMMON.split(), *options.split()]),
                                      ("evaluate", ["--run", out / name, "--device", "cpu"])):
                    left = max(60, HOURS * 3600 - (time.time() - start))
                    subprocess.run([PY, "-m", f"seespeech.{module}", "--data", data, "--threads", threads, *extra], cwd=CODE,
                                   env=one_chip(chip, full), check=True, timeout=left, stdout=log, stderr=subprocess.STDOUT)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                print(f"{name}: {type(e).__name__}", flush=True)
        print(f"--- {name}\n" + "\n".join((out / name / "out.txt").read_text().splitlines()[-25:]), flush=True)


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
workers = [threading.Thread(target=worker, args=(c,)) for c in chips]
[t.start() for t in workers]
[t.join() for t in workers]
print(f"{(time.time() - start) / 3600:.2f} hours", flush=True)
