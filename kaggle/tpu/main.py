import json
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
EPOCHS = 200
COMMON = f"--model heatmap_concat --max-len 64 --batch 256 --lr 2e-3 --epochs {EPOCHS}"
JOBS = {"full200": "--fold all", "full200_hide": "--fold all --hide 0.5"}  # every unlocked signer
for k in (0, 1, 2):  # the same two settings, scored on signers they never saw
    JOBS |= {f"long200_f{k}": f"--fold {k}", f"long200_hide_f{k}": f"--fold {k} --hide 0.5"}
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


running, stop = {}, threading.Event()


def run(name, cmd, env, log):
    if stop.is_set():
        raise subprocess.CalledProcessError(1, "stopped")
    p = running[name] = subprocess.Popen([str(c) for c in cmd], cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        code = p.wait(timeout=max(60, HOURS * 3600 - (time.time() - start)))
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        raise
    if code:
        raise subprocess.CalledProcessError(code, name)


def worker(chip):
    while time.time() - start < HOURS * 3600 and not stop.is_set():
        try:
            name, options = todo.get_nowait()
        except queue.Empty:
            return
        (out / name).mkdir(parents=True, exist_ok=True)
        base, env = ["--data", data, "--threads", threads], one_chip(chip, full)
        with open(out / name / "out.txt", "a") as log:
            try:
                run(name, [PY, "-m", "seespeech.train", *base, "--out", out / name, "--device", "tpu", *COMMON.split(), *options.split()], env, log)
                if "--fold all" not in options:
                    run(name, [PY, "-m", "seespeech.evaluate", *base, "--run", out / name, "--device", "cpu"], env, log)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                print(f"{name}: {type(e).__name__}", flush=True)
        print(f"--- {name}\n" + "\n".join((out / name / "out.txt").read_text().splitlines()[-25:]), flush=True)


def check_speed(name, lines):
    """Give the hours back if the runs can't finish in two sessions. The first epoch also compiles, so skip it."""
    seconds = [json.loads(x)["sec"] for x in lines[1:3]]
    hours = min(seconds) * EPOCHS / 3600
    print(f"{name}: about {hours:.1f} hours for {EPOCHS} epochs", flush=True)
    if hours > 2 * HOURS:
        print("too slow, stopping everything", flush=True)
        stop.set()
        for p in list(running.values()):
            p.kill()


def no_first_epoch():
    """Nothing after 40 minutes means compiling hangs or the chip is far too slow."""
    if time.time() - start > 2400 and not any(out.glob("*/log.jsonl")):
        print("no epoch after 40 minutes, stopping everything", flush=True)
        stop.set()
        for p in list(running.values()):
            p.kill()


def report():
    """Print each finished epoch, so the notebook log shows how it goes."""
    shown = {}
    while True:
        time.sleep(20)
        no_first_epoch()
        for f in sorted(out.glob("*/log.jsonl")):
            lines = f.read_text().splitlines()
            for line in lines[shown.get(f, 0):]:
                print(f.parent.name, line, flush=True)
            if shown.get(f, 0) < 3 <= len(lines):
                check_speed(f.parent.name, lines)
            shown[f] = len(lines)


threading.Thread(target=report, daemon=True).start()
workers = [threading.Thread(target=worker, args=(c,)) for c in chips]
[t.start() for t in workers]
[t.join() for t in workers]
print(f"{(time.time() - start) / 3600:.2f} hours", flush=True)
