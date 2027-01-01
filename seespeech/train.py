"""Train one model on one signer fold.

    python -m seespeech.train --data data/clips.npz --model cnn_transformer --fold 0 --out runs/ct_f0

Saves a checkpoint and the validation score after every epoch. Run the same command again to resume.
The 3 locked signers are never touched here; see seespeech/evaluate.py.
"""
import argparse
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .augment import damage, hide, vary
from .clean import features
from .data import EXTRA, Clips, split_indices, write_split
from .models import MODELS, build


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--more", help="cache of extra training-only clips, from PopSign")
    p.add_argument("--out", required=True)
    p.add_argument("--model", choices=sorted(MODELS), default="cnn_transformer")
    p.add_argument("--fold", choices=["0", "1", "2", "all"], default="0", help='"all" = final model on every unlocked signer')
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--agree", type=float, default=0.5, help="weight of the clean/noisy agreement loss")
    p.add_argument("--noise", type=int, choices=[0, 1], default=1, help="0 = no jitter, lost hands or skipped frames in training")
    p.add_argument("--hide", type=float, default=0.0, help="chance of hiding a finger, a body part and a stretch of time in the noisy copy")
    p.add_argument("--smooth", type=float, default=0.1)
    p.add_argument("--drop", type=float, default=0.2)
    p.add_argument("--head-drop", type=float, default=0.5)
    p.add_argument("--max-len", type=int, default=140)
    p.add_argument("--dim", type=int, help="override the model's width")
    p.add_argument("--stages", type=int, help="override the number of encoder stages")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--signers", type=int, help="train on only this many of the training signers")
    p.add_argument("--limit", type=int, help="use only this many training clips (small test)")
    p.add_argument("--stop-after", type=int, help="stop after this many epochs in total (to test resuming)")
    p.add_argument("--mirror", help="second folder, on another disk or a mounted drive, that gets every checkpoint")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action="store_true", help="half precision on CPU too (it is always on for a GPU)")
    p.add_argument("--threads", type=int, help="CPU threads")
    p.add_argument("--fixed", action="store_true", help="always pad to max-len and prepare batches on the CPU (always on for a TPU)")
    p.add_argument("--compile", action="store_true", help="torch.compile the model (always on for a TPU)")
    return p.parse_args(argv)


def model_options(a):
    o = {"head_drop": a.head_drop, "drop": a.drop}
    if a.dim:
        o["dim"] = a.dim
    if a.stages:
        o["stages"] = a.stages
    return o


def loss_fn(clean, noisy, y, smooth, agree):
    ce = (F.cross_entropy(clean, y, label_smoothing=smooth) + F.cross_entropy(noisy, y, label_smoothing=smooth)) / 2
    kl = F.kl_div(noisy.log_softmax(-1), clean.log_softmax(-1), log_target=True, reduction="batchmean")
    return ce + agree * kl


def ahead(make, n, wait=3):
    """make(0) ... make(n - 1) in order, prepared by one background thread while the TPU works."""
    with ThreadPoolExecutor(1) as pool:
        jobs = [pool.submit(make, i) for i in range(min(wait, n))]
        for i in range(n):
            if i + wait < n:
                jobs.append(pool.submit(make, i + wait))
            yield jobs[i].result()
            jobs[i] = None


def to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
    return type(x)(to_cpu(v) for v in x) if isinstance(x, (list, tuple)) else x


@torch.no_grad()
def predict(model, clips, idx, max_len, device, batch=128, change=None, fixed=False):
    """Logits for clips idx, in order. change: optional (points, hand_ok, mask) -> (points, hand_ok) damage.
    fixed: every batch has the same shape, and features are made on the CPU."""
    model.eval()
    prep = "cpu" if fixed else device
    order = clips.length[torch.as_tensor(idx)].argsort(stable=True)  # similar lengths together: less padding
    out = [None] * len(idx)
    for part in order.split(batch):
        full = torch.cat([part, part[:1].expand(batch - len(part))]) if fixed else part
        points, ok, mask, _ = clips.batch(torch.as_tensor(idx)[full], max_len, prep, fixed)
        if change:
            points, ok = change(points, ok, mask)
        logits = model(features(points, ok, mask).to(device), mask.to(device)).float().cpu()
        for i, row in zip(part.tolist(), logits):
            out[i] = row
    return torch.stack(out)


def save(path, state, mirror):
    tmp = path.with_suffix(".tmp")
    torch.save(to_cpu(state), tmp)
    os.replace(tmp, path)  # a crash mid-write can't destroy the previous checkpoint
    if mirror:
        dest = Path(mirror) / path.parent.name
        dest.mkdir(parents=True, exist_ok=True)
        for f in path.parent.iterdir():
            if f.is_file() and f.suffix != ".tmp":
                shutil.copy2(f, dest / (f.name + ".part"))
                os.replace(dest / (f.name + ".part"), dest / f.name)


def main(argv=None):
    a = parse(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    tpu = a.device.startswith("tpu")
    fixed = a.fixed or tpu
    prep = "cpu" if fixed else a.device  # where batches are cut, changed and turned into features
    if tpu:  # short clips would be padded to 128 frames by the TPU's flash attention
        torch.backends.cuda.enable_flash_sdp(False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = Clips(a.data, prep if prep.startswith("cuda") else "cpu", a.more)
    train, val = split_indices(clips.signer, a.fold)
    if a.signers:
        people = np.unique(clips.signer[train].astype(str))
        people = np.random.default_rng(a.seed).permutation(people)[:a.signers]
        train = train[np.isin(clips.signer[train].astype(str), people)]
    if a.limit:
        g = torch.Generator().manual_seed(a.seed)
        train = train[torch.randperm(len(train), generator=g)[:a.limit].numpy()]
    write_split(out / "split.json", clips.signer)

    torch.manual_seed(a.seed)
    model = build(a.model, len(clips.names), fixed_shapes=fixed, **model_options(a)).to(a.device)
    if a.compile or tpu:
        model.compile(fullgraph=True, dynamic=False)
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    # On a TPU, numbers that change every step must be tensors or each step would be compiled again.
    rates = [torch.tensor(a.lr, device=a.device) if tpu else a.lr for _ in range(2)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay, "lr": rates[0]},
                             {"params": plain, "weight_decay": 0.0, "lr": rates[1]}], lr=a.lr, capturable=tpu)
    steps = max(1, len(train) // a.batch)
    warm = max(1, min(5, a.epochs // 5 + 1) * steps)
    total = a.epochs * steps

    def set_rate(step):
        lr = a.lr * ((step + 1) / warm if step < warm else
                     0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
        for g, rate in zip(opt.param_groups, rates):
            if tpu:
                rate.copy_(torch.tensor(lr))
            g["lr"] = rate if tpu else lr

    amp = a.amp or a.device.startswith("cuda")  # not on a TPU: it multiplies in bfloat16 by itself
    # Older GPUs such as Kaggle's T4 have no real bfloat16, so they use float16 with loss scaling.
    half = a.device.startswith("cuda") and not torch.cuda.is_bf16_supported(including_emulation=False)
    kind = torch.float16 if half else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=half)

    ckpt, first = out / "last.pt", 0
    config = {k: v for k, v in vars(a).items() if k not in ("out", "mirror", "device", "threads", "stop_after", "data", "more", "fixed", "compile")}
    config["extra_clips"] = int(np.char.startswith(clips.signer.astype(str), EXTRA).sum())
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu" if tpu else a.device, weights_only=True)
        changed = {k for k in config if state["config"].get(k, 0 if k in ("hide", "extra_clips") else None) != config[k]}
        if changed:
            raise SystemExit(f"{ckpt} was made with different settings: {sorted(changed)}. Use a new --out.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        first = state["epoch"] + 1
        print(f"resuming after epoch {first}")
    print(f"{a.model} fold {a.fold}: {sum(p.numel() for p in model.parameters()):,} weights, "
          f"{len(train)} train / {len(val)} val clips, {a.device}", flush=True)

    last = min(a.epochs, a.stop_after or a.epochs)
    for epoch in range(first, last):
        t0 = time.time()
        torch.manual_seed(a.seed * 100_003 + epoch)  # same epoch, same randomness, resumed or not
        model.train()
        order = torch.randperm(len(train))
        seen = right = 0
        run = torch.zeros((), device=a.device)

        def make(i):
            idx = train[order[i * a.batch:(i + 1) * a.batch].numpy()]
            points, ok, mask, y = clips.batch(idx, a.max_len, prep, fixed)
            points, ok, mask = vary(points, ok, mask, a.max_len, fixed)
            noisy, noisy_ok = damage(points, ok, mask) if a.noise else (points, ok)
            if a.hide:
                noisy, noisy_ok = hide(noisy, noisy_ok, mask, a.hide)
            return torch.cat([features(points, ok, mask), features(noisy, noisy_ok, mask)]), torch.cat([mask, mask]), y

        for i, made in enumerate(ahead(make, steps) if tpu else map(make, range(steps))):
            x, mask, y = [z.to(a.device) for z in made]
            set_rate(epoch * steps + i)
            with torch.autocast(a.device.split(":")[0], kind, enabled=amp):
                logits = model(x, mask)
            clean, dirty = logits.float().chunk(2)
            loss = loss_fn(clean, dirty, y, a.smooth, a.agree)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run += loss.detach()
            right += (clean.argmax(1) == y).sum()
            seen += len(y)
            if tpu and i % 25 == 24:  # don't let the queue of unfinished steps grow
                run.item()
        row = {"epoch": epoch + 1, "loss": round((run / steps).item(), 4), "train_acc": round(100 * float(right) / max(1, seen), 2)}
        if len(val):
            logits = predict(model, clips, val, a.max_len, a.device, fixed=fixed)
            row["val_acc"] = round(100 * (logits.argmax(1) == clips.label[val]).float().mean().item(), 2)
        row["sec"] = round(time.time() - t0, 1)
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(row, flush=True)
        save(ckpt, {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "config": config, "names": clips.names, "log": row}, a.mirror)
    return out


if __name__ == "__main__":
    main()
