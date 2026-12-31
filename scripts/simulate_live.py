"""Measure the live program without a camera: unseen signers' clips played one after another, with rests between.

    python scripts/simulate_live.py --data data/clips.npz --run runs/final --window 32
A sign counts as right if it is the only thing shown for its clip.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seespeech.data import Clips, split_indices
from seespeech.evaluate import load_model
from seespeech.live import LiveRecognizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--clips", type=int, default=100)
    p.add_argument("--window", type=int, default=32)
    p.add_argument("--min-conf", type=float, default=0.6)
    p.add_argument("--rest", type=float, default=1.0, help="seconds with the hands down between signs")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    clips = Clips(a.data)
    model, state = load_model(a.run)
    val = split_indices(clips.signer, state["config"]["fold"])[1]  # never the locked signers
    val = np.random.default_rng(a.seed).permutation(val)[:a.clips]
    r = LiveRecognizer(model, clips.names, max_len=state["config"]["max_len"], window=a.window, min_conf=a.min_conf)
    t, right, wrong, silent, extra, delay = 0.0, 0, 0, 0, 0, []
    for i in val:
        s, n = int(clips.start[i]), int(clips.length[i])
        points = clips.points[s:s + n].numpy().copy()
        points[points == 0] = np.nan
        rest = np.repeat(points[-1:], int(a.rest * 30), 0)
        rest[:, :42] = np.nan
        end, shown = t + n / 30, []
        for frame in np.concatenate([points, rest]):
            sign = r.add(t, frame)
            if sign:
                shown.append(sign)
                last = t
            t += 1 / 30
        want = clips.names[int(clips.label[i])]
        if not shown:
            silent += 1
        elif shown == [want]:
            right += 1
            delay.append(last - end)
        elif want in shown:
            extra += 1
        else:
            wrong += 1
    n = len(val)
    print(f"{n} signs, window {a.window} frames: exactly right {100 * right / n:.0f}%, right plus extra signs "
          f"{100 * extra / n:.0f}%, wrong {100 * wrong / n:.0f}%, nothing shown {100 * silent / n:.0f}%")
    if delay:
        print(f"shown {np.median(delay):+.1f} s after the sign ended (median; minus means before)")


if __name__ == "__main__":
    main()
