"""What is different about the signers the model reads badly? One line per unlocked signer.

    python scripts/signer_stats.py --data data/clips.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seespeech.data import signer_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    a = p.parse_args()
    d = np.load(a.data)
    points, ok, start, length, signers = (d[k] for k in ("points", "hand_ok", "start", "length", "signer"))
    locked = set(signer_split(signers)["locked"])
    print("| Signer | Clips | Median frames | % frames with a hand | Median frames with a hand | % clips mostly left hand | "
          "Hand size (shoulder widths) | Hand speed | % clips without body |\n|" + "---|" * 9)
    for s in sorted(set(signers) - locked):
        hand, used, left, size, speed, body = [], [], [], [], [], []
        for i in np.flatnonzero(signers == s):
            k = slice(start[i], start[i] + length[i])
            o, q = ok[k], points[k]
            hand.append(o.any(1).mean())
            used.append(o.any(1).sum())
            body.append(not (q[:, 74:76] != 0).any())
            if o.any():
                h = int(o[:, 0].sum() <= o[:, 1].sum())  # the hand seen most
                left.append(h == 0)
                w = q[:, 21 * h:21 * h + 21][o[:, h]]
                size.append(np.median(np.linalg.norm(w[:, 9] - w[:, 0], axis=-1)))
                step = np.linalg.norm(np.diff(q[:, 21 * h], axis=0), axis=-1)[o[1:, h] & o[:-1, h]]
                if len(step):
                    speed.append(np.median(step))
        print(f"| {s} | {len(hand)} | {np.median(length[signers == s]):.0f} | {100 * np.mean(hand):.0f} | {np.median(used):.0f} | "
              f"{100 * np.mean(left):.0f} | {np.median(size):.2f} | {np.median(speed):.3f} | {100 * np.mean(body):.0f} |")


if __name__ == "__main__":
    main()
