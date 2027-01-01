"""How well would a demo with only N signs work, and which signs should it use? Reads the answers saved by combine.py.

    python scripts/demo_signs.py --data data/clips.npz --runs runs/kaggle004 --mix cnn_transformer+two_stream_cross --n 20

For an honest number the signs are picked on two signer groups and scored on the third, in turn.
The list for the demo itself is then picked on all three groups. The 3 locked signers are never used.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seespeech.data import Clips, split_indices


def choose(right, y, signer, n, names, guess):
    """The n signs with the best worst signer, never two that were mixed up with each other more than 1% of the time."""
    rows = []
    for i in range(len(names)):
        per = [right[m].float().mean().item() for s in set(signer) if (m := (y == i) & torch.as_tensor(signer == s)).sum() >= 5]
        if per:
            rows.append((min(per), right[y == i].float().mean().item(), i))
    picked = []
    for _, _, i in sorted(rows, reverse=True):
        mixed = any(((y == a) & (guess == b)).sum() > 0.01 * (y == a).sum() for j in picked for a, b in ((i, j), (j, i)))
        if not mixed:
            picked.append(i)
        if len(picked) == n:
            break
    return picked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--mix", required=True)
    p.add_argument("--n", type=int, nargs="+", default=[20])
    a = p.parse_args()
    clips = Clips(a.data)
    find = lambda name: next(r / name for r in a.runs if (r / name / "val_probs.pt").exists())
    groups = []
    for k in range(3):
        idx = split_indices(clips.signer, k)[1]
        probs = [torch.load(find(f"{m}_f{k}") / "val_probs.pt", weights_only=True) for m in a.mix.split("+")]
        groups.append((sum(x[0].float() for x in probs), sum(x[1].float() for x in probs), clips.label[idx], clips.signer[idx]))
    everyone = lambda ks: (torch.cat([groups[k][0] for k in ks]).argmax(1), torch.cat([groups[k][2] for k in ks]),
                           [s for k in ks for s in groups[k][3]])
    import numpy as np
    for n in a.n:
        print(f"## {n} signs\n")
        for k in range(3):
            guess, y, signer = everyone([j for j in range(3) if j != k])
            signs = torch.tensor(choose(guess == y, y, np.array(signer), n, clips.names, guess))
            clean, rough, y, signer = groups[k]
            on = torch.isin(y, signs)
            score = [100 * (signs[x[on][:, signs].argmax(1)] == y[on]).float().mean().item() for x in (clean, rough)]
            ok = signs[clean[on][:, signs].argmax(1)] == y[on]
            per = {s: 100 * ok[torch.as_tensor(signer[on.numpy()] == s)].float().mean().item() for s in set(signer[on.numpy()])}
            print(f"- Group {k + 1}: {score[0]:.1f}% clean, {score[1]:.1f}% messy, {int(on.sum())} clips; worst signer "
                  f"{min(per, key=per.get)} {min(per.values()):.1f}%")
        guess, y, signer = everyone(range(3))
        print("\nFor the demo: " + ", ".join(clips.names[i] for i in choose(guess == y, y, np.array(signer), n, clips.names, guess)) + "\n")


if __name__ == "__main__":
    main()
