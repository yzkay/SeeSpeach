"""Average the answers of several runs, and show which signers and signs go wrong. Never uses the 3 locked signers.

    python scripts/combine.py --data data/clips.npz --runs runs/kaggle004 \\
        --mix heatmap_concat --mix cnn_transformer --mix cnn_transformer+heatmap_concat --mix cnn_transformer+plain_s1

Each name stands for its three runs, NAME_f0 to NAME_f2. Probabilities are averaged with equal weights, so nothing is
tuned on the signers being scored. Details go to the last --mix.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seespeech.augment import flip
from seespeech.data import Clips, split_indices
from seespeech.evaluate import load_model, messy
from seespeech.train import predict


def mirrored(points, ok, mask):
    return flip(points, ok, torch.ones(len(points), dtype=torch.bool, device=points.device))


def answers(run, clips, device, mirror=False):
    """(clean, messy) probabilities for the signers this run never saw. Kept next to the run.
    mirror: the same clips mirrored, clean only."""
    saved = run / ("val_probs_mirror.pt" if mirror else "val_probs.pt")
    if saved.exists() and saved.stat().st_mtime > (run / "last.pt").stat().st_mtime:
        return torch.load(saved, weights_only=True)
    model, state = load_model(run, device)
    c = state["config"]
    if c["fold"] not in ("0", "1", "2"):
        raise SystemExit(f"{run} trained on every unlocked signer, so there is nobody to score")
    idx, out = split_indices(clips.signer, c["fold"])[1], []
    for change in (mirrored,) if mirror else (None, messy):
        torch.manual_seed(99)  # every run sees the same messy clips
        out.append(predict(model, clips, idx, c["max_len"], device, change=change).softmax(-1).half())
    torch.save(out, saved)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="folders that hold the runs")
    p.add_argument("--mix", action="append", required=True)
    p.add_argument("--mirror", action="store_true", help="also show each mix when it reads every clip and its mirror image")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    clips = Clips(a.data)
    find = lambda name: next(r / name for r in a.runs if (r / name / "last.pt").exists())
    val = [split_indices(clips.signer, k)[1] for k in range(3)]
    print("| Averaged | Group 1 | Group 2 | Group 3 | Mean | Messy |\n|---|---|---|---|---|---|")
    table = {}
    for mix in a.mix:
        clean, rough, guess = [], [], []
        for k in range(3):
            probs = [answers(find(f"{m}_f{k}"), clips, a.device) for m in mix.split("+")]
            y = clips.label[val[k]]
            ok = [sum(x[j].float() for x in probs).argmax(1) for j in (0, 1)]
            clean.append(100 * (ok[0] == y).float().mean().item())
            rough.append(100 * (ok[1] == y).float().mean().item())
            guess.append(ok[0])
        table[mix] = clean
        print(f"| {mix} | " + " | ".join(f"{x:.1f}" for x in clean) + f" | {sum(clean) / 3:.1f} | {sum(rough) / 3:.1f} |")
    for mix in a.mix if a.mirror else []:
        row = []
        for k in range(3):
            runs = [find(f"{m}_f{k}") for m in mix.split("+")]
            total = sum(answers(r, clips, a.device)[0].float() + answers(r, clips, a.device, True)[0].float() for r in runs)
            row.append(100 * (total.argmax(1) == clips.label[val[k]]).float().mean().item())
        print(f"| {mix}, both ways round | " + " | ".join(f"{x:.1f}" for x in row) + f" | {sum(row) / 3:.1f} | |")
    guess, idx = torch.cat(guess), torch.cat([torch.as_tensor(v) for v in val])
    y, right = clips.label[idx], guess == clips.label[idx]
    signer = clips.signer[idx.numpy()]
    print(f"\n## {a.mix[-1]}: signers, worst first\n")
    rows = [(100 * right[torch.as_tensor(signer == s)].float().mean().item(), s, int((signer == s).sum())) for s in set(signer)]
    print("\n".join(f"- {s}: {acc:.1f} ({n} clips)" for acc, s, n in sorted(rows)))
    signs = sorted((100 * right[y == i].float().mean().item(), name) for i, name in enumerate(clips.names) if (y == i).any())
    print("\n## Worst 20 signs\n\n" + ", ".join(f"{n} {acc:.0f}" for acc, n in signs[:20]))
    # For a demo a sign must work for everyone, so rank by the worst signer with at least 5 clips of it.
    floor = []
    for i, name in enumerate(clips.names):
        per = [right[m].float().mean().item() for s in set(signer) if (m := (y == i) & torch.as_tensor(signer == s)).sum() >= 5]
        if per:
            floor.append((100 * min(per), 100 * right[y == i].float().mean().item(), name))
    print("\n## Steadiest 30 signs (worst signer, all signers)\n\n" +
          ", ".join(f"{n} {lo:.0f}/{acc:.0f}" for lo, acc, n in sorted(floor, reverse=True)[:30]))
    pairs = Counter((clips.names[t], clips.names[g]) for t, g in zip(y[~right].tolist(), guess[~right].tolist()))
    print("\n## Most common mix-ups (signed, guessed)\n\n" + ", ".join(f"{t} as {g} {n}" for (t, g), n in pairs.most_common(25)))
    return table


if __name__ == "__main__":
    main()
