"""Are PopSign's signers the same people as Kaggle's? Compares recordings of one sign, never faces or identities.

    python scripts/popsign_check.py track data/popsign data/popsign/points --sign frog      # videos to points
    python scripts/popsign_check.py match data/popsign/points/frog.npz --data data/clips.npz --sign frog

If both datasets hold the same video, its hand and body points trace nearly the same path, far closer than two different
recordings of the sign do. `match` finds the closest Kaggle clip for every PopSign clip, and compares that with the closest
clip by a different PopSign signer, which is certainly another recording.
Limit: this finds shared videos. A person who appears in both with different videos shows up only as "closer than usual".
"""
import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seespeech.clean import clean_clip
from seespeech.data import Clips, signer_split

USE = list(range(0, 42)) + [74, 75, 76, 77]  # both hands, shoulders, elbows


def track(path):
    import cv2
    from seespeech.tracker import Tracker
    video = cv2.VideoCapture(str(path))
    fps, tracker, out = video.get(cv2.CAP_PROP_FPS) or 30, Tracker(), []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        scale = 960 / max(frame.shape[:2])
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        out.append(tracker(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 1000 * len(out) / fps))
    tracker.close()
    return (path.name, *clean_clip(np.stack(out))) if out else (path.name, None, None)


def pack(clips):
    """[(points, hand_ok)] -> padded points, which points count, lengths."""
    n = torch.tensor([len(p) for p, _ in clips])
    x, w = torch.zeros(len(clips), int(n.max()), len(USE), 2), torch.zeros(len(clips), int(n.max()), len(USE))
    for i, (p, _) in enumerate(clips):
        q = torch.as_tensor(p)[:, USE]
        x[i, :len(p)], w[i, :len(p)] = q, (q != 0).any(-1).float()
    return x, w, n


def distance(one, many):
    """Mean point distance, in shoulder widths, when each of `many` is laid along the best stretch of `one`, in order.
    The two may have different frame rates. Only frames of `many` with a tracked hand count; they cost 1 where `one` has none."""
    (x, w), (y, v, n) = one, many
    both = torch.einsum("tp,bsp->bst", w, v)  # b clips, s their frames, t frames of `one`
    hands = torch.einsum("tp,bsp->bst", w[:, :42], v[:, :, :42])
    cost = torch.stack([(torch.linalg.norm(y[i, :, None] - x[None], dim=-1) * (w[None] * v[i, :, None])).sum(-1) for i in range(len(y))])
    cost = torch.where(hands >= 15, cost / both.clamp_min(1), 1.0)
    use = v[:, :, :42].sum(-1) >= 15
    cost = cost * use[..., None]
    best, out = cost[:, 0], torch.full((len(y),), float("inf"))
    for s in range(y.shape[1]):
        if s:
            best = cost[:, s] + best.cummin(1).values
        done = n == s + 1
        out[done] = best[done].min(1).values / use[done].sum(1).clamp_min(1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["track", "match"])
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--sign", required=True)
    p.add_argument("--data")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--per-signer", type=int, default=8, help="clips per PopSign signer")
    a = p.parse_args()
    who = lambda name: name.split("-")[0]
    if a.step == "track":
        files, seen = [], Counter()
        for f in sorted(a.source.rglob("*.mp4")):
            if a.sign in str(f).lower() and seen[who(f.name)] < a.per_signer:
                seen[who(f.name)] += 1
                files.append(f)
        print(f"{len(files)} videos, {len(seen)} signers", flush=True)
        from seespeech.tracker import Tracker
        Tracker().close()  # fetch the model once, before the workers need it
        with ProcessPoolExecutor(a.workers) as pool:
            res = [r for r in pool.map(track, files) if r[1] is not None]
        a.out.mkdir(parents=True, exist_ok=True)
        np.savez(a.out / f"{a.sign}.npz", names=np.array([r[0] for r in res]), length=np.array([len(r[1]) for r in res]),
                 points=np.concatenate([r[1] for r in res]), hand_ok=np.concatenate([r[2] for r in res]))
        return
    d = np.load(a.source)
    cut = d["length"].cumsum()[:-1]
    pop, people = list(zip(np.split(d["points"], cut), np.split(d["hand_ok"], cut))), [who(n) for n in d["names"]]
    clips = Clips(a.data)
    idx = [i for i in np.flatnonzero(clips.label.numpy() == clips.names.index(a.sign)) if clips.hand_ok[clips.start[i]:clips.start[i] + clips.length[i]].sum() >= 5]
    kag = [(clips.points[clips.start[i]:clips.start[i] + clips.length[i]].numpy(), None) for i in idx]
    signer, packed, own = clips.signer[idx].astype(str), pack(kag), pack(pop)
    people = np.array(people)
    near, null, every = [], [], []
    for i in range(len(pop)):
        one = (own[0][i, :own[2][i]], own[1][i, :own[2][i]])
        d_k = distance(one, packed)
        every.append(d_k)
        near.append((d_k.min().item(), signer[int(d_k.argmin())]))
        other = torch.as_tensor(people != people[i])
        null.append(distance(one, tuple(z[other] for z in own)).min().item())
    gap = np.array([x[0] for x in near])
    q = lambda v: " ".join(f"{np.percentile(v, k):.3f}" for k in (0, 5, 25, 50, 75))
    print(f"{len(pop)} PopSign clips from {len(set(people))} signers, {len(kag)} Kaggle clips from {len(set(signer))} signers")
    print("closest Kaggle clip, percentiles 0 5 25 50 75:          ", q(gap))
    print("closest clip by another PopSign signer, same percentiles:", q(null))
    limit = 0.6 * np.percentile(null, 1)
    print(f"taken as the same video below {limit:.3f}: {(gap < limit).sum()} of {len(gap)} clips\n")
    split = signer_split(clips.signer)
    role = {s: "locked" for s in split["locked"]} | {s: f"group {k + 1}" for k, f in enumerate(split["folds"]) for s in f}
    print("| PopSign signer | Clips | Same video | Median distance | Kaggle signer matched most often |\n|---|---|---|---|---|")
    for s in sorted(set(people)):
        on = np.flatnonzero(people == s)
        same = [i for i in on if gap[i] < limit]
        top, k = Counter(near[i][1] for i in (same or on)).most_common(1)[0]
        print(f"| {s} | {len(on)} | {len(same)} | {np.median(gap[on]):.3f} | {top} ({role[top]}), {k} of {len(same or on)} |")

    # The other way round: is every Kaggle clip somewhere in PopSign? Needs all PopSign clips of the sign (--per-signer 99).
    every = torch.stack(every).numpy()  # PopSign clips x Kaggle clips
    found = every.min(0) < limit
    print(f"\nKaggle clips whose own video is in PopSign: {found.sum()} of {len(found)}; closest PopSign clip, percentiles: {q(every.min(0))}\n")
    ids = np.array(sorted(set(people)))
    per = np.stack([every[people == s].min(0) for s in ids])  # PopSign signer x Kaggle clip
    print("| Kaggle signer | Clips | Own video found | Closest PopSign signers: median distance, clips where closest |\n|---|---|---|---|")
    for s in sorted(set(signer)):
        on = signer == s
        mid, wins = np.median(per[:, on], 1), np.bincount(per[:, on].argmin(0), minlength=len(ids))
        text = "; ".join(f"{ids[j]} {mid[j]:.3f}, {wins[j]}" for j in mid.argsort()[:3])
        print(f"| {s} ({role[s]}) | {on.sum()} | {found[on].sum()} | {text} |")


if __name__ == "__main__":
    main()
