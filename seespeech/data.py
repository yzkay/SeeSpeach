"""Clip cache, signer splits and batches."""
import json
from pathlib import Path

import numpy as np
import torch

N_LOCKED, N_FOLDS, SPLIT_SEED = 3, 3, 2026


EXTRA = "pop:"  # signer ids from PopSign start with this. They only ever train, and never change the split below.


class Clips:
    """All cleaned clips in memory: frames of every clip back to back, plus offsets."""

    def __init__(self, path, device="cpu", more=None):
        """device: where the frames live. On a GPU this needs about 2.5 GB for the Kaggle set and saves the copying.
        more: a second cache of training-only clips with the same signs, added after the first, so clip numbers stay valid."""
        d = np.load(path, allow_pickle=False)
        if more:
            d, e = {k: d[k] for k in d.files}, np.load(more, allow_pickle=False)
            if list(d["names"]) != list(e["names"]):
                raise ValueError(f"{more} has other signs, or another order, than {path}")
            if not all(str(s).startswith(EXTRA) for s in np.unique(e["signer"])):
                raise ValueError(f'every signer in {more} must start with "{EXTRA}"')
            d["start"] = np.concatenate([d["start"], e["start"] + len(d["points"])])
            for k in ("points", "hand_ok", "length", "label", "signer"):
                d[k] = np.concatenate([d[k], e[k]])
        self.points = torch.from_numpy(d["points"]).to(device)
        self.hand_ok = torch.from_numpy(d["hand_ok"]).to(device)
        self.start = torch.from_numpy(d["start"])
        self.length = torch.from_numpy(d["length"])
        self.label = torch.from_numpy(d["label"])
        self.signer = d["signer"]
        self.names = [str(s) for s in d["names"]]

    def __len__(self):
        return len(self.label)

    def batch(self, idx, max_len, device="cpu", fixed=False):
        """Clips longer than max_len are evenly resampled down to it; the rest are zero padded,
        to the longest clip in the batch or, with fixed=True, always to max_len."""
        idx = torch.as_tensor(idx)
        n = self.length[idx]
        out_n = n.clamp_max(max_len)
        T = max_len if fixed else int(out_n.max())
        t = torch.arange(T)[None].expand(len(idx), T)
        mask = t < out_n[:, None]
        step = (n - 1).clamp_min(0) / (out_n - 1).clamp_min(1)
        frame = (t * step[:, None]).round().long().minimum((n - 1)[:, None])
        frame = frame + self.start[idx][:, None]
        frame, on = frame.to(self.points.device), mask.to(self.points.device)
        points = self.points[frame] * on[..., None, None]
        hand_ok = self.hand_ok[frame] & on[..., None]
        return [x.to(device, non_blocking=True) for x in (points, hand_ok, mask, self.label[idx])]


def save_cache(path, clips, labels, signers, names):
    """clips: list of (points, hand_ok) from clean_clip()."""
    length = np.array([len(p) for p, _ in clips], dtype=np.int64)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, points=np.concatenate([p for p, _ in clips]), hand_ok=np.concatenate([h for _, h in clips]),
             start=np.concatenate([[0], length.cumsum()[:-1]]), length=length,
             label=np.array(labels, dtype=np.int64), signer=np.array([str(s) for s in signers]),
             names=np.array(names))


def signer_split(signers, seed=SPLIT_SEED):
    """Lock N_LOCKED signers for the final test and deal the rest into N_FOLDS groups.

    Depends only on the signer ids and the seed, so every run and every machine gets the same split.
    """
    signers = np.asarray(signers).astype(str)
    ids, counts = np.unique(signers[~np.char.startswith(signers, EXTRA)], return_counts=True)
    if len(ids) < N_LOCKED + N_FOLDS:
        raise ValueError(f"need at least {N_LOCKED + N_FOLDS} signers, got {len(ids)}")
    order = np.random.default_rng(seed).permutation(len(ids))
    locked, rest = order[:N_LOCKED], order[N_LOCKED:]
    rest = rest[np.argsort(-counts[rest], kind="stable")]
    folds = [[] for _ in range(N_FOLDS)]
    # Snake order (0 1 2 2 1 0 ...) keeps the groups equal in people and close in clips.
    for i, s in enumerate(rest):
        r, k = divmod(i, N_FOLDS)
        folds[k if r % 2 == 0 else N_FOLDS - 1 - k].append(str(ids[s]))
    return {"seed": seed, "locked": sorted(str(ids[s]) for s in locked), "folds": [sorted(f) for f in folds]}


def split_indices(signers, fold):
    """fold 0..2 -> (train, val) with locked signers in neither. fold "all" -> (18 signers, nothing).
    Extra signers are in train every time."""
    s = signer_split(signers)
    signers = np.asarray(signers).astype(str)
    dev = ~np.isin(signers, s["locked"])
    if fold == "all":
        return np.flatnonzero(dev), np.array([], dtype=np.int64)
    val = np.isin(signers, s["folds"][int(fold)])
    return np.flatnonzero(dev & ~val), np.flatnonzero(val)


def locked_indices(signers):
    return np.flatnonzero(np.isin(np.asarray(signers).astype(str), signer_split(signers)["locked"]))


def write_split(path, signers):
    Path(path).write_text(json.dumps(signer_split(signers), indent=2))
