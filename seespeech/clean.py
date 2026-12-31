"""The shared clean-up. Training and live use must both call clean_clip() then features()."""
import numpy as np
import torch

from .landmarks import L_SHOULDER, LEFT_HAND, N_POINTS, R_SHOULDER, RIGHT_HAND

MAX_GAP = 5
N_FEATURES = N_POINTS * 2 * 2 + 42 * 2 + 2  # 406
F_POINTS, F_MOTION, F_HANDS, F_MISSING = slice(0, 160), slice(160, 320), slice(320, 404), slice(404, 406)


def fill_gaps(points, max_gap=MAX_GAP):
    """Linearly fill runs of at most max_gap missing (NaN) frames that have real data on both sides."""
    points = points.copy()
    T = len(points)
    missing = np.isnan(points).any(-1)  # T, P
    for p in np.flatnonzero(missing.any(0) & ~missing.all(0)):
        seen = np.flatnonzero(~missing[:, p])
        for a, b in zip(seen[:-1], seen[1:]):
            gap = b - a - 1
            if 0 < gap <= max_gap:
                w = (np.arange(1, gap + 1) / (gap + 1))[:, None]
                points[a + 1:b, p] = points[a, p] * (1 - w) + points[b, p] * w
    assert len(points) == T
    return points


def clean_clip(points, aspect=1.0):
    """(T, 80, 2) MediaPipe coordinates with NaN for missing -> (points, hand_ok).

    points: (T, 80, 2) centred between the shoulders, in shoulder widths, missing = 0.
    hand_ok: (T, 2) bool, left and right hand tracked (after filling short gaps).
    aspect: image width / height. MediaPipe divides x by width and y by height, so a
    landscape webcam squashes x compared with a portrait phone.
    """
    points = np.asarray(points, dtype=np.float32)
    if aspect != 1.0:
        points = points * np.array([aspect, 1.0], dtype=np.float32)
    points = fill_gaps(points)
    shoulders = points[:, [R_SHOULDER, L_SHOULDER]]
    seen = ~np.isnan(shoulders).any((1, 2))
    if seen.any():
        s = shoulders[seen]
        centre = np.median(s.mean(1), 0)
        width = np.median(np.linalg.norm(s[:, 0] - s[:, 1], axis=-1))
    else:  # no body in the whole clip: fall back to whatever was tracked
        flat = points.reshape(-1, 2)
        flat = flat[~np.isnan(flat).any(-1)]
        centre = np.median(flat, 0) if len(flat) else np.zeros(2, np.float32)
        width = 2 * flat.std() if len(flat) else 1.0
    points = (points - centre) / max(float(width), 1e-3)
    hand_ok = np.stack([~np.isnan(points[:, h]).any((1, 2)) for h in (LEFT_HAND, RIGHT_HAND)], 1)
    return np.nan_to_num(points, nan=0.0).astype(np.float32), hand_ok


def features(points, hand_ok, mask):
    """(B, T, 80, 2), (B, T, 2), (B, T) -> (B, T, 406). Runs on any device."""
    B, T = points.shape[:2]
    # A point is present if it isn't exactly zero; hands also follow their own flag.
    present = (points != 0).any(-1)
    ok = torch.cat([hand_ok[..., :1].expand(B, T, 21), hand_ok[..., 1:].expand(B, T, 21),
                    torch.ones_like(present[..., 42:])], -1) & present & mask[..., None]
    points = points * ok[..., None]
    # Motion only between two frames where the point was seen, so a lost hand isn't a huge jump.
    motion = torch.zeros_like(points)
    motion[:, 1:] = (points[:, 1:] - points[:, :-1]) * (ok[:, 1:] & ok[:, :-1])[..., None]
    hands = points[:, :, :42].reshape(B, T, 2, 21, 2)
    local = hands - hands[:, :, :, :1]
    size = local.square().sum(-1).mean(-1).sqrt()[..., None, None]
    local = local / size.clamp_min(1e-3) * (hand_ok & mask[..., None])[..., None, None]
    missing = (~hand_ok & mask[..., None]).to(points.dtype)
    return torch.cat([points.flatten(2), motion.flatten(2), local.flatten(2), missing], -1)
