"""Batch augmentation on cleaned points (B, T, 80, 2). Units are shoulder widths."""
import math

import torch

from .landmarks import FLIP_ORDER


def _u(n, lo, hi, device):
    return lo + (hi - lo) * torch.rand(n, device=device)


def flip(points, hand_ok, on):
    order = torch.as_tensor(FLIP_ORDER, device=points.device)
    mirrored = points[:, :, order] * points.new_tensor([-1.0, 1.0])
    return (torch.where(on[:, None, None, None], mirrored, points),
            torch.where(on[:, None, None], hand_ok.flip(-1), hand_ok))


def affine(points, max_deg=10, scale=0.15, shift=0.15):
    """Small rotation, scale and shift. Missing points (exact zeros) stay zero."""
    B, dev = len(points), points.device
    a = _u(B, -max_deg, max_deg, dev) * math.pi / 180
    s = _u(B, 1 - scale, 1 + scale, dev)
    m = torch.stack([a.cos() * s, -a.sin() * s, a.sin() * s, a.cos() * s], -1).view(B, 2, 2)
    t = _u((B, 1, 1, 2), -shift, shift, dev)
    present = (points != 0).any(-1, keepdim=True)
    return (torch.einsum("btpc,bdc->btpd", points, m) + t) * present


def change_speed(points, hand_ok, mask, max_len, lo=0.5, hi=1.5, fixed=False):
    """Play each clip lo..hi times as fast."""
    B, dev = len(points), points.device
    n = mask.sum(1)
    speed = _u(B, lo, hi, dev)
    new_n = ((n - 1) / speed).floor().long().add(1).clamp(1, max_len)
    T = max_len if fixed else int(new_n.max())
    t = torch.arange(T, device=dev)[None]
    new_mask = t < new_n[:, None]
    # Spread over the whole clip so slow clips capped by max_len don't lose their end.
    pos = t * ((n - 1) / (new_n - 1).clamp_min(1))[:, None]
    a = pos.floor().long().minimum((n - 1)[:, None])
    b = (a + 1).minimum((n - 1)[:, None])
    w = (pos - a)[..., None, None].clamp(0, 1)
    k = torch.arange(B, device=dev)[:, None]
    pa, pb = points[k, a], points[k, b]
    # Blend only where both frames have the point, otherwise take the nearer frame.
    both = ((pa != 0).any(-1) & (pb != 0).any(-1))[..., None]
    out = torch.where(both, pa * (1 - w) + pb * w, torch.where(w < 0.5, pa, pb))
    ok = torch.where(w[..., 0] < 0.5, hand_ok[k, a], hand_ok[k, b])
    return out * new_mask[..., None, None], ok & new_mask[..., None], new_mask


def vary(points, hand_ok, mask, max_len, fixed=False):
    """The mild changes both copies of a clip share."""
    points, hand_ok, mask = change_speed(points, hand_ok, mask, max_len, fixed=fixed)
    points, hand_ok = flip(points, hand_ok, torch.rand(len(points), device=points.device) < 0.5)
    return affine(points), hand_ok, mask


def damage(points, hand_ok, mask, jitter=0.03, p_drop=0.5, p_skip=0.5):
    """The noisy copy: tracker jitter, a hand lost for a while, frames skipped (previous frame held)."""
    B, T, dev = *mask.shape, points.device
    present = (points != 0).any(-1, keepdim=True)
    amount = _u((B, 1, 1, 1), 0, jitter, dev)
    points = points + torch.randn_like(points) * amount * present
    # Skipped frames: hold the last kept frame.
    rate = _u((B, 1), 0, 0.3, dev) * (torch.rand(B, 1, device=dev) < p_skip)
    keep = torch.rand(B, T, device=dev) >= rate
    keep[:, 0] = True
    src = (torch.arange(T, device=dev)[None] * keep).cummax(1).values
    k = torch.arange(B, device=dev)[:, None]
    points, hand_ok = points[k, src], hand_ok[k, src] & mask[..., None]
    # Lose one hand for a random stretch covering 20-100% of the clip.
    n = mask.sum(1).float()
    span = _u(B, 0.2, 1.0, dev) * n
    start = torch.rand(B, device=dev) * (n - span)
    t = torch.arange(T, device=dev)[None]
    lost = (t >= start[:, None]) & (t < (start + span)[:, None]) & (torch.rand(B, 1, device=dev) < p_drop)
    which = torch.rand(B, device=dev) < 0.5
    lost = torch.stack([lost & which[:, None], lost & ~which[:, None]], -1)
    # Never remove the only tracked hand completely: that leaves nothing to learn from.
    left = hand_ok & ~lost
    empty = ~left.any((1, 2)) & hand_ok.any((1, 2))
    hand_ok = torch.where(empty[:, None, None], hand_ok, left)
    hands = points[:, :, :42] * hand_ok.repeat_interleave(21, -1)[..., None]
    return torch.cat([hands, points[:, :, 42:]], 2) * mask[..., None, None], hand_ok


def hide(points, hand_ok, mask, p=0.5):
    """Harder noisy copy, so the model can't lean on one cue. Each happens to a share p of the clips:
    a finger disappears, the lips / brows and nose / arms disappear, a short stretch of time goes blank."""
    B, T, dev = *mask.shape, points.device
    pick = lambda n: torch.randint(0, n, (B,), device=dev)[:, None]
    on = lambda: torch.rand(B, 1, device=dev) < p
    at = torch.arange(80, device=dev)[None]
    # The same finger on both hands: 4 points each, never the wrist (0) that the hand is centred on.
    finger = (at < 42) & (at % 21 > 0) & ((at % 21 - 1) // 4 == pick(5)) & on()
    # Lips 42-59, brows and nose 60-72, body 73-79 without the shoulders that give the scale.
    part = torch.zeros(80, dtype=torch.long, device=dev) - 1
    part[42:60], part[60:73], part[76:80] = 0, 1, 2
    gone = finger | ((part[None] == pick(3)) & on())
    points = points * ~gone[:, None, :, None]
    n = mask.sum(1, keepdim=True).float()
    span = _u((B, 1), 0.1, 0.3, dev) * n
    start = torch.rand(B, 1, device=dev) * (n - span)
    t = torch.arange(T, device=dev)[None]
    blank = (t >= start) & (t < start + span) & on() & (n >= 8)
    # Leave clips alone when the blank would cover every frame with a hand.
    left = hand_ok & ~blank[..., None]
    blank = blank & (left.any((1, 2)) | ~hand_ok.any((1, 2)))[:, None]
    return points * ~blank[..., None, None], hand_ok & ~blank[..., None]
