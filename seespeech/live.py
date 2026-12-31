"""Turns a running stream of tracked frames into signs. No camera code here, so it can be tested."""
from collections import Counter, deque

import numpy as np
import torch

from .clean import clean_clip, features


class LiveRecognizer:
    """Feed it one frame at a time with add(). It classifies the last `window` frames (at 30 per second) again
    and again, and reports a sign once `need` of the last `votes` answers agree.

    aspect: camera width / height, so the points have the same proportions as real life.
    allowed: the demo's sign list; any other answer counts as "nothing".
    """

    def __init__(self, model, names, max_len=140, window=32, fps=30, step=2, votes=7, need=4, min_conf=0.6,
                 min_hand=0.3, min_motion=0.04, aspect=1.0, allowed=None, device="cpu"):
        self.model, self.names, self.device = model.to(device).eval(), list(names), device
        unknown = set(allowed or []) - set(self.names)
        if unknown:
            raise ValueError(f"the model doesn't know these signs: {sorted(unknown)}")
        self.allowed = set(allowed) if allowed else None
        self.max_len, self.window, self.fps, self.step, self.need = max_len, window, fps, step, need
        self.min_conf, self.min_hand, self.min_motion, self.aspect = min_conf, min_hand, min_motion, aspect
        self.frames = deque()  # (seconds, points)
        self.votes = deque(maxlen=votes)
        self.next_run, self.shown, self.guess = 0.0, None, (None, 0.0)

    def add(self, seconds, points):
        """points: (80, 2) with NaN for missing. Returns a newly recognized sign, or None."""
        self.frames.append((seconds, points))
        while seconds - self.frames[0][0] > self.window / self.fps:
            self.frames.popleft()
        if seconds < self.next_run - 1e-6:
            return None
        self.next_run = seconds + self.step / self.fps
        self.guess = self.classify()
        self.votes.append(self.guess[0])
        sign, count = Counter(self.votes).most_common(1)[0]
        if count < self.need:
            return None
        if sign == self.shown:  # still the same held sign, or still nothing
            return None
        self.shown = sign
        return sign

    def clip(self):
        """The last window as an evenly timed clip, whatever speed the camera managed."""
        t = np.array([s for s, _ in self.frames])
        n = min(self.window, int(round((t[-1] - t[0]) * self.fps)) + 1)
        want = np.linspace(t[0], t[-1], min(n, self.max_len))
        return np.stack([self.frames[i][1] for i in np.abs(want[:, None] - t[None]).argmin(1)])

    def classify(self):
        """-> (sign or None, confidence)"""
        clip = self.clip()
        if len(clip) < 8:
            return None, 0.0
        points, hand_ok = clean_clip(clip, self.aspect)
        if hand_ok.any(1).mean() < self.min_hand:
            return None, 0.0
        # Hands lying still are not a sign. Spread of each hand's centre, in shoulder widths.
        moved = [points[ok, 21 * h:21 * h + 21].mean(1).std(0).max() for h, ok in enumerate(hand_ok.T) if ok.sum() > 1]
        if not moved or max(moved) < self.min_motion:
            return None, 0.0
        p, ok = torch.from_numpy(points)[None].to(self.device), torch.from_numpy(hand_ok)[None].to(self.device)
        mask = torch.ones(1, len(clip), dtype=torch.bool, device=self.device)
        with torch.no_grad():
            prob = self.model(features(p, ok, mask), mask).float().softmax(-1)[0].cpu()
        conf, i = prob.max(0)
        name = self.names[int(i)]
        if name == "not signing" or conf < self.min_conf or (self.allowed and name not in self.allowed):
            return None, float(conf)
        return name, float(conf)
