"""MediaPipe Holistic on live frames, returning the same 80 points as the training files."""
from pathlib import Path
import urllib.request

import numpy as np

from .landmarks import from_parts

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
             "holistic_landmarker/float16/latest/holistic_landmarker.task")


class Tracker:
    """Give it RGB frames that are NOT mirrored, or left and right hands swap."""

    def __init__(self, model="holistic_landmarker.task"):
        import mediapipe as mp
        if not Path(model).exists():
            urllib.request.urlretrieve(MODEL_URL, model)
        self.mp, v = mp, mp.tasks.vision
        self.task = v.HolisticLandmarker.create_from_options(v.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)), running_mode=v.RunningMode.VIDEO))

    def __call__(self, rgb, time_ms):
        """-> (80, 2) with NaN for anything not found."""
        r = self.task.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), int(time_ms))
        parts = {}
        for part, n in (("face", 478), ("pose", 33), ("left_hand", 21), ("right_hand", 21)):
            found = getattr(r, f"{part}_landmarks")
            parts[part] = np.array([[p.x, p.y] for p in found], np.float32) if found else np.full((n, 2), np.nan, np.float32)
        return from_parts({k: x[None] for k, x in parts.items()})[0]

    def close(self):
        self.task.close()
