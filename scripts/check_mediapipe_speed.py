"""Can this laptop track fast enough for the live demo? Needs 20 frames per second or more for 5 minutes.

    pip install mediapipe opencv-python
    python scripts/check_mediapipe_speed.py                      # webcam, 5 minutes
    python scripts/check_mediapipe_speed.py --source clip.mp4 --seconds 30
Sign or wave at the camera while it runs: an empty picture is faster to process than a person.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seespeech.tracker import Tracker


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="camera number or video file")
    p.add_argument("--seconds", type=float, default=300)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    a = p.parse_args()
    live = a.source.isdigit()
    cam = cv2.VideoCapture(int(a.source) if live else a.source)
    if live:
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    if not cam.isOpened():
        raise SystemExit(f"can't open {a.source}")
    tracker, spent, body, hands, stamps = Tracker(), [], 0, 0, []
    start = tick = time.perf_counter()
    while time.perf_counter() - start < a.seconds:
        good, frame = cam.read()
        if not good:
            break
        size = f"{frame.shape[1]}x{frame.shape[0]}"
        t = time.perf_counter()
        points = tracker(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (t - start) * 1000)
        now = time.perf_counter()
        spent.append(now - t)
        stamps.append(now)
        body += not np.isnan(points[73:]).any()
        hands += not np.isnan(points[[0, 21], 0]).all()
        if now - tick > 10:
            print(f"{now - start:4.0f} s: {sum(s > now - 10 for s in stamps) / 10:.1f} frames per second", flush=True)
            tick = now
    tracker.close()
    if len(stamps) < 2:
        raise SystemExit("no frames read")
    n = len(spent)
    fps = n / (stamps[-1] - start)
    print(f"\n{n} frames, {size}, {fps:.1f} frames per second overall")
    print(f"tracking time per frame: median {1000 * np.median(spent):.0f} ms, slowest 5% {1000 * np.quantile(spent, .95):.0f} ms")
    print(f"body found in {100 * body / n:.0f}% of frames, a hand in {100 * hands / n:.0f}%")
    if body < n / 2:
        print("No body in most frames, so this speed doesn't count. Step back until your shoulders are visible.")
    else:
        print("PASS: fast enough" if fps >= 20 else "BELOW 20: lower --width/--height, then try another laptop")


if __name__ == "__main__":
    main()
