"""Live demo: webcam in, tracked hands and recognized signs out.

    pip install mediapipe opencv-python
    python scripts/live.py                                   # hand tracking only, no model needed
    python scripts/live.py --run runs/final                  # tracking + continuous sign reading
    python scripts/live.py --run runs/final --signs dog,cat,drink

Keys: q or Esc quits, c clears the line of signs, m turns the mirror view on or off.
--source clip.mp4 reads a video instead; --save out.mp4 writes what you see; --no-window runs without a window.
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seespeech.landmarks import LAYOUT
from seespeech.tracker import Tracker

FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12), (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (0, 17)]
P = {i: LAYOUT.index(("pose", i)) for i in (11, 12, 13, 14, 15, 16)}
BONES = [(21 * h + a, 21 * h + b, h) for h in (0, 1) for f in FINGERS for a, b in zip(f, f[1:])] \
      + [(P[a], P[b], 2) for a, b in ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16))]
COLORS = [(80, 200, 255), (255, 170, 60), (200, 200, 200)]  # left hand, right hand, body (BGR)


def draw(frame, points, mirror):
    h, w = frame.shape[:2]
    if mirror:
        frame = cv2.flip(frame, 1)
        points = points * [-1, 1] + [1, 0]
    xy = points * [w, h]
    good = ~np.isnan(xy).any(1)
    at = lambda i: (int(xy[i, 0]), int(xy[i, 1]))
    for a, b, k in BONES:
        if good[a] and good[b]:
            cv2.line(frame, at(a), at(b), COLORS[k], 2, cv2.LINE_AA)
    for i in np.flatnonzero(good[:42]):
        cv2.circle(frame, at(i), 3, COLORS[i // 21], -1, cv2.LINE_AA)
    return frame


def text(frame, s, x, y, size=0.6, color=(255, 255, 255)):
    s = s.encode("ascii", "replace").decode()  # OpenCV can't draw other letters
    cv2.putText(frame, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="folder with a trained last.pt; leave out for hand tracking only")
    p.add_argument("--source", default="0", help="camera number or video file")
    p.add_argument("--signs", help="comma-separated list; anything else shows nothing")
    p.add_argument("--window", type=int, default=32, help="frames (at 30 per second) the model sees at once")
    p.add_argument("--min-conf", type=float, default=0.6)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--save")
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()

    camera = a.source.isdigit()
    cam = cv2.VideoCapture(int(a.source) if camera else a.source)
    if camera:
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    good, frame = cam.read()
    if not good:
        raise SystemExit(f"can't read {a.source}. On a Mac, allow the camera for your terminal in "
                         "System Settings > Privacy & Security > Camera, then restart the terminal.")
    video_fps = cam.get(cv2.CAP_PROP_FPS) or 30
    reader = None
    if a.run:
        from seespeech.evaluate import load_model
        from seespeech.live import LiveRecognizer
        model, state = load_model(a.run)
        reader = LiveRecognizer(model, state["names"], max_len=state["config"]["max_len"], window=a.window,
                                min_conf=a.min_conf, aspect=frame.shape[1] / frame.shape[0],
                                allowed=[s.strip() for s in a.signs.split(",")] if a.signs else None)
    tracker, line, stamps, mirror, writer = Tracker(), [], deque(maxlen=30), camera, None
    start, n = time.perf_counter(), 0
    try:
        while good:
            # A video keeps its own clock, so slow processing doesn't change how fast the signs look.
            now = time.perf_counter() - start if camera else n / video_fps
            points = tracker(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), now * 1000)
            sign = reader.add(now, points) if reader else None
            if sign:
                line.append(sign)
                print(f"{now:6.1f} s  {sign}", flush=True)
            stamps.append(time.perf_counter())
            if a.save or not a.no_window:
                view = draw(frame, points, mirror)
                h = view.shape[0]
                if len(stamps) > 1:
                    text(view, f"{(len(stamps) - 1) / (stamps[-1] - stamps[0]):.0f} fps", 10, 25)
                if reader:
                    guess, conf = reader.guess
                    text(view, f"{guess} {100 * conf:.0f}%" if guess else "...", 10, h - 50, 0.6, (180, 255, 180))
                    text(view, " ".join(line[-6:]), 10, h - 18, 0.9)
                else:
                    text(view, "hand tracking only", 10, h - 18)
                if a.save:
                    if writer is None:
                        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), video_fps, view.shape[1::-1])
                    writer.write(view)
                if not a.no_window:
                    cv2.imshow("SeeSpeech", view)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("c"):
                        line.clear()
                    if key == ord("m"):
                        mirror = not mirror
            good, frame = cam.read()
            n += 1
    finally:
        tracker.close()
        cam.release()
        if writer:
            writer.release()
        if not a.no_window:
            cv2.destroyAllWindows()
    if reader:
        print("signs:", " ".join(line) or "(none)")


if __name__ == "__main__":
    main()
