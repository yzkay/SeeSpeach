"""Which MediaPipe points the model reads.

Points are always picked by body part, never by position in one long list:
the Kaggle files have 468 face points and newer MediaPipe versions return 478,
so a flat index would silently shift every hand point.
"""
import numpy as np

HAND = list(range(21))
# Mirror pairs sit next to each other as (signer's right, signer's left).
LIP_PAIRS = [(61, 291), (40, 270), (37, 267), (91, 321), (84, 314), (78, 308), (81, 311)]
LIP_MID = [0, 17, 13, 14]
BROW_PAIRS = [(70, 300), (63, 293), (105, 334), (66, 296), (107, 336), (55, 285)]
NOSE_TIP = [1]
POSE_MID = [0]
POSE_PAIRS = [(12, 11), (14, 13), (16, 15)]  # shoulders, elbows, wrists

FACE = [i for p in LIP_PAIRS for i in p] + LIP_MID + [i for p in BROW_PAIRS for i in p] + NOSE_TIP
POSE = POSE_MID + [i for p in POSE_PAIRS for i in p]

# Order of the 80 points everywhere in this repo.
LAYOUT = [("left_hand", i) for i in HAND] + [("right_hand", i) for i in HAND] \
       + [("face", i) for i in FACE] + [("pose", i) for i in POSE]
N_POINTS = len(LAYOUT)  # 42 hand + 18 lip + 20 upper body

LEFT_HAND, RIGHT_HAND = slice(0, 21), slice(21, 42)
R_SHOULDER, L_SHOULDER = LAYOUT.index(("pose", 12)), LAYOUT.index(("pose", 11))
POSE_SLICE = slice(LAYOUT.index(("pose", 0)), N_POINTS)


def _flip_order():
    swap = {}
    for a, b in LIP_PAIRS + BROW_PAIRS:
        swap[("face", a)], swap[("face", b)] = ("face", b), ("face", a)
    for a, b in POSE_PAIRS:
        swap[("pose", a)], swap[("pose", b)] = ("pose", b), ("pose", a)
    for i in HAND:
        swap[("left_hand", i)], swap[("right_hand", i)] = ("right_hand", i), ("left_hand", i)
    return np.array([LAYOUT.index(swap.get(p, p)) for p in LAYOUT])


FLIP_ORDER = _flip_order()  # points[..., FLIP_ORDER, :] swaps left and right

# Row order inside one frame of a Kaggle asl-signs parquet file (543 rows).
KAGGLE_PARTS = [("face", 468), ("left_hand", 21), ("pose", 33), ("right_hand", 21)]
KAGGLE_ROWS = 543


def kaggle_rows():
    start, offset = {}, 0
    for name, n in KAGGLE_PARTS:
        start[name], offset = offset, offset + n
    return np.array([start[part] + i for part, i in LAYOUT])


def from_parts(parts):
    """parts: {"face": (T, >=468, 2+), "pose": (T, 33, 2+), "left_hand": (T, 21, 2+), ...} -> (T, 80, 2)"""
    return np.stack([np.asarray(parts[p])[:, i, :2] for p, i in LAYOUT], 1).astype(np.float32)
