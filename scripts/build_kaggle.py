"""Turn the Kaggle asl-signs download into one cache file.

    kaggle competitions download -c asl-signs && unzip -q asl-signs.zip -d data/asl-signs
    python scripts/build_kaggle.py data/asl-signs data/clips.npz
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seespeech.clean import clean_clip
from seespeech.data import save_cache, signer_split
from seespeech.landmarks import KAGGLE_PARTS, KAGGLE_ROWS, kaggle_rows

ROWS = kaggle_rows()
INDEX = np.concatenate([np.arange(n) for _, n in KAGGLE_PARTS])
TYPE = np.concatenate([[name] * n for name, n in KAGGLE_PARTS])


def read_clip(path):
    t = pq.read_table(path, columns=["type", "landmark_index", "x", "y"])
    if t.num_rows == 0 or t.num_rows % KAGGLE_ROWS:
        raise ValueError(f"{path}: {t.num_rows} rows is not a whole number of {KAGGLE_ROWS}-row frames")
    index = t["landmark_index"].to_numpy().reshape(-1, KAGGLE_ROWS)
    kind = np.asarray(t["type"].slice(0, KAGGLE_ROWS).to_pylist())
    if (index != INDEX).any() or (kind != TYPE).any():
        raise ValueError(f"{path}: rows are not in the expected face / left hand / pose / right hand order")
    xy = np.stack([t["x"].to_numpy(), t["y"].to_numpy()], -1).reshape(-1, KAGGLE_ROWS, 2)
    return xy[:, ROWS].astype(np.float32)


def work(path):
    points = read_clip(path)
    raw_hands = ~np.isnan(points[:, [0, 21], 0])  # wrists, before gaps are filled
    return clean_clip(points), raw_hands.mean(0), (raw_hands.all(1)).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("out")
    p.add_argument("--limit", type=int, help="random subset of clips")
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()
    src = Path(a.source)
    table = pd.read_csv(src / "train.csv")
    sign_id = json.loads((src / "sign_to_prediction_index_map.json").read_text())
    if a.limit:
        table = table.sample(min(a.limit, len(table)), random_state=0)
    with Pool(a.workers) as pool:
        res = pool.map(work, [str(src / f) for f in table["path"]], chunksize=32)
    names = [s for s, _ in sorted(sign_id.items(), key=lambda kv: kv[1])]
    save_cache(a.out, [r[0] for r in res], table["sign"].map(sign_id), table["participant_id"], names)
    frames, both = np.array([len(r[0][0]) for r in res]), np.array([r[2] for r in res])
    print(f"{len(res)} clips, {len(names)} signs, {table['participant_id'].nunique()} signers, median {np.median(frames):.0f} frames")
    print(f"clips with both hands tracked in at least half the frames: {100 * (both >= .5).mean():.1f}%")
    print(f"clips with no hand tracked at all: {100 * np.mean([r[1].max() == 0 for r in res]):.1f}%")
    print("split:", json.dumps(signer_split(table["participant_id"])))


if __name__ == "__main__":
    main()
