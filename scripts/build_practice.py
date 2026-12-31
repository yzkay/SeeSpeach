"""Build a practice cache from public data, for testing the code without a Kaggle login.

Korean (KSL, 67 signs, 20 signers) and Brazilian (MINDS-Libras, 20 signs, 12 signers) clips from
huggingface.co/datasets/danielelvs/multilingual-islr-mediapipe, which uses the same 543 MediaPipe points
as Kaggle asl-signs. Streams about 10 GB and keeps about 1.8 GB in the parts folder.

    python scripts/build_practice.py data/practice_parts data/practice.npz
"""
import argparse
import csv
import io
import subprocess
import sys
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seespeech.clean import clean_clip
from seespeech.data import save_cache, signer_split
from seespeech.landmarks import kaggle_rows

URL = "https://huggingface.co/datasets/danielelvs/multilingual-islr-mediapipe/resolve/main/"
TOTAL, FIRST, LAST = 14_106_900_118, 1_600_000_000, 11_200_000_000  # bytes of frames.csv holding ksl and minds
PARTS = 12


def fetch(job):
    k, folder = job
    if (folder / f"x{k}.npy").exists() and (folder / f"m{k}.npy").exists():
        return
    a, b = (FIRST + (LAST - FIRST) * i // PARTS for i in (k, k + 1))
    p = subprocess.Popen(["curl", "-sL", "--fail", "--retry", "3", "-r", f"{a}-{min(b + 60_000, TOTAL - 1)}",
                          URL + "frames.csv"], stdout=subprocess.PIPE, bufsize=1 << 22)
    pos, meta, rows = a + len(p.stdout.readline()), [], []
    while pos <= b:  # a row starting at or before b belongs to this part
        line = p.stdout.readline()
        if not line:
            raise IOError(f"part {k} ended early")
        pos += len(line)
        if line.startswith((b"ksl", b"minds")):
            f = line.rstrip(b"\r\n").split(b",")
            meta.append((f[0].decode(), f[1].decode(), f[2].decode(), f[4].decode(), int(f[5])))
            rows.append(np.array([v or b"nan" for v in f[12:]]).astype(np.float32))
    p.kill()
    np.save(folder / f"x{k}.npy", np.stack(rows) if rows else np.zeros((0, 1629), np.float32))
    np.save(folder / f"m{k}.npy", np.array(meta).reshape(-1, 5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("parts", type=Path)
    p.add_argument("out")
    a = p.parse_args()
    a.parts.mkdir(parents=True, exist_ok=True)
    with Pool(4) as pool:
        pool.map(fetch, [(k, a.parts) for k in range(PARTS)], chunksize=1)
    meta = np.concatenate([np.load(a.parts / f"m{k}.npy").astype(str) for k in range(PARTS)])
    points = np.concatenate([np.load(a.parts / f"x{k}.npy", mmap_mode="r").reshape(-1, 543, 3)[:, kaggle_rows(), :2]
                             for k in range(PARTS)])
    label_of = {r["class_id"]: f'{r["class_id"].split("::")[0]}:{r["label"]}'
                for r in csv.DictReader(io.StringIO(urllib.request.urlopen(URL + "classes.csv").read().decode()))}
    classes = sorted(set(meta[:, 1]))
    order = np.lexsort((meta[:, 4].astype(int), meta[:, 2]))
    meta, points = meta[order], points[order]
    cut = np.flatnonzero(meta[1:, 2] != meta[:-1, 2]) + 1
    first = np.concatenate([[0], cut])
    clips = [clean_clip(c) for c in np.split(points, cut)]
    signers = meta[first, 3]
    save_cache(a.out, clips, [classes.index(c) for c in meta[first, 1]], signers, [label_of[c] for c in classes])
    print(f"{len(clips)} clips, {len(classes)} signs, {len(set(signers))} signers, "
          f"median {np.median([len(c[0]) for c in clips]):.0f} frames")
    print("split:", signer_split(signers))


if __name__ == "__main__":
    main()
