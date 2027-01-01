"""Make a clip file of PopSign's new signers, to train on beside the Kaggle clips. Videos are turned into points one sign at a time, then deleted.

    python scripts/fetch_popsign.py fetch --dry-run     # count videos and GB, download no videos
    python scripts/fetch_popsign.py fetch               # 8 videos per sign and signer. Run again to continue after a stop
    python scripts/fetch_popsign.py fetch --per-signer 0    # then all the others: a sign's file only ever grows
    python scripts/fetch_popsign.py merge               # all finished signs -> data/popsign.npz, for training with --more

Only the signers allowed in popsign_signers.json are fetched: the others look like people already in the Kaggle data.
PopSign ASL v2.1, Georgia Tech, CC BY 4.0, https://signdata.cc.gatech.edu. Needs requests, mediapipe and opencv-python.
"""
import argparse
import json
import multiprocessing
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seespeech.clean import clean_clip, fill_gaps

SITE = "https://signdata.cc.gatech.edu/data/popsign_v2_1/game"
ROW = re.compile(r'<a href="[^"]*">([\w.-]+\.mp4)</a>.*?<td class="s">([\d.]+)([KMG])</td>')
MB = {"K": 1e-3, "M": 1, "G": 1e3}
mine = threading.local()


def get(url, tries=7):
    """The page or file, or None if the site doesn't have it. Waits longer after every failed try."""
    import requests
    if not hasattr(mine, "web"):
        mine.web = requests.Session()  # one open connection per thread, much faster than a new one for every file
    for i in range(tries):
        try:
            r = mine.web.get(url, timeout=60)  # raises if the file is cut short
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def listing(sign, folder):
    """[(split, file name, MB)] of every video of the sign. Kept on disk."""
    saved = folder / "lists" / f"{sign}.json"
    if not saved.exists():
        rows = []
        for split in ("train", "val", "test"):
            page = get(f"{SITE}/{split}/{sign}/") or b""
            rows += [(split, n, float(x) * MB[u]) for n, x, u in ROW.findall(page.decode())]
        if not rows:
            raise SystemExit(f"no videos listed for {sign}: has the site changed?")
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(rows))
    return json.loads(saved.read_text())


def who(name):
    return name.split("-")[0]


def when(name):
    return name.split("-")[2]


def choose(rows, allowed, per_signer):
    """At most per_signer videos of each allowed signer, spread evenly over their recording times. 0 = all."""
    out = []
    for s in allowed:
        own = sorted((r for r in rows if who(r[1]) == s), key=lambda r: when(r[1]))
        if per_signer and len(own) > per_signer:
            own = [own[i] for i in np.linspace(0, len(own) - 1, per_signer).round().astype(int)]
        out += own
    return out


def download(job):
    split, sign, name, folder = job
    path = folder / name
    if not path.exists():
        data = get(f"{SITE}/{split}/{sign}/{name}")
        if data is None:
            return None
        part = path.with_suffix(".part")
        part.write_bytes(data)
        part.rename(path)
    return path


def start(web, rows, sign, videos):
    """Begin downloading a sign's videos."""
    return [web.submit(download, (split, sign, name, videos)) for split, name, _ in rows]


def track(path):
    """(T, 80, 2) raw MediaPipe coordinates at about 30 frames per second, NaN for anything not found.
    No frames if there is no video or it can't be read."""
    import cv2
    from seespeech.tracker import Tracker
    out, i = [], 0
    if path is None:
        return np.zeros((0, 80, 2), np.float32)
    video, tracker = cv2.VideoCapture(str(path)), Tracker()
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / 30))  # some phones recorded at 120
    while video.grab():
        if i % step == 0:
            ok, frame = video.retrieve()
            if not ok:
                break
            scale = 960 / max(frame.shape[:2])
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            out.append(tracker(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 1000 * i / fps))
        i += 1
    tracker.close()
    return np.stack(out) if out else np.zeros((0, 80, 2), np.float32)


def hands(points):
    return np.stack([~np.isnan(points[:, h]).any((1, 2)) for h in (slice(0, 21), slice(21, 42))], 1)


def trim(points):
    """Cut a clip the way all Kaggle clips are cut: from the first to the last frame with a hand, but at least 6 frames,
    reaching back before the first hand if needed. None if there is no hand."""
    seen = np.flatnonzero(hands(fill_gaps(points)).any(1))
    return points[max(0, min(seen[0], seen[-1] - 5)):seen[-1] + 1] if len(seen) else None


def add(path, names, clips):
    """Append clips to a sign's file. The old file stays whole until the new one is written."""
    new = dict(points=np.concatenate(clips), hand_ok=np.concatenate([hands(c) for c in clips]),
               length=np.array([len(c) for c in clips]), names=np.array(names), signer=np.array([who(n) for n in names]))
    if path.exists():
        old = np.load(path)
        new = {k: np.concatenate([old[k], v]) for k, v in new.items()}
    part = path.with_suffix(".part")
    with open(part, "wb") as f:
        np.savez(f, **new)
    part.replace(path)


def fetch(a, names):
    signers = json.loads((Path(__file__).parent / "popsign_signers.json").read_text())
    allowed, known = signers["allowed"], set(signers["allowed"]) | set(signers["excluded"])
    signs = a.signs or names
    if set(signs) - set(names):
        raise SystemExit(f"not Kaggle signs: {sorted(set(signs) - set(names))}")
    todo, total, size, strangers = [], 0, 0, set()
    for sign in signs:
        rows, out = listing(sign, a.out), a.out / f"{sign}.npz"
        strangers |= {who(r[1]) for r in rows} - known
        want = choose(rows, allowed, a.per_signer)
        total, size = total + len(want), size + sum(r[2] for r in want)
        done = set(np.load(out)["names"]) if out.exists() else set()
        want = [r for r in want if r[1] not in done]
        if want:
            todo.append((sign, want))
    print(f"{len(signs)} signs, {len(allowed)} allowed signers: {total} videos, {size / 1e3:.1f} GB in all; still to do "
          f"{sum(len(w) for _, w in todo)} videos, {sum(r[2] for _, w in todo for r in w) / 1e3:.1f} GB, {len(todo)} signs", flush=True)
    if strangers:
        print(len(strangers), "ids in neither list, left out:", *sorted(strangers), flush=True)
    if a.dry_run or not todo:
        return
    local = {when(f.name): f for f in a.local.rglob("*.mp4")} if a.local else {}
    videos, failed, in_a_row = a.out / "videos", [], 0
    videos.mkdir(parents=True, exist_ok=True)
    # Fresh tracking processes now and then, so a slow memory leak can't add up over many thousand videos.
    pool = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=300)
    with ThreadPoolExecutor(a.downloads) as web, pool:
        coming = None
        for n, (sign, want) in enumerate(todo):
            if shutil.disk_usage(a.out).free < a.keep_free * 1e9:
                raise SystemExit(f"less than {a.keep_free} GB free: stopped before {sign}")
            t0, jobs = time.time(), coming or (None if a.local else start(web, want, sign, videos))
            coming = None
            try:
                files = [local.get(when(r[1])) for r in want] if a.local else [j.result() for j in jobs]
            except Exception as e:  # keep what arrived; the next run continues from there
                for j in jobs:
                    j.cancel()
                failed, in_a_row = failed + [sign], in_a_row + 1
                print(f"{n + 1}/{len(todo)} {sign}: download failed, {e}", flush=True)
                if in_a_row == 3:
                    raise SystemExit("3 signs in a row failed. The site is down or refuses us: stopped.")
                time.sleep(300)
                continue
            in_a_row, t1 = 0, time.time()
            if n + 1 < len(todo) and not a.local and shutil.disk_usage(a.out).free > a.keep_free * 1e9:
                coming = start(web, todo[n + 1][1], todo[n + 1][0], videos)  # the next sign downloads while this one is tracked
            clips = list(pool.map(track, files))
            add(a.out / f"{sign}.npz", [r[1] for r in want], clips)
            if not a.local:
                for r in want:  # only files this script downloaded
                    (videos / r[1]).unlink(missing_ok=True)
            print(f"{n + 1}/{len(todo)} {sign}: {len(want)} videos, {sum(len(c) == 0 for c in clips)} missing or unreadable, "
                  f"{len({who(r[1]) for r in want})} signers, waited {t1 - t0:.0f} s for the download, {time.time() - t1:.0f} s tracking", flush=True)
    if failed:
        print("run again for:", " ".join(failed))


def merge(a, names):
    """Only the new clips, in the format and sign order of the Kaggle file, with signer ids pop:<id>."""
    from seespeech.data import save_cache
    clips, labels, signers, empty, files = [], [], [], 0, sorted(a.out.glob("*.npz"))
    for f in files:
        d = np.load(f)
        for raw, s in zip(np.split(d["points"], d["length"].cumsum()[:-1]), d["signer"]):
            raw = trim(raw) if len(raw) else None
            if raw is None:
                empty += 1
                continue
            clips.append(clean_clip(raw))  # no aspect correction, as for the Kaggle clips
            labels.append(names.index(f.stem))
            signers.append(f"pop:{s}")
    if not clips:
        raise SystemExit(f"nothing in {a.out}")
    save_cache(a.merged, clips, labels, signers, names)
    print(f"{len(clips)} clips of {len(files)} signs by {len(set(signers))} signers ({empty} without a hand left out), "
          f"median {np.median([len(p) for p, _ in clips]):.0f} frames -> {a.merged}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["fetch", "merge"])
    p.add_argument("--data", default="data/clips.npz", help="the Kaggle clips, for the sign order")
    p.add_argument("--out", type=Path, default=Path("data/popsign/new"))
    p.add_argument("--merged", default="data/popsign.npz")
    p.add_argument("--signs", nargs="+", help="only these signs")
    p.add_argument("--per-signer", type=int, default=8, help="videos per sign and signer, 0 = all")
    p.add_argument("--local", type=Path, help="use videos already on disk, found by their recording time; nothing is downloaded or deleted")
    p.add_argument("--downloads", type=int, default=4, help="files fetched at the same time")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--keep-free", type=float, default=100, help="stop when the disk has fewer GB free than this")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    names = [str(s) for s in np.load(a.data)["names"]]
    (fetch if a.step == "fetch" else merge)(a, names)


if __name__ == "__main__":
    main()
