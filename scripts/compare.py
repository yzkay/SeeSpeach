"""Train the candidates on all 3 signer groups and apply the selection rule.

    python scripts/compare.py --data data/clips.npz --out runs/stage2            # full size, one GPU
    python scripts/compare.py --data data/clips.npz --out runs/stage2 --summary  # just print the table

Anything after -- goes straight to seespeech.train. Finished runs are skipped and stopped runs resume.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Simplest first. A model replaces a simpler one only by beating it on every signer group.
ORDER = ["old_cnn", "cnn_transformer", "conformer", "two_stream_concat", "two_stream_cross", "heatmap_concat", "heatmap_cross"]
DEFAULT = ["old_cnn", "cnn_transformer", "two_stream_concat", "two_stream_cross", "heatmap_cross"]


def pick(scores):
    """scores: {model: [acc per fold]} -> the winner under the rule."""
    best = None
    for name in [m for m in ORDER if m in scores]:
        simpler = [scores[m] for m in ORDER[:ORDER.index(name)] if m in scores]
        if all(a > b for s in simpler for a, b in zip(scores[name], s)):
            best = name
    return best


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=DEFAULT, choices=ORDER)
    p.add_argument("--jobs", type=int, default=1, help="runs at the same time")
    p.add_argument("--threads", type=int, default=0, help="CPU threads per run")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    a.out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **({"OMP_NUM_THREADS": str(a.threads)} if a.threads else {})}
    th = ["--threads", str(a.threads)] if a.threads else []

    def job(mf):
        run = a.out / f"{mf[0]}_f{mf[1]}"
        if (run / "eval_val.json").exists():
            return
        run.mkdir(exist_ok=True)
        with open(run / "out.txt", "a") as log:
            for cmd in (["seespeech.train", "--data", a.data, "--model", mf[0], "--fold", mf[1], "--out", str(run), *th, *extra],
                        ["seespeech.evaluate", "--data", a.data, "--run", str(run), *th]):
                subprocess.run([sys.executable, "-m", *cmd], check=True, cwd=ROOT, env=env, stdout=log, stderr=log)
        print("done", run.name, flush=True)

    if not a.summary:
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(job, [(m, f) for f in "012" for m in a.models]))
    res = {}
    for m in a.models:
        rows = [a.out / f"{m}_f{f}" / "eval_val.json" for f in "012"]
        if all(r.exists() for r in rows):
            res[m] = [json.loads(r.read_text()) for r in rows]
    mean = lambda rows, k: sum(r[k] for r in rows) / 3
    print("\n| Model | Group 1 | Group 2 | Group 3 | Mean | Top 5 | Messy |\n|---|---|---|---|---|---|---|")
    for m, r in res.items():
        print(f"| {m} | " + " | ".join(f"{x['clean_top1']:.1f}" for x in r) +
              f" | {mean(r, 'clean_top1'):.1f} | {mean(r, 'clean_top5'):.1f} | {mean(r, 'messy_top1'):.1f} |")
    print("\nWinner by the rule:", pick({m: [x["clean_top1"] for x in r] for m, r in res.items()}))


if __name__ == "__main__":
    main()
