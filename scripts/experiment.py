"""Run one experiment file: every arm x signer group x seed, then compare against the pass mark. See experiments/README.md."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = {"clean_top1": "clean clips", "messy_top1": "messy clips"}


def verdict(gains, min_gain):
    mean = sum(gains) / len(gains)
    if mean <= 0:
        return "contradicted"
    wins = sum(g > 0 for g in gains)
    return "supported" if mean >= min_gain and wins >= 5 / 6 * len(gains) else "inconclusive"


def run_dir(root, args, fold, seed):
    model = args[args.index("--model") + 1]
    return root / f"{model}_{hashlib.sha1(' '.join(args).encode()).hexdigest()[:8]}_f{fold}_s{seed}"


def report(spec, res, data):
    cells = list(next(iter(res.values())))
    out = [f"# {spec['question']}", "", f"**Hypothesis:** {spec['hypothesis']}", ""]
    main, change, control = spec["metric"], spec["change"], spec["control"]
    gain = lambda arm, m: [res[arm][c][m] - res[control][c][m] for c in cells]
    v = verdict(gain(change, main), spec["min_gain"])
    out += [f"**Verdict: {v}** on {METRICS[main]} (pass mark: +{spec['min_gain']} points and at least "
            f"{5 * len(cells) // 6} of {len(cells)} pairs).", ""]
    for m in sorted(METRICS, key=lambda m: m != main):
        out += [f"## % right on {METRICS[m]}", "", "| Arm | " + " | ".join(f"Group {f + 1}, seed {s}" for f, s in cells) +
                f" | Mean | Gain over {control} | Pairs won |", "|---" * (len(cells) + 4) + "|"]
        for arm in res:
            r = [res[arm][c][m] for c in cells]
            g = gain(arm, m)
            tail = "| | |" if arm == control else f"| {sum(g) / len(g):+.1f} | {sum(x > 0 for x in g)} of {len(g)} |"
            out.append(f"| {arm} | " + " | ".join(f"{x:.1f}" for x in r) + f" | {sum(r) / len(r):.1f} {tail}")
        out.append("")
    out.append(f"Data: `{Path(data).name}`. Shared settings: `{spec['common']}`.")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("--data", required=True)
    p.add_argument("--runs", type=Path, default=ROOT / "runs/experiments")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    spec = json.loads(a.spec.read_text())
    data = str(Path(a.data).resolve())
    env = {**os.environ, **({"OMP_NUM_THREADS": str(a.threads)} if a.threads else {})}
    th = ["--threads", str(a.threads)] if a.threads else []
    arms = {n: x.split() + spec["common"].split() for n, x in spec["arms"].items()}

    def job(t):
        arm, fold, seed = t
        run = run_dir(a.runs.resolve(), arms[arm], fold, seed)
        if (run / "eval_val.json").exists():
            return
        run.mkdir(parents=True, exist_ok=True)
        with open(run / "out.txt", "a") as log:
            for cmd in (["seespeech.train", "--data", data, "--out", str(run), "--fold", str(fold), "--seed", str(seed), *th, *arms[arm]],
                        ["seespeech.evaluate", "--data", data, "--run", str(run), *th]):
                subprocess.run([sys.executable, "-m", *cmd], check=True, cwd=ROOT, env=env, stdout=log, stderr=log)
        print("done", arm, fold, seed, flush=True)

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(job, [(n, f, s) for s in spec["seeds"] for f in range(3) for n in arms]))
    res = {n: {(f, s): json.loads((run_dir(a.runs.resolve(), x, f, s) / "eval_val.json").read_text())
               for s in spec["seeds"] for f in range(3)} for n, x in arms.items()}
    text = report(spec, res, a.data)
    a.spec.with_suffix(".results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
