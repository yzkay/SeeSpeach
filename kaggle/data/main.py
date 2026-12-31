import subprocess
import sys
from pathlib import Path

COMMIT = "main"
CODE = Path("/tmp/SeeSpeach")


def sh(*cmd, **k):
    print("$", *cmd, flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **k)


def find(name):
    """Kaggle has changed where it mounts inputs, so look for the file."""
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        raise SystemExit(f"no {name} under /kaggle/input")
    return hits[0]


sh("git", "clone", "-q", "https://github.com/yzkay/SeeSpeach", CODE)
sh("git", "checkout", "-q", COMMIT, cwd=CODE)
# rglob over 94,000 clips is slow, so look for the table at the likely depths first
hits = [p for pattern in ("*/train.csv", "*/*/train.csv") for p in Path("/kaggle/input").glob(pattern)]
source = hits[0].parent if hits else find("train.csv").parent
sh(sys.executable, "scripts/build_kaggle.py", source, "/kaggle/working/clips.npz", cwd=CODE)
