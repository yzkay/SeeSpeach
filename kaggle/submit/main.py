import shutil
from pathlib import Path

hits = [p for pattern in ("*/submission.zip", "*/*/submission.zip", "*/*/*/submission.zip", "*/*/*/*/submission.zip")
        for p in Path("/kaggle/input").glob(pattern)]
shutil.copy(hits[0], "/kaggle/working/submission.zip")
print(hits[0])
