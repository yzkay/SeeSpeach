# SeeSpeech

Recognizes isolated signs from MediaPipe points. It trains on the Kaggle
[asl-signs](https://www.kaggle.com/competitions/asl-signs) set (250 signs, 21 signers) and is built to run live from a
laptop webcam.

## Run it

```bash
pip install -r requirements.txt
python -m pytest                                              # about 20 seconds, no data needed

# Data: accept the competition rules on Kaggle first, then
kaggle competitions download -c asl-signs && unzip -q asl-signs.zip -d data/asl-signs
python scripts/build_kaggle.py data/asl-signs data/clips.npz

# Small test: train, stop, resume
python -m seespeech.train --data data/clips.npz --out runs/small --limit 1000 --epochs 4 --stop-after 2
python -m seespeech.train --data data/clips.npz --out runs/small --limit 1000 --epochs 4

# Time one full epoch of the slowest model before paying for more compute
python -m seespeech.train --data data/clips.npz --out runs/timing --model heatmap_cross --stop-after 1

# All candidates on all 3 signer groups, then the winner by the rule
python scripts/compare.py --data data/clips.npz --out runs/stage2 -- --mirror /path/on/another/disk

# At the very end: retrain the winner on 18 signers, then score the 3 locked signers once
python -m seespeech.train --data data/clips.npz --out runs/final --fold all --model <winner>
python -m seespeech.evaluate --data data/clips.npz --run runs/final --locked
```

Every epoch saves a checkpoint and the validation score. Run the same command again to resume; the result is identical
to a run that never stopped (tested on CPU). `--mirror` copies each checkpoint to a second folder.

No Kaggle login? `python scripts/build_practice.py data/practice_parts data/practice.npz` builds a small set of Korean and
Brazilian signs in the same point format.

## Live program

```bash
pip install mediapipe opencv-python
python scripts/live.py                          # webcam, hand tracking only
python scripts/live.py --run runs/final         # reads signs continuously
```

It looks at the last 32 frames again and again, and shows a sign once 4 of the last 7 answers agree. It shows nothing
when the hands are away or still, or when the model is under 60% sure. `--signs dog,cat` limits it to a demo list.
`python scripts/simulate_live.py --data data/clips.npz --run runs/final` measures it without a camera, on signers the
model never saw.

On the demo laptop: `pip install mediapipe opencv-python`, then `python scripts/check_mediapipe_speed.py`.

## How it works

| File | What it does |
|---|---|
| `seespeech/landmarks.py` | The 80 points: 42 hand, 18 lip, 20 upper body. Picked by body part, never by position in one long list |
| `seespeech/clean.py` | Shared by training and live use: fills gaps up to 5 frames, centers on the shoulders, makes a wrist-centered copy of each hand, adds motion and hand-missing flags (406 numbers per frame) |
| `seespeech/data.py` | Clip cache and the signer split: 3 locked signers, 18 others in 3 groups |
| `seespeech/augment.py` | Speed, flip, rotation, scale, shift; and the noisy copy: jitter, a lost hand, skipped frames |
| `seespeech/models.py` | The candidates below |
| `seespeech/train.py` | Loss on the clean and noisy copies plus a penalty when their answers differ |
| `seespeech/evaluate.py` | Top-1 and top-5, on clean clips and on clips with added noise |
| `seespeech/live.py` | Sliding window, voting and repeat merging for the live program |
| `seespeech/tracker.py` | MediaPipe Holistic returning the same 80 points live |

| `--model` | Input and fusion |
|---|---|
| `old_cnn` | The baseline: CNN_Final from `legacy/model.ipynb`, on the new input and without padded frames |
| `cnn_transformer` | One stream, blocks from the 1st-place Kaggle solution |
| `conformer` | One stream, Conformer blocks |
| `two_stream_concat`, `two_stream_cross` | Body-frame points + close-up hand points |
| `heatmap_concat`, `heatmap_cross` | All point features + heatmaps drawn from the same points and blurred in time |

A more complex model wins only if it beats every simpler one on all 3 signer groups.

First results, on practice data only: [results/practice.md](results/practice.md).

## Choices to know about

- `cnn_transformer` uses 2 stages of 3 conv + 1 Transformer block at width 192. Two public copies of the winning model
  show 2 stages at that size. `--stages 3` gives the deeper version.
- The 18 lip and 20 upper-body points follow the 2nd-place team's counts, but the exact indices were chosen here.
- MediaPipe divides x by image width and y by height. The live program passes the camera's `width/height` to `clean_clip`, but
  the Kaggle set doesn't say what its clips' aspect was.
