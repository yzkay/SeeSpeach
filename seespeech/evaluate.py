"""Score a finished checkpoint, on clean clips and on clips with added tracking noise.

    python -m seespeech.evaluate --data data/clips.npz --run runs/ct_f0
    python -m seespeech.evaluate --data data/clips.npz --run runs/final --locked   # once, at the very end
"""
import argparse
import json
from pathlib import Path

import torch

from .augment import damage
from .data import Clips, locked_indices, split_indices
from .models import build
from .train import predict


def load_model(run, device="cpu"):
    state = torch.load(Path(run) / "last.pt", map_location=device, weights_only=True)
    c = state["config"]
    options = {"head_drop": c["head_drop"], "drop": c["drop"], **{k: c[k] for k in ("dim", "stages") if c.get(k)}}
    model = build(c["model"], len(state["names"]), **options).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state


def messy(points, ok, mask):
    return damage(points, ok, mask, jitter=0.06, p_drop=1.0, p_skip=1.0)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--locked", action="store_true", help="score the 3 locked signers")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int)
    a = p.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    clips = Clips(a.data)
    model, state = load_model(a.run, a.device)
    c = state["config"]
    if a.locked:
        idx = locked_indices(clips.signer)
    else:
        idx = split_indices(clips.signer, c["fold"])[1]
        if not len(idx):
            raise SystemExit("This run trained on every unlocked signer; only --locked can score it.")
    y = clips.label[idx]
    res = {"model": c["model"], "fold": c["fold"], "epochs": state["epoch"] + 1, "clips": len(idx),
           "set": "locked" if a.locked else "val"}
    for name, change in (("clean", None), ("messy", messy)):
        torch.manual_seed(99)
        logits = predict(model, clips, idx, c["max_len"], a.device, change=change)
        res[name + "_top1"] = round(100 * (logits.argmax(1) == y).float().mean().item(), 2)
        res[name + "_top5"] = round(100 * (logits.topk(min(5, logits.shape[1])).indices == y[:, None]).any(1).float().mean().item(), 2)
    print(json.dumps(res))
    (Path(a.run) / f"eval_{res['set']}.json").write_text(json.dumps(res))
    return res


if __name__ == "__main__":
    main()
