import time

import numpy as np
import pytest
import torch

tf = pytest.importorskip("tensorflow")

from seespeech.clean import clean_clip, features
from seespeech.data import Clips, save_cache
from seespeech.export_tflite import convert
from seespeech.landmarks import kaggle_rows
from seespeech.models import build
from test_pipeline import fake_clip


def raw_clips():
    """Raw 543-point clips with the awkward cases: gaps, lost hands, lost body, one frame, long clips."""
    rng = np.random.default_rng(0)
    out = []
    for T in (1, 2, 3, 7, 22, 64, 65, 150):
        p = fake_clip(T, rng, T % 4)
        p[:, :21] = p[:, 21:42] + [0.2, 0.01]
        if T > 6:
            p[2:5, 21:42] = np.nan   # short gap: filled
            p[0:2, :21] = np.nan     # starts missing: not filled
        if T > 20:
            p[8:15, :21] = np.nan    # long gap: left
            p[4, 73:] = np.nan       # body lost for a frame
        out.append(p)
    out.append(fake_clip(10, rng))
    out[-1][:, 73:] = np.nan  # never a body
    out.append(np.full((5, 80, 2), np.nan, np.float32))
    full = []
    for p in out:
        x = np.full((len(p), 543, 3), np.nan, np.float32)
        x[:, kaggle_rows(), :2] = p
        full.append(x)
    return full


@pytest.mark.parametrize("name", ["old_cnn", "cnn_transformer", "two_stream_concat", "two_stream_cross", "heatmap_concat", "heatmap_cross"])
def test_tflite_matches_pytorch(name, tmp_path):
    torch.manual_seed(0)
    model = build(name, 250, **({} if name == "old_cnn" else {"dim": 64}))
    raw = raw_clips()
    cleaned = [clean_clip(x[:, kaggle_rows(), :2]) for x in raw]
    save_cache(tmp_path / "c.npz", cleaned, [0] * len(raw), range(len(raw)), ["a"])
    clips = Clips(tmp_path / "c.npz")
    for _ in range(3):  # give batch norm some real statistics
        points, ok, mask, _ = clips.batch([4, 5, 6, 7], 64)
        model(features(points, ok, mask), mask)
    model.eval()
    data = convert([{"model": model.state_dict(), "config": {"model": name, "max_len": 64}}])
    assert len(data) < 40e6
    run = tf.lite.Interpreter(model_content=data).get_signature_runner("serving_default")
    for i, x in enumerate(raw):
        points, ok, mask, _ = clips.batch([i], 64)
        with torch.no_grad():
            want = model(features(points, ok, mask), mask).softmax(-1)[0].numpy()
        t = time.perf_counter()
        got = run(inputs=x)["outputs"]
        ms = 1000 * (time.perf_counter() - t)
        assert got.shape == (250,)
        gap = np.abs(np.log(got + 1e-9) - np.log(want + 1e-9)).max()  # relative, so tiny probabilities count too
        assert gap < 0.03, (len(x), gap)
        assert ms < 1000, ms
