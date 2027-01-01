import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from seespeech import augment
from seespeech.clean import F_HANDS, F_MISSING, F_MOTION, F_POINTS, N_FEATURES, clean_clip, features, fill_gaps
from seespeech.data import Clips, locked_indices, save_cache, signer_split, split_indices
from seespeech.landmarks import FLIP_ORDER, KAGGLE_PARTS, LAYOUT, N_POINTS, from_parts, kaggle_rows
from seespeech.models import MODELS, build

ROOT = Path(__file__).resolve().parents[1]


def fake_clip(T, rng, label=0):
    """A plausible person whose right hand moves in a label-dependent direction."""
    base = np.random.default_rng(7).normal(0.5, 0.08, (N_POINTS, 2)).astype(np.float32)
    base[LAYOUT.index(("pose", 12))], base[LAYOUT.index(("pose", 11))] = (0.35, 0.5), (0.65, 0.5)
    p = np.repeat(base[None], T, 0) + rng.normal(0, 0.002, (T, N_POINTS, 2)).astype(np.float32)
    angle = 2 * np.pi * label / 4
    p[:, 21:42] += (np.linspace(0, 0.4, T)[:, None] * [np.cos(angle), np.sin(angle)])[:, None]
    p[:, :21] = np.nan  # left hand never tracked
    return p.astype(np.float32)


def test_layout():
    assert N_POINTS == 80 and len(set(LAYOUT)) == 80
    assert (FLIP_ORDER[FLIP_ORDER] == np.arange(80)).all()
    # Kaggle's row order is face, left hand, pose, right hand.
    assert kaggle_rows()[0] == 468 and kaggle_rows()[21] == 522
    # Works with 468 or 478 face points: hands must not shift.
    parts = {"left_hand": np.ones((2, 21, 3)), "right_hand": np.full((2, 21, 3), 2.0), "pose": np.full((2, 33, 3), 3.0)}
    for n in (468, 478):
        p = from_parts({**parts, "face": np.zeros((2, n, 3))})
        assert (p[:, :21] == 1).all() and (p[:, 21:42] == 2).all()


def test_gaps():
    p = np.arange(20, dtype=np.float32)[:, None, None].repeat(2, 2)
    q = p.copy()
    q[3:8] = np.nan   # 5 frames: filled
    q[10:16] = np.nan  # 6 frames: left alone
    q[19:] = np.nan   # no right neighbour: left alone
    f = fill_gaps(q)
    assert np.allclose(f[:10], p[:10])
    assert np.isnan(f[10:16]).all() and np.isnan(f[19]).all()


def test_clean_ignores_position_size_and_one_bad_frame():
    p = fake_clip(21, np.random.default_rng(0))
    a, ok = clean_clip(p)
    assert ok[:, 1].all() and not ok[:, 0].any() and (a[:, :21] == 0).all()
    assert np.allclose(clean_clip(p * 0.5 + 0.2)[0], a, atol=1e-4)
    bad = p.copy()
    bad[5] += 3  # one broken frame must not move the others
    assert np.allclose(np.delete(clean_clip(bad)[0], 5, 0), np.delete(a, 5, 0), atol=0.05)
    shoulders = a[:, [LAYOUT.index(("pose", 12)), LAYOUT.index(("pose", 11))]]
    assert np.allclose(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=-1), 1, atol=0.05)
    # Webcam aspect ratio: squashed x plus the right aspect gives the same result.
    assert np.allclose(clean_clip(p * [0.5, 1], aspect=2.0)[0], a, atol=1e-4)
    assert np.isfinite(clean_clip(np.full((4, 80, 2), np.nan, np.float32))[0]).all()


def test_features():
    p, ok = clean_clip(fake_clip(12, np.random.default_rng(1)))
    ok[6:9, 1] = False
    P, O, M = torch.tensor(p)[None], torch.tensor(ok)[None], torch.ones(1, 12, dtype=torch.bool)
    x = features(P, O, M)
    assert x.shape == (1, 12, N_FEATURES) and N_FEATURES == 406
    assert (x[0, 6:9, F_POINTS].view(3, 80, 2)[:, 21:42] == 0).all()
    assert (x[0, 6:10, F_MOTION].view(4, 80, 2)[:, 21:42] == 0).all()  # no jump into, inside or out of the gap
    assert x[0, 7, F_MISSING].tolist() == [1, 1] and x[0, 2, F_MISSING].tolist() == [1, 0]
    hand = x[0, 0, F_HANDS].view(2, 21, 2)
    assert (hand[0] == 0).all() and (hand[1, 0] == 0).all()
    assert torch.allclose(hand[1].square().sum(-1).mean().sqrt(), torch.tensor(1.0), atol=1e-4)
    # The hand copy doesn't care where the hand is or how big it is.
    Q = P.clone()
    Q[:, :, 21:42] = Q[:, :, 21:42] * 1.7 + 0.3
    assert torch.allclose(features(Q, O, M)[..., F_HANDS], x[..., F_HANDS], atol=1e-3)


def test_split_never_shares_signers():
    signers = np.random.default_rng(0).integers(100, 121, 3000)
    s = signer_split(signers)
    groups = [s["locked"], *s["folds"]]
    assert [len(g) for g in groups] == [3, 6, 6, 6] and len(set(sum(groups, []))) == 21
    assert s == signer_split(np.random.default_rng(1).permutation(signers))
    locked = set(locked_indices(signers))
    seen = []
    for f in ("0", "1", "2"):
        tr, va = split_indices(signers, f)
        assert not set(signers[tr]) & set(signers[va])
        assert not locked & (set(tr) | set(va))
        seen += list(va)
    assert len(seen) == len(set(seen)) == len(signers) - len(locked) == len(split_indices(signers, "all")[0])


def test_extra_signers_only_ever_train(cache, tmp_path):
    from seespeech.train import main as train
    base = Clips(cache)
    d = dict(np.load(cache))
    d["signer"] = np.array(["pop:" + s for s in d["signer"]])
    np.savez(tmp_path / "pop.npz", **d)
    both, n = Clips(cache, more=tmp_path / "pop.npz"), len(base)
    assert len(both) == 2 * n and signer_split(both.signer) == signer_split(base.signer)
    i = n + 3
    assert torch.equal(both.points[both.start[i]:both.start[i] + both.length[i]], base.points[base.start[3]:base.start[3] + base.length[3]])
    assert list(locked_indices(both.signer)) == list(locked_indices(base.signer))
    for f in ("0", "1", "2", "all"):
        (tr, va), (tr0, va0) = split_indices(both.signer, f), split_indices(base.signer, f)
        assert list(va) == list(va0) and list(tr) == list(tr0) + list(range(n, 2 * n))
    with pytest.raises(ValueError):
        Clips(cache, more=cache)
    args = ["--data", cache, "--more", str(tmp_path / "pop.npz"), "--out", str(tmp_path / "r"), "--epochs", "1", "--batch", "32", "--dim", "32", "--stages", "1", "--device", "cpu"]
    state = torch.load(train(args) / "last.pt", weights_only=True)
    assert state["config"]["extra_clips"] == n


def test_flip_and_damage():
    p, ok = clean_clip(fake_clip(20, np.random.default_rng(2)))
    P, O, M = torch.tensor(p)[None].repeat(64, 1, 1, 1), torch.tensor(ok)[None].repeat(64, 1, 1), torch.ones(64, 20, dtype=torch.bool)
    f, fo = augment.flip(P, O, torch.ones(64, dtype=torch.bool))
    assert fo[..., 0].all() and not fo[..., 1].any()
    assert torch.allclose(f[:, :, 0, 0], -P[:, :, 21, 0])
    back, bo = augment.flip(f, fo, torch.ones(64, dtype=torch.bool))
    assert torch.equal(back, P) and torch.equal(bo, O)
    torch.manual_seed(0)
    v, vo, vm = augment.vary(P, O, M, 30)
    assert vm.shape[1] <= 30 and vm.any(1).all() and (v[~vm] == 0).all()
    d, do = augment.damage(P, O, M)
    lost = ~do[..., 1]
    assert lost.any() and (d[:, :, 21:42][lost] == 0).all()
    assert do.any((1, 2)).all()  # some hand always survives
    h, ho = augment.hide(P, O, M, p=1.0)
    assert ho.any((1, 2)).all() and (h[~ho.any(-1)] == 0).all()
    shown = (h != 0).any(-1)[ho.any(-1)].float().mean(0)
    from seespeech.landmarks import L_SHOULDER, R_SHOULDER
    assert shown[21] == 1 and shown[[R_SHOULDER, L_SHOULDER]].eq(1).all()  # wrist and shoulders stay
    assert 0 < shown[22:42].min() and shown[22:42].max() < 1


@pytest.mark.parametrize("name", sorted(MODELS))
def test_models_ignore_padding_and_learn(name):
    torch.manual_seed(0)
    rng = np.random.default_rng(3)
    made = [clean_clip(fake_clip(11, rng, i % 4)) for i in range(8)]
    P, O = torch.tensor(np.stack([m[0] for m in made])), torch.tensor(np.stack([m[1] for m in made]))
    M = torch.ones(8, 11, dtype=torch.bool)
    model = build(name, 4, head_drop=0.0, **({} if name == "old_cnn" else {"dim": 32, "stages": 1}))
    y = torch.arange(8) % 4
    opt = torch.optim.AdamW(model.parameters(), 3e-3)
    x = features(P, O, M)
    for _ in range(40):
        loss = torch.nn.functional.cross_entropy(model(x, M), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    missing = [n for n, q in model.named_parameters() if q.grad is None]
    assert not missing
    model.eval()
    pad = lambda z: torch.cat([z, torch.zeros_like(z)], 1)
    with torch.no_grad():
        a, b = model(x, M), model(features(pad(P), pad(O), pad(M)), pad(M))
    assert (a.argmax(1) == y).all()
    assert torch.allclose(a, b, atol=1e-4)


def test_masked_batch_norm_matches_picking_real_frames():
    from seespeech.models import MaskedBatchNorm
    torch.manual_seed(0)
    ours, ref = MaskedBatchNorm(6, momentum=0.05), torch.nn.BatchNorm1d(6, momentum=0.05)
    for _ in range(3):
        x, mask = torch.randn(4, 9, 6) * 3 + 1, torch.rand(4, 9) < 0.6
        assert torch.allclose(ours(x, mask)[mask], ref(x[mask]), atol=1e-5)
    assert torch.allclose(ours.running_mean, ref.running_mean) and torch.allclose(ours.running_var, ref.running_var)
    ours.eval(), ref.eval()
    assert torch.allclose(ours(x, mask)[mask], ref(x[mask]), atol=1e-5) and (ours(x, mask)[~mask] == 0).all()


@pytest.mark.parametrize("name", ["heatmap_concat", "two_stream_cross"])
def test_fixed_shapes_give_the_same_answer(name, cache):
    clips = Clips(cache)
    torch.manual_seed(0)
    a = build(name, 4, dim=32, stages=1).eval()
    b = build(name, 4, fixed_shapes=True, dim=32, stages=1).eval()
    b.load_state_dict(a.state_dict())
    out = []
    for m, fixed in ((a, False), (b, True)):
        points, ok, mask, _ = clips.batch(range(12), 40, fixed=fixed)
        out.append((m(features(points, ok, mask), mask), mask.shape[1]))
    assert out[1][1] == 40 > out[0][1]
    assert torch.allclose(out[0][0], out[1][0], atol=1e-5)
    assert augment.vary(points, ok, mask, 40, fixed=True)[2].shape[1] == 40


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    rng = np.random.default_rng(4)
    n = 420
    path = tmp_path_factory.mktemp("d") / "clips.npz"
    clips = [clean_clip(fake_clip(int(rng.integers(8, 30)), rng, i % 4)) for i in range(n)]
    save_cache(path, clips, [i % 4 for i in range(n)], [f"s{i % 21}" for i in range(n)], list("abcd"))
    return str(path)


def test_batch_resamples_long_clips(cache):
    c = Clips(cache)
    points, ok, mask, y = c.batch([0, 1, 2], 10)
    assert points.shape[1] <= 10
    i = int(c.length.argmax())
    points, _, mask, _ = c.batch([i], 10)
    s = int(c.start[i])
    assert torch.equal(points[0, 0], c.points[s]) and torch.equal(points[0, -1], c.points[s + int(c.length[i]) - 1])


def test_resume_matches_an_uninterrupted_run(cache, tmp_path):
    from seespeech.evaluate import main as evaluate
    from seespeech.train import main as train
    base = ["--data", cache, "--epochs", "4", "--batch", "32", "--dim", "32", "--stages", "1", "--device", "cpu"]
    train([*base, "--out", str(tmp_path / "a")])
    train([*base, "--out", str(tmp_path / "b"), "--stop-after", "2", "--mirror", str(tmp_path / "copy")])
    train([*base, "--out", str(tmp_path / "b"), "--mirror", str(tmp_path / "copy")])
    a, b, c = (torch.load(p, weights_only=True) for p in
               (tmp_path / "a/last.pt", tmp_path / "b/last.pt", tmp_path / "copy/b/last.pt"))
    assert all(torch.equal(a["model"][k], b["model"][k]) and torch.equal(b["model"][k], c["model"][k]) for k in a["model"])
    assert len((tmp_path / "b/log.jsonl").read_text().splitlines()) == 4
    r = evaluate(["--data", cache, "--run", str(tmp_path / "a"), "--device", "cpu"])
    assert r["set"] == "val" and r["clean_top1"] == b["log"]["val_acc"]


def test_fixed_training_and_scoring(cache, tmp_path):
    """The path a TPU uses, apart from the device itself."""
    from seespeech.data import Clips, split_indices
    from seespeech.evaluate import load_model
    from seespeech.train import ahead, main as train, predict
    assert list(ahead(lambda i: i * i, 10)) == [i * i for i in range(10)]
    assert list(ahead(lambda i: i, 2)) == [0, 1]
    train(["--data", cache, "--epochs", "2", "--batch", "32", "--dim", "32", "--stages", "1", "--device", "cpu",
           "--model", "heatmap_concat", "--max-len", "40", "--fixed", "--out", str(tmp_path / "f")])
    model, _ = load_model(tmp_path / "f")
    clips = Clips(cache)
    idx = split_indices(clips.signer, "0")[1]
    assert torch.allclose(predict(model, clips, idx, 40, "cpu", batch=7), predict(model, clips, idx, 40, "cpu", batch=7, fixed=True), atol=1e-3)


def test_selection_rule():
    sys.path.insert(0, str(ROOT / "scripts"))
    from compare import pick
    a = {"old_cnn": [50, 50, 50], "cnn_transformer": [60, 60, 60]}
    assert pick(a) == "cnn_transformer"
    assert pick({**a, "heatmap_cross": [70, 70, 59]}) == "cnn_transformer"  # lost one group
    assert pick({**a, "heatmap_cross": [61, 61, 61]}) == "heatmap_cross"
    assert pick({"old_cnn": [50, 50, 50], "cnn_transformer": [60, 49, 60], "two_stream_cross": [55, 55, 55]}) == "old_cnn"


def test_experiment_verdict():
    sys.path.insert(0, str(ROOT / "scripts"))
    from experiment import verdict
    assert verdict([2, 2, 2, 2, 2, -1], 1.0) == "supported"
    assert verdict([6, 6, 1, 1, -1, -1], 1.0) == "inconclusive"  # only 4 of 6
    assert verdict([.5] * 6, 1.0) == "inconclusive"
    assert verdict([-1, 0, 0, 0, 0, 0], 1.0) == "contradicted"


class Direction(torch.nn.Module):
    """Stand-in model: "right" or "left" from which way the right hand moves."""

    def forward(self, x, mask):
        dx = x[..., F_MOTION].reshape(*mask.shape, 80, 2)[:, :, 21:42, 0].sum((1, 2))
        return torch.stack([dx, -dx, torch.zeros_like(dx)], -1)


def live(clips, fps, **options):
    from seespeech.live import LiveRecognizer
    r = LiveRecognizer(Direction(), ["right", "left", "not signing"], **options)
    out, t = [], 0.0
    for clip in clips:
        for frame in clip:
            out.append(r.add(t, frame))
            t += 1 / fps
    return [s for s in out if s]


@pytest.mark.parametrize("fps", [12, 30, 60])
def test_live_reads_a_stream(fps):
    rng = np.random.default_rng(6)
    n = int(1.5 * fps)
    right, left = fake_clip(n, rng, 0), fake_clip(n, rng, 2)
    rest = fake_clip(2 * fps, rng, 0)
    rest[:, 21:42] = np.nan  # hands down
    still = fake_clip(2 * fps, rng, 0)
    still[:, 21:42] = left[-1:, 21:42]  # hand visible, held where the sign ended
    assert live([rest, right, rest, left, still, rest, left], fps) == ["right", "left", "left"]
    assert live([rest, right, rest, right, rest], fps) == ["right", "right"]  # held once each, repeated after a rest
    assert live([rest, still, rest], fps) == []
    assert live([rest, right, rest, left, rest], fps, allowed=["left"]) == ["left"]


def test_kaggle_builder(tmp_path):
    rng = np.random.default_rng(5)
    rows = []
    for i in range(12):
        T = 6 + i
        full = np.full((T, 543, 3), np.nan, np.float32)
        clip = fake_clip(T, rng, i % 2)
        full[:, kaggle_rows(), :2] = clip
        frame = pd.DataFrame({"frame": np.repeat(np.arange(T), 543).astype("int16"),
                              "type": np.tile(np.concatenate([[k] * n for k, n in KAGGLE_PARTS]), T),
                              "landmark_index": np.tile(np.concatenate([np.arange(n) for _, n in KAGGLE_PARTS]), T).astype("int16")})
        frame[["x", "y", "z"]] = full.reshape(-1, 3)
        rel = f"train_landmark_files/{i % 6}/{i}.parquet"
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(tmp_path / rel)
        rows.append((rel, i % 6, i, ["dog", "cat"][i % 2]))
        if i == 3:
            want = clean_clip(clip)
    pd.DataFrame(rows, columns=["path", "participant_id", "sequence_id", "sign"]).to_csv(tmp_path / "train.csv", index=False)
    (tmp_path / "sign_to_prediction_index_map.json").write_text(json.dumps({"cat": 0, "dog": 1}))
    subprocess.run([sys.executable, str(ROOT / "scripts/build_kaggle.py"), str(tmp_path), str(tmp_path / "c.npz"),
                    "--workers", "2"], check=True)
    c = Clips(tmp_path / "c.npz")
    assert c.names == ["cat", "dog"] and c.label[:4].tolist() == [1, 0, 1, 0]
    s, n = int(c.start[3]), int(c.length[3])
    assert np.allclose(c.points[s:s + n].numpy(), want[0]) and (c.hand_ok[s:s + n].numpy() == want[1]).all()


def test_popsign_clips_are_chosen_and_cut_like_kaggle(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from fetch_popsign import add, choose, trim
    rows = [("train", f"{s}-cat-2023_01_{d:02d}_10_00_00.000-0.mp4", 1.0) for s in ("aa", "bb", "zz") for d in range(1, 21)]
    few = choose(rows, ["aa", "bb"], 8)
    assert len(few) == len(set(few)) == 16 and not any(r[1].startswith("zz") for r in few)
    assert few[0] == rows[0] and few[7] == rows[19]  # first and last recording included
    assert len(choose(rows, ["aa", "bb"], 0)) == 40
    p = fake_clip(30, np.random.default_rng(1))
    p[:10, 21:42] = p[20:, 21:42] = np.nan
    assert len(trim(p)) == 10 and np.array_equal(trim(p), p[10:20], equal_nan=True)
    p[:18, 21:42] = np.nan
    assert np.array_equal(trim(p), p[14:20], equal_nan=True)  # 2 frames with a hand: 6 frames kept
    p[:, :42] = np.nan
    assert trim(p) is None
    add(tmp_path / "cat.npz", ["a-cat-1"], [p])
    add(tmp_path / "cat.npz", ["b-cat-1", "b-cat-2"], [p[:5], p[:0]])
    d = np.load(tmp_path / "cat.npz")
    assert list(d["names"]) == ["a-cat-1", "b-cat-1", "b-cat-2"] and list(d["length"]) == [30, 5, 0] and len(d["points"]) == len(d["hand_ok"]) == 35
