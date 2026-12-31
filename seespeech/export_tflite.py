"""Convert a trained run into the file Kaggle asl-signs wants.

    python -m seespeech.export_tflite --run runs/final --out submission.zip      # needs tensorflow

The model file takes raw "inputs" (frames, 543, 3) and returns "outputs" (250 probabilities), so the clean-up,
features and heatmaps are rebuilt here in TensorFlow. tests/test_export.py checks they give the PyTorch answers.
Kaggle runs one clip at a time, so there is no padding and no mask.
"""
import argparse
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from .clean import MAX_GAP
from .landmarks import KAGGLE_ROWS, L_SHOULDER, POSE_SLICE, R_SHOULDER, kaggle_rows


# ------------------------------------------------------------ clean_clip() and features()
def shift(x, k, fill):
    """Move x by k frames along time (k > 0: later), filling with a constant."""
    pad = tf.fill(tf.concat([[abs(k)], tf.shape(x)[1:]], 0), tf.constant(fill, x.dtype))
    joined = tf.concat([pad, x], 0) if k > 0 else tf.concat([x, pad], 0)
    return joined[:tf.shape(x)[0]] if k > 0 else joined[abs(k):]


def median(x):
    """np.median over the first axis."""
    n = tf.shape(x)[0]
    order = tf.transpose(tf.math.top_k(tf.transpose(x), k=n, sorted=True).values)
    return (order[(n - 1) // 2] + order[n // 2]) / 2


def clean(xy):
    """(T, 80, 2) with NaN -> points (T, 80, 2), hand_ok (T, 2) as floats."""
    seen = tf.cast(tf.reduce_all(tf.equal(xy, xy), -1), tf.float32)  # NaN is never equal to itself
    val = tf.where(tf.equal(xy, xy), xy, tf.zeros_like(xy)) * seen[..., None]
    far = float(MAX_GAP + 1)
    before, after = tf.fill(tf.shape(seen), far), tf.fill(tf.shape(seen), far)
    left, right = tf.zeros_like(val), tf.zeros_like(val)
    for k in range(MAX_GAP, 0, -1):  # nearest seen frame on each side, at most MAX_GAP away
        s, v = shift(seen, k, 0.0), shift(val, k, 0.0)
        before, left = tf.where(s > 0, float(k), before), tf.where(s[..., None] > 0, v, left)
        s, v = shift(seen, -k, 0.0), shift(val, -k, 0.0)
        after, right = tf.where(s > 0, float(k), after), tf.where(s[..., None] > 0, v, right)
    fill = tf.cast(before + after - 1 <= MAX_GAP, tf.float32) * (1 - seen)
    w = (before / (before + after))[..., None]
    val = val + fill[..., None] * (left * (1 - w) + right * w)
    seen = seen + fill

    both = seen[:, R_SHOULDER] * seen[:, L_SHOULDER] > 0

    def from_shoulders():
        rows = tf.where(both)[:, 0]
        r, l = tf.gather(val[:, R_SHOULDER], rows), tf.gather(val[:, L_SHOULDER], rows)
        return tf.concat([median((r + l) / 2), median(tf.sqrt(tf.reduce_sum((r - l) ** 2, -1, keepdims=True)))], 0)

    def from_anything():
        flat, ok = tf.reshape(val, [-1, 2]), tf.reshape(seen, [-1]) > 0
        flat = tf.concat([tf.gather(flat, tf.where(ok)[:, 0]), tf.zeros([1, 2])], 0)  # never empty
        some = tf.reduce_any(ok)
        real = flat[:tf.maximum(tf.shape(flat)[0] - 1, 1)]
        width = 2 * tf.sqrt(tf.reduce_mean((real - tf.reduce_mean(real)) ** 2))
        return tf.concat([median(real), [tf.where(some, width, 1.0)]], 0)

    c = tf.cond(tf.reduce_any(both), from_shoulders, from_anything)
    points = (val - c[:2]) / tf.maximum(c[2], 1e-3) * seen[..., None]
    hand_ok = tf.stack([tf.reduce_min(seen[:, 0:21], 1), tf.reduce_min(seen[:, 21:42], 1)], 1)
    return points, hand_ok


def features(points, hand_ok):
    T = tf.shape(points)[0]
    present = tf.cast(tf.reduce_any(tf.not_equal(points, 0.0), -1), tf.float32)
    ok = tf.concat([tf.tile(hand_ok[:, :1], [1, 21]), tf.tile(hand_ok[:, 1:], [1, 21]), tf.ones([T, 38])], 1) * present
    points = points * ok[..., None]
    motion = tf.concat([tf.zeros([1, 80, 2]),
                        (points[1:] - points[:-1]) * (ok[1:] * ok[:-1])[..., None]], 0)
    hands = tf.reshape(points[:, :42], [-1, 2, 21, 2])
    local = hands - hands[:, :, :1]
    size = tf.sqrt(tf.reduce_mean(tf.reduce_sum(local ** 2, -1), -1))[..., None, None]
    local = local / tf.maximum(size, 1e-3) * hand_ok[..., None, None]
    return points, motion, local, 1 - hand_ok


def heatmaps(points, local, hand_ok, blur):
    """-> (T, 32, 32, 8), channels last."""
    def draw(p, weight, half, sigma):
        grid = tf.constant(np.linspace(-half, half, 32), tf.float32)
        gx = tf.exp(-(p[..., 0:1] - grid) ** 2 / (2 * sigma ** 2)) * weight[..., None]
        gy = tf.exp(-(p[..., 1:2] - grid) ** 2 / (2 * sigma ** 2))
        return tf.matmul(gy, gx, transpose_a=True)

    T = tf.shape(points)[0]
    body = points[:, POSE_SLICE]
    w = [tf.tile(hand_ok[:, k:k + 1], [1, 21]) for k in (0, 1)]
    maps = [draw(body, tf.cast(tf.reduce_any(tf.not_equal(body, 0.0), -1), tf.float32), 2.2, .15) / 1.5]
    maps += [draw(points[:, 21 * k:21 * k + 21], w[k], 2.2, .15) / 8 for k in (0, 1)]
    near = local - tf.reduce_mean(local, 2, keepdims=True)
    maps += [draw(near[:, k], w[k], 1.6, .13) / 3 for k in (0, 1)]
    maps = tf.stack(maps, -1)
    if blur:
        total, weight = maps, tf.ones([T, 1, 1, 1])
        for k in (1, 2):
            g = float(np.exp(-k ** 2 / 2))
            one = tf.ones([T, 1, 1, 1])
            for d in (k, -k):
                total, weight = total + g * shift(maps, d, 0.0), weight + g * shift(one, d, 0.0)
        maps = total / weight
    scene = maps[..., :3]
    inner = tf.cast((tf.range(T) > 0) & (tf.range(T) < T - 1), tf.float32)[:, None, None, None]
    change = (shift(scene, -1, 0.0) - shift(scene, 1, 0.0)) * inner
    return tf.concat([maps, change * 2], -1)


# ------------------------------------------------------------ layers, reading PyTorch weights by name
class Net:
    def __init__(self, state, config):
        self.w = {k: v.detach().cpu().float().numpy() for k, v in state.items() if v.ndim or "num_batches" not in k}
        self.c = config

    def has(self, k):
        return k in self.w

    def linear(self, k, x):
        y = tf.matmul(x, self.w[k + ".weight"].T)
        return y + self.w[k + ".bias"] if self.has(k + ".bias") else y

    def bn(self, k, x):
        scale = self.w[k + ".weight"] / np.sqrt(self.w[k + ".running_var"] + 1e-5)
        return x * scale + (self.w[k + ".bias"] - self.w[k + ".running_mean"] * scale)

    def ln(self, k, x):
        m = tf.reduce_mean(x, -1, keepdims=True)
        v = tf.reduce_mean((x - m) ** 2, -1, keepdims=True)
        return (x - m) / tf.sqrt(v + 1e-5) * self.w[k + ".weight"] + self.w[k + ".bias"]

    def attention(self, k, x, other=None):
        D = self.w[k + ".q.weight"].shape[0]
        H = 4
        split = lambda z: tf.transpose(tf.reshape(z, [-1, H, D // H]), [1, 0, 2])
        q, kv = self.linear(k + ".q", x), self.linear(k + ".kv", x if other is None else other)
        a = tf.nn.softmax(tf.matmul(split(q), split(kv[:, :D]), transpose_b=True) * (D // H) ** -0.5)
        return self.linear(k + ".out", tf.reshape(tf.transpose(tf.matmul(a, split(kv[:, D:])), [1, 0, 2]), [-1, D]))

    def conv_block(self, k, x):
        silu = lambda z: z * tf.sigmoid(z)
        f = self.w[k + ".conv.weight"]  # (C, 1, kernel)
        h = silu(self.linear(k + ".expand", x))
        h = tf.concat([tf.zeros([f.shape[2] - 1, f.shape[0]]), h], 0)[None, None]
        h = tf.nn.depthwise_conv2d(h, f.transpose(1, 2, 0)[..., None], [1, 1, 1, 1], "VALID")[0, 0]
        h = self.bn(k + ".norm", h)
        e = tf.reduce_mean(h, 0)[None, None, :, None]
        e = tf.nn.conv2d(tf.pad(e, [[0, 0], [0, 0], [2, 2], [0, 0]]), self.w[k + ".eca.weight"].transpose(1, 2, 0)[..., None], 1, "VALID")
        return x + self.linear(k + ".project", h * tf.sigmoid(e[0, 0, :, 0]))

    def transformer_block(self, k, x):
        x = x + self.attention(k + ".attn", self.bn(k + ".n1", x))
        h = self.linear(k + ".ff.0", self.bn(k + ".n2", x))
        return x + self.linear(k + ".ff.2", h * tf.sigmoid(h))

    def encoder(self, k, x):
        i = 0
        while self.has(f"{k}.blocks.{i}.n1.weight") or self.has(f"{k}.blocks.{i}.eca.weight"):
            b = f"{k}.blocks.{i}"
            x = self.conv_block(b, x) if self.has(b + ".eca.weight") else self.transformer_block(b, x)
            i += 1
        return x

    def stem(self, k, x):
        return self.bn(k + ".norm", self.linear(k + ".lin", x))

    def heat_stem(self, k, maps):
        T = tf.shape(maps)[0]
        maps = maps[::2]

        def cnn(name, h):
            for i in range(3):
                f = self.w[f"{k}.{name}.{i}.0.weight"].transpose(2, 3, 1, 0)
                h = tf.nn.conv2d(tf.pad(h, [[0, 0], [1, 1], [1, 1], [0, 0]]), f, 2, "VALID")
                size, ch = h.shape[1], f.shape[-1]
                g = tf.reshape(h, [-1, size * size, 8, ch // 8])  # group norm
                g = tf.transpose(g, [0, 2, 1, 3])
                g = tf.reshape(g, [-1, 8, size * size * (ch // 8)])
                m = tf.reduce_mean(g, -1, keepdims=True)
                g = (g - m) / tf.sqrt(tf.reduce_mean((g - m) ** 2, -1, keepdims=True) + 1e-5)
                g = tf.transpose(tf.reshape(g, [-1, 8, size * size, ch // 8]), [0, 2, 1, 3])
                h = tf.reshape(g, [-1, size, size, ch]) * self.w[f"{k}.{name}.{i}.1.weight"] + self.w[f"{k}.{name}.{i}.1.bias"]
                h = h * tf.sigmoid(h)
            return tf.transpose(h, [0, 3, 1, 2])

        scene = tf.concat([maps[..., 0:3], maps[..., 5:8]], -1)
        h = tf.reshape(tf.concat([cnn("scene", scene), cnn("close", maps[..., 3:5])], 1), [-1, 128 * 16])
        h = self.ln(k + ".norm", self.linear(k + ".out", h))
        t = tf.range(T)
        return (tf.gather(h, t // 2) + tf.gather(h, tf.minimum(t + 1, T - 1) // 2)) / 2

    def __call__(self, points, hand_ok):
        points, motion, local, missing = features(points, hand_ok)
        flat = lambda z, n: tf.reshape(z, [-1, n])
        P, M, L = flat(points, 160), flat(motion, 160), flat(local, 84)
        everything = tf.concat([P, M, L, missing], -1)
        name = self.c["model"]
        if name == "old_cnn":
            x = everything
            for i in range(5):
                f = self.w[f"convs.{i}.weight"].transpose(2, 1, 0)[None]
                x = tf.nn.conv2d(tf.pad(x[None, None], [[0, 0], [0, 0], [7, 7], [0, 0]]), f, 1, "VALID")[0, 0]
                x = tf.nn.relu(self.bn(f"norms.{i}", x + self.w[f"convs.{i}.bias"]))
            return self.linear("out", tf.reduce_mean(x, 0, keepdims=True))[0]
        if name == "cnn_transformer":
            x = self.encoder("enc", self.stem("stem", everything))
        elif name in ("two_stream_concat", "two_stream_cross", "heatmap_concat", "heatmap_cross", "heatmap_noblur"):
            if name.startswith("heatmap"):
                a = self.stem("stem_a", everything)
                b = self.heat_stem("stem_b", heatmaps(points, local, hand_ok, name != "heatmap_noblur"))
            else:
                a = self.stem("stem_a", tf.concat([P, M], -1))
                b = self.stem("stem_b", tf.concat([L, missing], -1))
            a, b = self.encoder("enc_a", a), self.encoder("enc_b", b)
            if name.endswith("cross"):
                na, nb = self.ln("norm_a", a), self.ln("norm_b", b)
                a, b = a + self.attention("a_reads_b", na, nb), b + self.attention("b_reads_a", nb, na)
            x = tf.concat([a, b], -1)
        else:
            raise SystemExit(f"no TensorFlow version of {name} yet")
        return self.linear("head.out", tf.reduce_mean(self.linear("head.top", x), 0, keepdims=True))[0]


class Submission(tf.Module):
    """runs: one or more checkpoints; several are averaged."""

    def __init__(self, states):
        super().__init__()
        self.nets = [Net(s["model"], s["config"]) for s in states]
        self.max_len = states[0]["config"]["max_len"]

    @tf.function(input_signature=[tf.TensorSpec([None, KAGGLE_ROWS, 3], tf.float32, name="inputs")])
    def __call__(self, inputs):
        points, ok = clean(tf.gather(inputs, kaggle_rows().astype(np.int32), axis=1)[..., :2])
        n = tf.shape(points)[0]  # same even resampling as Clips.batch
        m = tf.minimum(n, self.max_len)
        step = tf.cast(n - 1, tf.float32) / tf.cast(tf.maximum(m - 1, 1), tf.float32)
        at = tf.minimum(tf.cast(tf.round(tf.cast(tf.range(m), tf.float32) * step), tf.int32), n - 1)
        points, ok = tf.gather(points, at), tf.gather(ok, at)
        prob = [tf.nn.softmax(net(points, ok)[None])[0] for net in self.nets]
        return {"outputs": tf.add_n(prob) / len(prob)}


def convert(states):
    module = Submission(states)
    c = tf.lite.TFLiteConverter.from_concrete_functions([module.__call__.get_concrete_function()], module)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.target_spec.supported_types = [tf.float16]
    return c.convert()


def main(argv=None):
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="+", required=True, help="several runs are averaged")
    p.add_argument("--out", type=Path, default=Path("submission.zip"))
    a = p.parse_args(argv)
    data = convert([torch.load(Path(r) / "last.pt", map_location="cpu", weights_only=True) for r in a.run])
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("model.tflite", data)
    print(f"{a.out}: model.tflite is {len(data) / 1e6:.1f} MB (limit 40)")


if __name__ == "__main__":
    main()
