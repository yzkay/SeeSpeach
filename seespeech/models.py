"""Candidate models. All take (features (B, T, 406), mask (B, T)) and return (B, n_classes) logits,
and none of them lets padded frames influence the answer."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .clean import F_HANDS, F_MISSING, F_MOTION, F_POINTS, N_FEATURES
from .landmarks import POSE_SLICE


class MaskedBatchNorm(nn.BatchNorm1d):
    """Batch norm over real frames only; padding would drag the statistics toward zero.
    Written with sums instead of picking frames, so every shape stays fixed, as TPUs need."""

    def forward(self, x, mask):
        m = mask[..., None].float()
        z = x.float() * m
        if self.training:
            n = m.sum().clamp_min(2)
            mean = z.sum((0, 1)) / n
            var = ((z - mean).square() * m).sum((0, 1)) / n
            with torch.no_grad():
                self.running_mean.lerp_(mean.detach(), self.momentum)
                self.running_var.lerp_(var.detach() * n / (n - 1), self.momentum)
                self.num_batches_tracked += 1
        else:
            mean, var = self.running_mean, self.running_var
        out = (z - mean) / (var + self.eps).sqrt() * self.weight + self.bias
        return (out * m).to(x.dtype)


def masked_mean(x, mask):
    m = mask[..., None].to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp_min(1)


def drop_path(x, p, training):
    if not training or p == 0:
        return x
    keep = torch.rand(len(x), 1, 1, device=x.device) >= p
    return x * keep / (1 - p)


class ConvBlock(nn.Module):
    """Conv block of the 1st-place Kaggle solution: expand, causal depthwise conv, channel attention, project."""

    def __init__(self, dim, kernel=17, drop=0.2):
        super().__init__()
        self.kernel, self.drop = kernel, drop
        self.expand = nn.Linear(dim, dim * 2)
        self.conv = nn.Conv1d(dim * 2, dim * 2, kernel, groups=dim * 2, bias=False)
        self.norm = MaskedBatchNorm(dim * 2, momentum=0.05)
        self.eca = nn.Conv1d(1, 1, 5, padding=2, bias=False)
        self.project = nn.Linear(dim * 2, dim)

    def forward(self, x, mask):
        h = F.silu(self.expand(x)) * mask[..., None]
        h = self.conv(F.pad(h.transpose(1, 2), (self.kernel - 1, 0))).transpose(1, 2)
        h = self.norm(h, mask)
        h = h * self.eca(masked_mean(h, mask)[:, None]).sigmoid()
        return x + drop_path(self.project(h), self.drop, self.training)


class Attention(nn.Module):
    """Multi-head attention; self-attention by default, cross-attention when given another stream."""

    def __init__(self, dim, heads=4, drop=0.2):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.q, self.kv = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim * 2, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, mask, other=None):
        B, T, D = x.shape
        split = lambda z: z.view(B, T, self.heads, -1).transpose(1, 2)
        k, v = self.kv(x if other is None else other).chunk(2, -1)
        h = F.scaled_dot_product_attention(split(self.q(x)), split(k), split(v), attn_mask=mask[:, None, None],
                                           dropout_p=self.drop if self.training else 0.0)
        return self.out(h.transpose(1, 2).reshape(B, T, D))


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads=4, expand=2, drop=0.2):
        super().__init__()
        self.drop = drop
        self.n1, self.n2 = MaskedBatchNorm(dim, momentum=0.05), MaskedBatchNorm(dim, momentum=0.05)
        self.attn = Attention(dim, heads, drop)
        self.ff = nn.Sequential(nn.Linear(dim, dim * expand, bias=False), nn.SiLU(),
                                nn.Linear(dim * expand, dim, bias=False))

    def forward(self, x, mask):
        x = x + drop_path(self.attn(self.n1(x, mask), mask), self.drop, self.training)
        return x + drop_path(self.ff(self.n2(x, mask)), self.drop, self.training)


class ConformerBlock(nn.Module):
    def __init__(self, dim, heads=4, kernel=17, drop=0.2):
        super().__init__()
        ff = lambda: nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.SiLU(), nn.Dropout(drop),
                                   nn.Linear(dim * 4, dim), nn.Dropout(drop))
        self.f1, self.f2, self.drop = ff(), ff(), drop
        self.n1, self.attn = nn.LayerNorm(dim), Attention(dim, heads, drop)
        self.n2, self.gate = nn.LayerNorm(dim), nn.Linear(dim, dim * 2)
        self.conv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.bn, self.project, self.n3 = MaskedBatchNorm(dim), nn.Linear(dim, dim), nn.LayerNorm(dim)

    def forward(self, x, mask):
        d = lambda z: F.dropout(z, self.drop, self.training)
        x = x + 0.5 * self.f1(x)
        x = x + d(self.attn(self.n1(x), mask))
        h = F.glu(self.gate(self.n2(x)), -1) * mask[..., None]
        h = self.bn(self.conv(h.transpose(1, 2)).transpose(1, 2), mask)
        x = x + d(self.project(F.silu(h)))
        return self.n3(x + 0.5 * self.f2(x))


class Encoder(nn.Module):
    """stages x (3 conv blocks + 1 Transformer block), or 2 Conformer blocks per stage."""

    def __init__(self, dim, stages=2, kind="cnn_transformer", drop=0.2):
        super().__init__()
        if kind == "cnn_transformer":
            stage = lambda: [ConvBlock(dim, drop=drop) for _ in range(3)] + [TransformerBlock(dim, drop=drop)]
        elif kind == "conformer":
            stage = lambda: [ConformerBlock(dim, drop=drop) for _ in range(2)]
        else:
            raise ValueError(kind)
        self.blocks = nn.ModuleList(b for _ in range(stages) for b in stage())

    def forward(self, x, mask):
        for b in self.blocks:
            x = b(x, mask)
        return x


class Stem(nn.Module):
    def __init__(self, n_in, dim):
        super().__init__()
        self.lin, self.norm = nn.Linear(n_in, dim, bias=False), MaskedBatchNorm(dim, momentum=0.05)

    def forward(self, x, mask):
        return self.norm(self.lin(x), mask)


# ---------------------------------------------------------------- heatmaps
def draw(points, weight, lo, hi, sigma, size=32):
    """Draw (N, T, P, 2) points as Gaussian blobs -> (N, T, size, size)."""
    grid = torch.linspace(lo, hi, size, device=points.device, dtype=points.dtype)
    gx = torch.exp(-(points[..., 0, None] - grid) ** 2 / (2 * sigma ** 2)) * weight[..., None]
    gy = torch.exp(-(points[..., 1, None] - grid) ** 2 / (2 * sigma ** 2))
    return torch.einsum("ntpx,ntpy->ntyx", gx, gy)


def heatmaps(x, mask, blur=True):
    """features -> (N, T, 8, 32, 32): body, left hand and right hand maps cleaned by a blur in time,
    a close-up of each hand, and how the three whole-scene maps change over 2 frames."""
    N, T = mask.shape
    pts = x[..., F_POINTS].view(N, T, 80, 2)
    local = x[..., F_HANDS].view(N, T, 2, 21, 2)
    hand_ok = ((x[..., F_MISSING] < 0.5) & mask[..., None]).to(x.dtype)
    m = mask.to(x.dtype)
    body = pts[:, :, POSE_SLICE]
    w = [hand_ok[:, :, k, None].expand(N, T, 21) for k in (0, 1)]
    maps = [draw(body, (body != 0).any(-1).to(x.dtype) * m[..., None], -2.2, 2.2, .15) / 1.5]
    maps += [draw(pts[:, :, 21 * k:21 * k + 21], w[k], -2.2, 2.2, .15) / 8 for k in (0, 1)]
    # Wrist-centred hands; shift so the hand itself, not the wrist, is in the middle.
    near = local - local.mean(3, keepdim=True)
    maps += [draw(near[:, :, k], w[k], -1.6, 1.6, .13) / 3 for k in (0, 1)]
    maps = torch.stack(maps, 2)
    # Blur over 5 frames, ignoring padding.
    k = torch.exp(-torch.arange(-2, 3, device=x.device, dtype=x.dtype) ** 2 / 2)
    lag = torch.arange(T, device=x.device)
    lag = lag[:, None] - lag[None]
    band = torch.where(lag.abs() <= (2 if blur else 0), k[(lag + 2).clamp(0, 4)], torch.zeros((), device=x.device, dtype=x.dtype))
    band = band[None] * m[:, None]
    band = band / band.sum(-1, keepdim=True).clamp_min(1e-6)
    maps = (band @ maps.flatten(2)).view(N, T, 5, 32, 32) * m[..., None, None, None]
    change = torch.zeros_like(maps[:, :, :3])
    if T > 2:
        both = (m[:, 2:] * m[:, :-2])[..., None, None, None]
        change[:, 1:-1] = (maps[:, 2:, :3] - maps[:, :-2, :3]) * both
    return torch.cat([maps, change * 2], 2)


class HeatStem(nn.Module):
    """Small 2D CNN on every second frame's heatmaps, stretched back to one vector per frame."""

    def __init__(self, dim, blur=True):
        super().__init__()
        self.blur, self.fixed_shapes = blur, False  # fixed_shapes: also run padded frames, for TPUs
        conv = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.GroupNorm(8, o), nn.SiLU())
        cnn = lambda i: nn.Sequential(conv(i, 24), conv(24, 48), conv(48, 64))
        self.scene, self.close = cnn(6), cnn(2)
        self.out, self.norm = nn.Linear(128 * 16, dim), nn.LayerNorm(dim)

    def forward(self, x, mask):
        T = mask.shape[1]
        with torch.no_grad():
            maps = heatmaps(x, mask, self.blur)[:, ::2]
        half = mask[:, ::2]
        h = maps.flatten(0, 1) if self.fixed_shapes else maps[half]  # normally real frames only
        h = torch.cat([self.scene(h[:, [0, 1, 2, 5, 6, 7]]), self.close(h[:, 3:5])], 1).flatten(1)
        h = self.norm(self.out(F.dropout(h, 0.3, self.training)))
        if self.fixed_shapes:
            z = h.view(*half.shape, -1) * half[..., None]
        else:
            z = h.new_zeros(*half.shape, h.shape[-1])
            z[half] = h
        t = torch.arange(T, device=x.device)
        a = t // 2
        b = torch.where((t + 1).clamp_max(T - 1) // 2 == a, a, a + 1)  # odd frames average their neighbours
        b_ok = half[:, b]
        mean = torch.where(b_ok[..., None], (z[:, a] + z[:, b]) / 2, z[:, a])
        return mean * mask[..., None]


# ---------------------------------------------------------------- full models
class Head(nn.Module):
    def __init__(self, dim, n_classes, drop):
        super().__init__()
        self.top, self.drop, self.out = nn.Linear(dim, dim * 2), nn.Dropout(drop), nn.Linear(dim * 2, n_classes)

    def forward(self, x, mask):
        return self.out(self.drop(masked_mean(self.top(x), mask)))


class OldCNN(nn.Module):
    """CNN_Final from legacy/model.ipynb on the new 406-number input: five conv layers, kernel 15.
    Two changes from the original: padded frames are left out, and batch norm keeps a slow running
    average (the notebook's momentum=0.95 means "almost only the last batch" in PyTorch)."""

    def __init__(self, n_classes, head_drop=0.5, **_):
        super().__init__()
        w = [N_FEATURES, 256, 256, 256, 256, 512]
        self.convs = nn.ModuleList(nn.Conv1d(w[i], w[i + 1], 15, padding=7) for i in range(5))
        self.norms = nn.ModuleList(MaskedBatchNorm(w[i + 1], momentum=0.05) for i in range(5))
        self.drop, self.out = nn.Dropout(head_drop), nn.Linear(512, n_classes)

    def forward(self, x, mask):
        for conv, norm in zip(self.convs, self.norms):
            x = conv((x * mask[..., None]).transpose(1, 2)).transpose(1, 2)
            x = F.dropout(F.relu(norm(x, mask)), 0.15, self.training)
        return self.out(self.drop(masked_mean(x, mask)))


class OneStream(nn.Module):
    def __init__(self, n_classes, dim=192, stages=2, encoder="cnn_transformer", drop=0.2, head_drop=0.5):
        super().__init__()
        self.stem = Stem(N_FEATURES, dim)
        self.enc = Encoder(dim, stages, encoder, drop)
        self.head = Head(dim, n_classes, head_drop)

    def forward(self, x, mask):
        return self.head(self.enc(self.stem(x, mask), mask), mask)


class TwoStream(nn.Module):
    """second="hands": body-frame points + close-up hand points.
    second="heatmap": all the point features + heatmaps drawn from the same points.
    second="points": all the point features in both streams, the control for "is it just a second stream?"."""

    def __init__(self, n_classes, second="hands", cross=False, blur=True, dim=128, stages=2, encoder="cnn_transformer",
                 drop=0.2, head_drop=0.5):
        super().__init__()
        self.second, self.cross, self.drop = second, cross, drop
        if second == "hands":
            self.stem_a, self.stem_b = Stem(320, dim), Stem(86, dim)
        elif second == "points":
            self.stem_a, self.stem_b = Stem(N_FEATURES, dim), Stem(N_FEATURES, dim)
        else:
            self.stem_a, self.stem_b = Stem(N_FEATURES, dim), HeatStem(dim, blur)
        self.enc_a, self.enc_b = (Encoder(dim, stages, encoder, drop) for _ in range(2))
        if cross:
            self.norm_a, self.norm_b = nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.a_reads_b, self.b_reads_a = Attention(dim, drop=drop), Attention(dim, drop=drop)
        self.head = Head(dim * 2, n_classes, head_drop)

    def forward(self, x, mask):
        if self.second == "hands":
            a = torch.cat([x[..., F_POINTS], x[..., F_MOTION]], -1)
            b = torch.cat([x[..., F_HANDS], x[..., F_MISSING]], -1)
        else:
            a = b = x
        a = self.enc_a(self.stem_a(a, mask), mask)
        b = self.enc_b(self.stem_b(b, mask), mask)
        if self.cross:
            na, nb = self.norm_a(a), self.norm_b(b)
            a, b = (a + drop_path(self.a_reads_b(na, mask, nb), self.drop, self.training),
                    b + drop_path(self.b_reads_a(nb, mask, na), self.drop, self.training))
        return self.head(torch.cat([a, b], -1), mask)


MODELS = {
    "old_cnn": OldCNN,
    "cnn_transformer": OneStream,
    "conformer": lambda n, **k: OneStream(n, **{"encoder": "conformer", **k}),
    "two_stream_concat": TwoStream,
    "two_stream_cross": lambda n, **k: TwoStream(n, cross=True, **k),
    "heatmap_concat": lambda n, **k: TwoStream(n, second="heatmap", **k),
    "heatmap_cross": lambda n, **k: TwoStream(n, second="heatmap", cross=True, **k),
    # Controls, only for experiments
    "points_twice": lambda n, **k: TwoStream(n, second="points", **k),
    "heatmap_noblur": lambda n, **k: TwoStream(n, second="heatmap", blur=False, **k),
}


def build(name, n_classes, fixed_shapes=False, **options):
    model = MODELS[name](n_classes, **options)
    for m in model.modules():
        if isinstance(m, HeatStem):
            m.fixed_shapes = fixed_shapes
    return model
