"""Articulator-factored kinematic renderer with 6D continuous rotations and wrist-to-hand coupling.

Supports `repr="6d"` (continuous 6D rotations for 41 SMPL-X joints, averaged across signers in 6D
before Gram-Schmidt projection onto SO(3)) and `repr="aa"` (direct SOKE 133-D axis-angle, for
controlled Stage-2 ablations on existing renderers).
"""

from __future__ import annotations

import math

import torch
from slp import geometry as G
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import Block, Cross, smooth, time_features

POSE = 133
N_JOINTS = 41
POSE_6D = N_JOINTS * 6 + 10  # 246 rotation-6D + 10 face expression = 256
LEFT, RIGHT = slice(30, 75), slice(75, 120)
ARM_JOINTS = ((1, 4, 6, 8), (2, 5, 7, 9))  # collar, shoulder, elbow, wrist among the 41 feature joints
ARM = [[3 * j + k for j in js for k in range(3)] for js in ARM_JOINTS]
ARM_6D = [[6 * j + k for j in js for k in range(6)] for js in ARM_JOINTS]


def layout(log_dur: Tensor, item_mask: Tensor, frames: Tensor, size: int):
    d = log_dur.float().exp() * item_mask
    e = (d.cumsum(1) / d.sum(1, keepdim=True) * frames[:, None]).round().long()
    a = torch.cat((torch.zeros_like(e[:, :1]), e[:, :-1]), 1)
    e = torch.maximum(e, a + 1)
    fr = torch.arange(size, device=d.device)[None].expand(len(frames), -1).contiguous()
    i = torch.searchsorted(a.masked_fill(~item_mask, 10**6).contiguous(), fr, right=True) - 1
    return a, e, torch.minimum(i.clamp_min(0), item_mask.sum(1, keepdim=True) - 1), fr < frames[:, None]


def mlp(size: int, d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(size, d), nn.GELU(), nn.Linear(d, d))


class PoseCodec(nn.Module):
    """Differentiable conversion between 6D joint deltas (+ expr) and SOKE 133-D features / rotation matrices."""

    def __init__(self, feat_mean: Tensor, feat_std: Tensor, hand_mean: Tensor):
        super().__init__()
        self.register_buffer("feat_mean", feat_mean.float())
        self.register_buffer("feat_std", feat_std.float())
        self.register_buffer("hand_mean", hand_mean.float())
        mean_aa = feat_mean[:123].float().view(N_JOINTS, 3) + hand_mean.float()
        base_6d = G.matrix_to_6d(G.aa_to_matrix(mean_aa))  # [41, 6]
        self.register_buffer("base_6d", base_6d)

    def to_rotmats_and_expr(self, y_6d: Tensor) -> tuple[Tensor, Tensor]:
        """y_6d [..., 256] (delta 6D around dataset mean + normalized expr) -> R [..., 41, 3, 3], raw_expr [..., 10]."""
        r6 = y_6d[..., : N_JOINTS * 6].float().unflatten(-1, (N_JOINTS, 6)) + self.base_6d
        R = G.rotation_6d_to_matrix(r6)
        raw_expr = y_6d[..., N_JOINTS * 6 : POSE_6D].float() * self.feat_std[123:] + self.feat_mean[123:]
        return R, raw_expr

    def to_soke(self, y_6d: Tensor) -> Tensor:
        """y_6d [..., 256] -> normalized SOKE features [..., 133]."""
        R, _ = self.to_rotmats_and_expr(y_6d)
        aa = G.matrix_to_aa(R) - self.hand_mean
        norm_aa = (aa.flatten(-2) - self.feat_mean[:123]) / self.feat_std[:123]
        return torch.cat((norm_aa, y_6d[..., N_JOINTS * 6 : POSE_6D].float()), -1)

    def from_soke_to_6d(self, x: Tensor) -> Tensor:
        """Normalized SOKE features [..., 133] -> delta 6D + normalized expr [..., 256]."""
        raw = x.float() * self.feat_std + self.feat_mean
        aa = raw[..., :123].unflatten(-1, (N_JOINTS, 3)) + self.hand_mean
        r6 = G.matrix_to_6d(G.aa_to_matrix(aa)) - self.base_6d
        return torch.cat((r6.flatten(-2), x[..., 123:].float()), -1)


class FactoredHead(nn.Module):
    """Articulator-factored head: trunk+arms first, then left/right hands conditioned on arm/wrist state."""

    def __init__(self, d: int, shapes: int, rep: str):
        super().__init__()
        self.rep, self.shapes = rep, shapes
        c = 6 if rep == "6d" else 3
        self.arm_ch, self.hand_ch = 10 * c, 15 * c
        self.rest_ch = 8 * c  # 2 arms x 4 joints
        self.face_ch = c + 10
        h = d // 2
        self.arm_trunk = nn.Sequential(nn.GELU(), nn.Conv1d(d, d, 5, padding=2), nn.GELU())
        self.arm_out = nn.Conv1d(d, self.arm_ch + 2 + self.rest_ch, 5, padding=2)
        self.arm_ctx = nn.Conv1d(d, h, 3, padding=1)
        self.lhand = nn.Sequential(nn.Conv1d(d + h, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, self.hand_ch + shapes, 5, padding=2))
        self.rhand = nn.Sequential(nn.Conv1d(d + h, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, self.hand_ch + shapes, 5, padding=2))
        self.face = nn.Sequential(nn.GELU(), nn.Conv1d(d, h, 5, padding=2), nn.GELU(), nn.Conv1d(h, self.face_ch, 5, padding=2))
        for m in (self.arm_out, self.lhand[-1], self.rhand[-1], self.face[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, z: Tensor) -> Tensor:
        """z [B,d,T] -> [B,T, pose_dim + 2 + rest_dim + 2*shapes]."""
        ha = self.arm_trunk(z)
        arm_all = self.arm_out(ha)
        arm = arm_all[:, : self.arm_ch]
        gone = arm_all[:, self.arm_ch : self.arm_ch + 2]
        rest = arm_all[:, self.arm_ch + 2 :]
        ctx = torch.cat((z, self.arm_ctx(ha)), 1)
        lh = self.lhand(ctx)
        rh = self.rhand(ctx)
        fc = self.face(z)
        pose = torch.cat((arm, lh[:, : self.hand_ch], rh[:, : self.hand_ch], fc), 1)
        shapes = torch.cat((lh[:, self.hand_ch :], rh[:, self.hand_ch :]), 1)
        return torch.cat((pose, gone, rest, shapes), 1).transpose(1, 2)


class Renderer(nn.Module):
    def __init__(self, signs: int, text: int, signers: int = 1, d: int = 512, layers: int = 8, heads: int = 8, drop: float = 0.1,
                 shapes: int = 64, read: bool = True, draws: bool = False, rep: str = "6d", factored_head: bool = True):
        super().__init__()
        self.d, self.unknown, self.hidden, self.shapes, self.reads = d, signs, signers, shapes, read
        self.rep, self.factored_head = rep, factored_head
        self.pose_dim = POSE_6D if rep == "6d" else POSE
        self.rest_dim = 48 if rep == "6d" else 24
        self.name = nn.Embedding(signs + 1, d)
        self.sig, self.item = nn.Embedding(signers + 1, d), mlp(3, d)
        self.enc = nn.ModuleList([Block(d, heads, drop=drop) for _ in range(3)])
        self.dur = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.phase = mlp(20, d)
        self.stem, self.down = nn.Conv1d(d, d, 5, padding=2), nn.Conv1d(d, d, 4, 2, 1)
        self.tin = nn.Sequential(nn.LayerNorm(text), nn.Linear(text, d))
        self.tenc = nn.ModuleList([Block(d, heads, drop=drop) for _ in range(2)])
        self.meaning = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        blocks = [Block(d, heads, cond=d, drop=drop) for _ in range(layers)]
        self.blocks = nn.ModuleList([Cross(b, d, heads, drop) for b in blocks] if read else blocks)
        self.up = nn.ConvTranspose1d(d, d, 4, 2, 1)
        self.way = nn.ModuleList([nn.Conv1d(POSE + 2, d, 5, padding=2), mlp(128, d)]) if draws else None
        if factored_head and not draws:
            self.post = FactoredHead(d, shapes, rep)
        else:
            out_dim = (POSE + 26 + 2 * shapes) if (draws or rep == "aa") else (self.pose_dim + 2 + self.rest_dim + 2 * shapes)
            self.post = nn.Sequential(nn.GELU(), nn.Conv1d(d, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, out_dim, 5, padding=2))
            nn.init.zeros_(self.post[-1].weight)
            nn.init.zeros_(self.post[-1].bias)
        nn.init.zeros_(self.item[-1].weight)
        nn.init.zeros_(self.item[-1].bias)

    def read(self, states: Tensor, mask: Tensor, frames: Tensor, own: Tensor):
        t, k = self.tin(states), torch.arange(states.shape[1], device=states.device)[None].expand(len(states), -1)
        for b in self.tenc:
            t = b(t, mask, k)
        return (t, mask, (k + 0.5) / mask.sum(1, keepdim=True) * frames[:, None] / 2), self.meaning(own.to(t.dtype) @ t)

    def encode(self, sign: Tensor, clear: Tensor, guess: Tensor, mask: Tensor, who: Tensor, meaning: Tensor) -> tuple[Tensor, Tensor]:
        h = self.name(sign) + self.sig(who)[:, None] + self.item(torch.stack((clear, clear.clamp_min(1e-3).log() / 3, guess), -1))
        h = h + F.pad(meaning, (0, 0, 0, h.shape[1] - meaning.shape[1]))
        pos = torch.arange(sign.shape[1], device=sign.device)[None].expand(len(sign), -1)
        for b in self.enc:
            h = b(h, mask, pos)
        return h, self.dur(h)[..., 0]

    @staticmethod
    def phases(a: Tensor, e: Tensor, i: Tensor) -> Tensor:
        t = torch.arange(i.shape[1], device=i.device)[None].expand(len(i), -1)
        lo, hi = a.gather(1, i).float(), e.gather(1, i).float()
        n = (hi - lo).clamp_min(1)
        p, s, r = ((t + 0.5 - lo) / n).clamp(-0.5, 1.5)[..., None], (t - lo)[..., None], (hi - t)[..., None]
        k = torch.arange(1, 5, device=i.device) * math.pi
        n = n[..., None]
        return torch.cat((p, 1 - p, s / 25, r / 25, n.log() / 3, (p * k).sin(), (p * k).cos(), (s * k / 25).sin(), (n * k / 100).cos()[..., :3]), -1)

    def forward(self, h: Tensor, a: Tensor, e: Tensor, i: Tensor, mask: Tensor, who: Tensor, text, x: Tensor | None = None, t: Tensor | None = None) -> Tensor:
        b, n = i.shape
        z = (h.gather(1, i[..., None].expand(-1, -1, self.d)) + self.phase(self.phases(a, e, i))).transpose(1, 2)
        m = mask[:, None].float()
        if self.way:
            z = z + self.way[0](x.transpose(1, 2) * m)
        skip = (z + F.gelu(self.stem(z * m))) * m
        y = self.down(skip).transpose(1, 2)
        half = (F.max_pool1d(m, 2, ceil_mode=True)[:, 0] > 0)[:, : y.shape[1]]
        pos, c = torch.arange(y.shape[1], device=y.device)[None].expand(b, -1), self.sig(who) + (self.way[1](time_features(t)) if self.way else 0)
        for k in self.blocks:
            y = k(y, half, pos, c, text) if self.reads else k(y, half, pos, c)
        feat = self.up(y.transpose(1, 2))[..., :n] + skip
        return self.post(feat) if isinstance(self.post, FactoredHead) else self.post(feat).transpose(1, 2)

    def split(self, y: Tensor) -> tuple[Tensor, Tensor]:
        cut = self.pose_dim + 2 + self.rest_dim
        return y[..., :cut], y[..., cut:].unflatten(-1, (2, self.shapes))


def restore(outputs: list[Tensor], weights: list[float], mask: Tensor, pose_dim: int = POSE) -> Tensor:
    """Weighted mean over signers with single-signer temporal amplitude restored (probabilities unchanged)."""
    y = sum(w * z for w, z in zip(weights, outputs))
    if len(outputs) < 2:
        return y
    m = mask[..., None].float()
    n = m.sum(1, keepdim=True).clamp_min(1.0)

    def stat(z):
        c = (z * m).sum(1, keepdim=True) / n
        return c, ((z - c) ** 2 * m).sum(1, keepdim=True) / n

    c, v = stat(y)
    one = sum(w * stat(z)[1] for w, z in zip(weights, outputs))
    x = c + (y - c) * (one.sqrt() / v.sqrt().clamp_min(1e-3)).clamp(1, 2)
    return torch.cat((x[..., :pose_dim], y[..., pose_dim : pose_dim + 2], x[..., pose_dim + 2 :]), -1)


def to_soke_pack(y: Tensor, codec: PoseCodec | None) -> Tensor:
    """Convert raw renderer split output [B,T,pose_dim+2+rest_dim] into SOKE [B,T,159] (active, gone, resting arms)."""
    if codec is None:
        return y
    active = codec.to_soke(y[..., :POSE_6D])
    gone = y[..., POSE_6D : POSE_6D + 2]
    rest_6d = y[..., POSE_6D + 2 : POSE_6D + 50]
    rest_full = y[..., :POSE_6D].clone()
    for s in (0, 1):
        rest_full[..., ARM_6D[s]] = rest_6d[..., 24 * s : 24 * (s + 1)]
    rest_soke = codec.to_soke(rest_full)
    return torch.cat((active, gone, rest_soke[..., ARM[0]], rest_soke[..., ARM[1]]), -1)


def resting(y: Tensor, flat: Tensor) -> Tensor:
    """SOKE pack [...,159] -> [...,133] with both arms in predicted rest pose and hands in `flat`."""
    x = y[..., :POSE].clone()
    x[..., 30:120] = flat[30:120].to(x.dtype)
    for s in (0, 1):
        x[..., ARM[s]] = y[..., POSE + 2 + 12 * s : POSE + 14 + 12 * s].to(x.dtype)
    return x


def lowered(gone: Tensor, mask: Tensor, move: int = 5) -> Tensor:
    k = move // 2
    return smooth(F.max_pool1d(gone.transpose(1, 2), 2 * k + 1, 1, k).transpose(1, 2), mask, move) if k else gone


def settle(y: Tensor, mask: Tensor, flat: Tensor, cut: float | Tensor | None = None, move: int = 5) -> tuple[Tensor, Tensor]:
    """SOKE pack [B,T,159] -> pose [B,T,133] and hand-out-of-sight probability/mask [B,T,2]."""
    p = y[..., POSE : POSE + 2].float().sigmoid() * mask[..., None]
    gone, x = p if cut is None else (p > cut).float(), y[..., :POSE].clone()
    r, down = resting(y, flat), gone if cut is None else lowered(gone, mask, move)
    for s in (0, 1):
        x[..., ARM[s]] = (1 - down[..., s, None]) * x[..., ARM[s]] + down[..., s, None] * r[..., ARM[s]]
    return x, gone


def export(x: Tensor, gone: Tensor, frames: list[int], flat: Tensor) -> list:
    x = x.clone()
    for s, u in enumerate((LEFT, RIGHT)):
        x[..., u] = (1 - gone[..., s, None]) * x[..., u] + gone[..., s, None] * flat[u].to(x.dtype)
    return [x[b, :n].float().cpu().numpy() for b, n in enumerate(frames)]
