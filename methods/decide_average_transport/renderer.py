"""Planned signs -> motion on a frame-aligned time line (regression).

Every frame receives its own sign and its position inside that sign, so the network never has to find out which sign belongs to
which frame. What the sentence cannot tell is told to the network in training: how clearly every sign is signed in the clip
(`clear`), and who signs. A new sentence asks for clear signs, and is the mean over all signers (`restore`).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import Block, Cross, smooth, time_features

POSE = 133
LEFT, RIGHT = slice(30, 75), slice(75, 120)  # hand channels of the SOKE vector
ARM = [[3 * j + k for j in js for k in range(3)] for js in ((1, 4, 6, 8), (2, 5, 7, 9))]  # collar, shoulder, elbow, wrist


def layout(log_dur: Tensor, item_mask: Tensor, frames: Tensor, size: int):
    """log-durations scaled to the clip length -> start and end of every item, item index of every frame, frame mask"""
    d = log_dur.float().exp() * item_mask
    e = (d.cumsum(1) / d.sum(1, keepdim=True) * frames[:, None]).round().long()
    a = torch.cat((torch.zeros_like(e[:, :1]), e[:, :-1]), 1)
    e = torch.maximum(e, a + 1)
    fr = torch.arange(size, device=d.device)[None].expand(len(frames), -1).contiguous()
    i = torch.searchsorted(a.masked_fill(~item_mask, 10**6).contiguous(), fr, right=True) - 1
    return a, e, torch.minimum(i.clamp_min(0), item_mask.sum(1, keepdim=True) - 1), fr < frames[:, None]


def mlp(size: int, d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(size, d), nn.GELU(), nn.Linear(d, d))


class Renderer(nn.Module):
    """item encoder -> durations -> frame-aligned condition -> transformer on 2-frame steps -> pose

    text    width of the states of the frozen language model. Every planned sign gets the states of its own word in the sentence, so
            that rare words have a meaning, too; with `read` every block also reads the whole sentence
    signers number of training signers; one more index, `hidden`, stands for a signer who is not told
    shapes  number of classes of hand shapes per hand
    draws   ablation: the same network as a flow that draws one motion of the sentence from noise. It also sees the motion on its way
            and the time of the flow, and its first 135 outputs are the end of the way
    output  [B,T,133 + 2 + 24 + 2 shapes]: signing pose, probability (logit) that each hand is out of sight, rest pose of both arms,
            scores of the hand shapes, see `split`
    """

    def __init__(self, signs: int, text: int, signers: int = 1, d: int = 512, layers: int = 8, heads: int = 8, drop: float = 0.1, shapes: int = 64, read: bool = True, draws: bool = False):
        super().__init__()
        self.d, self.unknown, self.hidden, self.shapes, self.reads = d, signs, signers, shapes, read
        self.name = nn.Embedding(signs + 1, d)  # last row: a sign without an entry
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
        self.post = nn.Sequential(nn.GELU(), nn.Conv1d(d, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, POSE + 26 + 2 * shapes, 5, padding=2))
        for z in (self.item[-1], self.post[-1]):
            nn.init.zeros_(z.weight)
            nn.init.zeros_(z.bias)

    def read(self, states: Tensor, mask: Tensor, frames: Tensor, own: Tensor):
        """sentence states [B,L,D] -> memory for the blocks, with token positions stretched over the clip, and the meaning of every
        planned sign (own [B,K,L]: weights of its tokens)"""
        t, k = self.tin(states), torch.arange(states.shape[1], device=states.device)[None].expand(len(states), -1)
        for b in self.tenc:
            t = b(t, mask, k)
        return (t, mask, (k + 0.5) / mask.sum(1, keepdim=True) * frames[:, None] / 2), self.meaning(own.to(t.dtype) @ t)

    def encode(self, sign: Tensor, clear: Tensor, guess: Tensor, mask: Tensor, who: Tensor, meaning: Tensor) -> tuple[Tensor, Tensor]:
        """sign [B,K] indices, clear [B,K] how clearly each is signed, guess [B,K] 1 if the sign is planned and was not looked for in the
        clip, who [B] signer -> item states, log-durations"""
        h = self.name(sign) + self.sig(who)[:, None] + self.item(torch.stack((clear, clear.clamp_min(1e-3).log() / 3, guess), -1))
        h = h + F.pad(meaning, (0, 0, 0, h.shape[1] - meaning.shape[1]))
        pos = torch.arange(sign.shape[1], device=sign.device)[None].expand(len(sign), -1)
        for b in self.enc:
            h = b(h, mask, pos)
        return h, self.dur(h)[..., 0]

    @staticmethod
    def phases(a: Tensor, e: Tensor, i: Tensor) -> Tensor:
        """where every frame lies inside its own sign: relative, absolute and periodic features [B,T,20]"""
        t = torch.arange(i.shape[1], device=i.device)[None].expand(len(i), -1)
        lo, hi = a.gather(1, i).float(), e.gather(1, i).float()
        n = (hi - lo).clamp_min(1)
        p, s, r = ((t + 0.5 - lo) / n).clamp(-0.5, 1.5)[..., None], (t - lo)[..., None], (hi - t)[..., None]
        k = torch.arange(1, 5, device=i.device) * math.pi
        n = n[..., None]
        return torch.cat((p, 1 - p, s / 25, r / 25, n.log() / 3, (p * k).sin(), (p * k).cos(), (s * k / 25).sin(), (n * k / 100).cos()[..., :3]), -1)

    def forward(self, h: Tensor, a: Tensor, e: Tensor, i: Tensor, mask: Tensor, who: Tensor, text, x: Tensor | None = None, t: Tensor | None = None) -> Tensor:
        """item states on the time line a, e, i, mask (see `layout`), signer [B], text from `read` -> output; x [B,T,135], t [B]: motion
        on its way and time of the flow, if the network `draws`"""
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
        return self.post(self.up(y.transpose(1, 2))[..., :n] + skip).transpose(1, 2)

    def split(self, y: Tensor) -> tuple[Tensor, Tensor]:
        """output -> pose with the states of the arms [B,T,159], scores of the hand shapes [B,T,2,K]"""
        return y[..., : POSE + 26], y[..., POSE + 26 :].unflatten(-1, (2, self.shapes))


def relatives(nets: list[Renderer]) -> nn.ModuleList:
    """renderers of several corpora with the layers of the first; each keeps its own signs and signers"""
    for net in nets[1:]:
        for name, layer in nets[0].named_children():
            if name not in ("name", "sig"):
                setattr(net, name, layer)
    return nn.ModuleList(nets)


def restore(outputs: list[Tensor], weights: list[float], mask: Tensor) -> Tensor:
    """weighted mean of the outputs for several signers, stretched around its mean over the clip to the amplitude of one of them"""
    y = sum(w * z for w, z in zip(weights, outputs))
    if len(outputs) < 2:
        return y
    m = mask[..., None].float()
    n = m.sum(1, keepdim=True)

    def stat(z):
        c = (z * m).sum(1, keepdim=True) / n
        return c, ((z - c) ** 2 * m).sum(1, keepdim=True) / n

    c, v = stat(y)
    one = sum(w * stat(z)[1] for w, z in zip(weights, outputs))
    x = c + (y - c) * (one.sqrt() / v.sqrt().clamp_min(1e-3)).clamp(1, 2)
    return torch.cat((x[..., :POSE], y[..., POSE : POSE + 2], x[..., POSE + 2 :]), -1)  # probabilities are not stretched


def resting(y: Tensor, flat: Tensor) -> Tensor:
    """raw output -> [...,133] with both arms in the predicted rest pose and both hands in `flat`"""
    x = y[..., :POSE].clone()
    x[..., 30:120] = flat[30:120].to(x.dtype)
    for s in (0, 1):
        x[..., ARM[s]] = y[..., POSE + 2 + 12 * s : POSE + 14 + 12 * s].to(x.dtype)
    return x


def lowered(gone: Tensor, mask: Tensor, move: int = 5) -> Tensor:
    """weight of the rest pose [B,T,2]: 1 wherever the hand is out of sight, falling to 0 over the frames around"""
    k = move // 2
    return smooth(F.max_pool1d(gone.transpose(1, 2), 2 * k + 1, 1, k).transpose(1, 2), mask, move) if k else gone


def settle(y: Tensor, mask: Tensor, flat: Tensor, cut: float | Tensor | None = 0.5, move: int = 5) -> tuple[Tensor, Tensor]:
    """raw output -> pose [B,T,133] and [B,T,2], 1 where a hand is out of sight

    A hand is out of sight where its probability is above `cut` (one number, or one per hand), and its arm follows the rest pose: it
    is already down when the hand goes and comes up after the hand is back, over `move` frames. cut None: the poses are mixed by the
    probability instead of deciding.
    """
    p = y[..., POSE : POSE + 2].float().sigmoid() * mask[..., None]
    gone, x = p if cut is None else (p > cut).float(), y[..., :POSE].clone()
    r, down = resting(y, flat), gone if cut is None else lowered(gone, mask, move)
    for s in (0, 1):
        x[..., ARM[s]] = (1 - down[..., s, None]) * x[..., ARM[s]] + down[..., s, None] * r[..., ARM[s]]
    return x, gone


def export(x: Tensor, gone: Tensor, frames: list[int], flat: Tensor) -> list:
    """pose and state of the hands -> list of [n,133] arrays; a hand out of sight takes the constant pose of the references"""
    x = x.clone()
    for s, u in enumerate((LEFT, RIGHT)):
        x[..., u] = (1 - gone[..., s, None]) * x[..., u] + gone[..., s, None] * flat[u].to(x.dtype)
    return [x[b, :n].float().cpu().numpy() for b, n in enumerate(frames)]
