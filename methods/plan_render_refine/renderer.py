"""Sign plan -> motion on a frame-aligned time line (regression).

Plan item k = sign, probability given by the planner, predicted duration. Every frame receives its own sign and its
position inside that sign, so the network never has to find out which sign belongs to which frame.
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


class Renderer(nn.Module):
    """item encoder -> durations -> frame-aligned condition -> transformer on 2-frame steps -> pose

    arms   the output holds a second (rest) pose of both arms and the probability of rest: [B,T,133+2+24]
    text   every block also reads the sentence (states of a frozen language model)
    words  every plan item also gets the states of its own word in the sentence, so that rare words have a meaning, too
    shapes number of classes of hand shapes per hand; their scores follow the pose in the output, see `split`
    source extra input channels per frame; used by the flow refiner
    """

    def __init__(self, signs: int, signers: int, d: int = 512, layers: int = 8, heads: int = 8, drop: float = 0.1,
                 arms: bool = True, text: int = 0, words: bool = False, source: int = 0, shapes: int = 0):
        super().__init__()
        self.d, self.arms, self.unknown, self.hidden, self.shapes = d, arms, signs, signers, shapes
        out = POSE + 2 + 24 * arms + 2 * shapes if not source else POSE
        self.emb = nn.Embedding(signs + 1, d)  # last row: unknown sign
        self.sig = nn.Embedding(signers + 1, d)  # last row: hidden signer
        self.conf = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.enc = nn.ModuleList([Block(d, heads, drop=drop) for _ in range(3)])
        self.dur = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.phase = nn.Sequential(nn.Linear(20, d), nn.GELU(), nn.Linear(d, d))
        self.inp = nn.Conv1d(source, d, 5, padding=2) if source else None
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.stem = nn.Conv1d(d, d, 5, padding=2)
        self.down = nn.Conv1d(d, d, 4, 2, 1)
        blocks = [Block(d, heads, cond=d, drop=drop) for _ in range(layers)]
        self.has_text = bool(text)
        if text:
            self.tin = nn.Sequential(nn.LayerNorm(text), nn.Linear(text, d))
            self.tenc = nn.ModuleList([Block(d, heads, drop=drop) for _ in range(2)])
            blocks = [Cross(b, d, heads, drop) for b in blocks]
        self.has_words = words
        if words:
            self.meaning = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.blocks = nn.ModuleList(blocks)
        self.up = nn.ConvTranspose1d(d, d, 4, 2, 1)
        self.post = nn.Sequential(nn.GELU(), nn.Conv1d(d, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, out, 5, padding=2))
        for z in (self.conf[-1], self.post[-1]):
            nn.init.zeros_(z.weight)
            nn.init.zeros_(z.bias)

    def encode(self, sign: Tensor, p: Tensor, mask: Tensor, signer: Tensor, meaning: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """sign [B,K] indices, p [B,K] probability of the planner (0 = item hidden) -> item states, log-durations"""
        h = self.emb(torch.where(p > 0, sign, self.unknown)) + self.sig(signer)[:, None]
        h = h + self.conf(torch.stack((p, p.clamp_min(1e-3).log() / 3), -1))
        if meaning is not None:
            h = h + F.pad(meaning, (0, 0, 0, h.shape[1] - meaning.shape[1]))
        pos = torch.arange(sign.shape[1], device=sign.device)[None].expand(len(sign), -1)
        for b in self.enc:
            h = b(h, mask, pos)
        return h, self.dur(h)[..., 0]

    def read(self, states: Tensor, mask: Tensor, frames: Tensor, own: Tensor | None = None):
        """sentence states [B,L,D] -> memory for the blocks, with token positions stretched over the clip, and the meaning
        of every plan item (own [B,K,L]: weights of its tokens)"""
        t, k = self.tin(states), torch.arange(states.shape[1], device=states.device)[None].expand(len(states), -1)
        for b in self.tenc:
            t = b(t, mask, k)
        memory = t, mask, (k + 0.5) / mask.sum(1, keepdim=True) * frames[:, None] / 2
        return memory, self.meaning(own.to(t.dtype) @ t) if self.has_words and own is not None else None

    def split(self, y: Tensor) -> tuple[Tensor, Tensor | None]:
        """output -> pose with the states of the arms, scores of the hand shapes [B,T,2,K]"""
        if not self.shapes:
            return y, None
        return y[..., : -2 * self.shapes], y[..., -2 * self.shapes :].unflatten(-1, (2, self.shapes))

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

    def forward(self, h: Tensor, a: Tensor, e: Tensor, i: Tensor, mask: Tensor, signer: Tensor, text=None,
                source: Tensor | None = None, t: Tensor | None = None) -> Tensor:
        b, n = i.shape
        z = h.gather(1, i[..., None].expand(-1, -1, self.d)) + self.phase(self.phases(a, e, i))
        z = z.transpose(1, 2)
        if source is not None:
            z = z + self.inp(source.transpose(1, 2))
        m = mask[:, None].float()
        skip = (z + F.gelu(self.stem(z * m))) * m
        y = self.down(skip).transpose(1, 2)
        c = self.sig(signer) + (self.time(time_features(t)) if t is not None else 0)
        half = (F.max_pool1d(m, 2, ceil_mode=True)[:, 0] > 0)[:, : y.shape[1]]
        pos = torch.arange(y.shape[1], device=y.device)[None].expand(b, -1)
        for k in self.blocks:
            y = k(y, half, pos, c, text) if text is not None else k(y, half, pos, c)
        return self.post(self.up(y.transpose(1, 2))[..., :n] + skip).transpose(1, 2)


def resting(y: Tensor, flat: Tensor) -> Tensor:
    """raw output -> [...,133] with both arms in the predicted rest pose, if there is one, and both hands in `flat`"""
    x = y[..., :POSE].clone()
    x[..., 30:120] = flat[30:120].to(x.dtype)
    for s in (0, 1) if y.shape[-1] > POSE + 2 else ():
        x[..., ARM[s]] = y[..., POSE + 2 + 12 * s : POSE + 14 + 12 * s].to(x.dtype)
    return x


def lowered(gone: Tensor, mask: Tensor, move: int = 5) -> Tensor:
    """weight of the rest pose [B,T,2]: 1 wherever the hand is out of sight, falling to 0 over the frames around"""
    k = move // 2
    return smooth(F.max_pool1d(gone.transpose(1, 2), 2 * k + 1, 1, k).transpose(1, 2), mask, move) if k else gone


def settle(y: Tensor, mask: Tensor, flat: Tensor, cut: float | None = 0.2, move: int = 5) -> tuple[Tensor, Tensor]:
    """raw output -> pose [B,T,133] and [B,T,2], 1 where a hand is out of sight

    A hand is out of sight where its probability is above `cut`. With arm states, every arm follows the pose of its state:
    it is already down when the hand goes and comes up after the hand is back, over `move` frames. cut None: poses are
    mixed by the probability instead of deciding.
    """
    p = y[..., POSE : POSE + 2].float().sigmoid() * mask[..., None]
    gone, x = p if cut is None else (p > cut).float(), y[..., :POSE].clone()
    if y.shape[-1] > POSE + 2:
        r, down = resting(y, flat), gone if cut is None else lowered(gone, mask, move)
        for s in (0, 1):
            x[..., ARM[s]] = (1 - down[..., s, None]) * x[..., ARM[s]] + down[..., s, None] * r[..., ARM[s]]
    return x, gone


def slower(y: Tensor, mask: Tensor, hz: float, fps: float = 25.0) -> Tensor:
    """what is slower than `hz` in y [B,T,D], with the mean of the clip: a Gaussian low-pass that halves the amplitude there;
    0 = the mean of the clip alone"""
    m = mask[..., None].float()
    if not hz:
        return (y.float() * m).sum(1, keepdim=True) / m.sum(1, keepdim=True) * m
    s = math.sqrt(2 * math.log(2)) / (2 * math.pi * hz) * fps
    r = math.ceil(3 * s)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=y.device) / s) ** 2)[None, None]
    up, down = (F.conv1d(z.transpose(1, 2).flatten(0, 1)[:, None], k, padding=r).view(len(z), -1, z.shape[1]) for z in (y.float() * m, m))
    return (up / down.clamp_min(1e-6)).transpose(1, 2) * m


def export(x: Tensor, gone: Tensor, frames: list[int], flat: Tensor) -> list:
    """pose and state of the hands -> list of [n,133] arrays; a hand out of sight takes the constant pose of the references"""
    x = x.clone()
    for s, u in enumerate((LEFT, RIGHT)):
        x[..., u] = (1 - gone[..., s, None]) * x[..., u] + gone[..., s, None] * flat[u].to(x.dtype)
    return [x[b, :n].float().cpu().numpy() for b, n in enumerate(frames)]
