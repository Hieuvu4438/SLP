"""The usual way to make a sign, on the sign's own clock, as the point from which the flow starts.

V23 starts from noise that says nothing. Here every sign has a prototype [phases, latent]: the mean of its uses in the
training clips after each use is brought to the same number of phases. Laid out on the time line of the plan, the prototypes
are the start of the flow, which then only has to carry the usual form to the form in this sentence.

A word of the sentence is not always signed, and its place in the clip is a guess. With evidence (how much surer a grounding
network is of the word in this clip than in clips without it, see docs/04) the sure uses make the prototype.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from .plans import RARE, SignBook


def read_phases(y: Tensor, start: Tensor, end: Tensor, phases: int) -> Tensor:
    """y [T,D], windows [N] in tokens -> [N,phases,D], read at the middle of every phase"""
    u = (torch.arange(phases, device=y.device) + 0.5) / phases
    t = (start[:, None] + (end - start)[:, None] * u - 0.5).clamp(0, len(y) - 1)
    a = t.floor().long()
    b = (a + 1).clamp(max=len(y) - 1)
    return torch.lerp(y[a], y[b], (t - a)[..., None].to(y.dtype))


def lay_out(proto: Tensor, own: Tensor, start: Tensor, end: Tensor, tok: Tensor) -> Tensor:
    """prototypes [B,K,phases,D] of the items on the tokens [B,M] that they own -> [B,M,D]"""
    b, _, p, d = proto.shape
    a, e = start.gather(1, own), end.gather(1, own)
    m = torch.arange(tok.shape[1], device=tok.device)[None] + 0.5
    x = (((m - a) / (e - a).clamp_min(0.25)).clamp(0, 1) * p - 0.5).clamp(0, p - 1)
    lo = x.floor().long()
    hi = (lo + 1).clamp(max=p - 1)
    flat = proto.reshape(b, -1, d)
    at = lambda q: flat.gather(1, (own * p + q)[..., None].expand(-1, -1, d))
    return torch.lerp(at(lo), at(hi), (x - lo)[..., None].to(flat.dtype)) * tok[..., None]


def bridge(proto: Tensor, sign: Tensor, gap: int | None) -> Tensor:
    """proto [B,K,phases,D] of the items `sign` [B,K]: the way between two signs starts as a straight line from the last phase
    of the one before to the first phase of the one after; no gap entry, no change"""
    if gap is None:
        return proto
    p = proto.shape[2]
    u = ((torch.arange(p, device=proto.device) + 0.5) / p)[None, None, :, None].to(proto.dtype)
    before, after = proto.roll(1, 1)[:, :, -1:], proto.roll(-1, 1)[:, :, :1]
    return torch.where((sign == gap)[..., None, None].to(proto.device), torch.lerp(before.expand_as(proto), after.expand_as(proto), u.expand_as(proto)), proto)


class Uses:
    """all uses of all signs in the training clips; `without` gives the prototypes that a clip did not help to make"""

    def __init__(self, ys: list[Tensor], plans: list[list], book: SignBook, phases: int = 6, evidence: list[list[float]] | None = None):
        """evidence: a z score for every item of every plan; a use then counts with max(z, 0)^2, on average 1 for every sign"""
        sign, use, weight, self.at = [], [], [], [0]
        for i, (y, q) in enumerate(zip(ys, plans, strict=True)):
            B = book.batch([[g for g, *_ in q]], [np.array([z[1:] for z in q]).reshape(-1, 2)])
            s, c = B["sign"][0], B["cut"][0] * len(y)
            keep = (s != RARE) & (c[:, 1] - c[:, 0] >= 0.25)
            sign.append(s[keep])
            use.append(read_phases(y.float(), c[keep, 0], c[keep, 1], phases))
            z = torch.ones(len(s)) if evidence is None else torch.tensor([1.0, *evidence[i], 1.0])  # the rest before and after counts
            weight.append((z.clamp_min(0) ** 2 + 1e-3)[keep] if evidence is not None else z[keep])
            self.at.append(self.at[-1] + int(keep.sum()))
        self.sign, self.use, w = torch.cat(sign), torch.cat(use), torch.cat(weight)
        self.n = torch.bincount(self.sign, minlength=len(book)).float()
        self.weight = w * (self.n / torch.zeros(len(book)).index_add_(0, self.sign, w).clamp_min(1e-9))[self.sign]
        self.sum = torch.zeros(len(book), phases, self.use.shape[-1]).index_add_(0, self.sign, self.use * self.weight[:, None, None])

    def mean(self) -> Tensor:
        """one more use at the mean of all motion (0) steadies the signs with few uses; a sign without uses gets that mean"""
        return self.sum / (self.n + 1)[:, None, None]

    def without(self, clips: list[int], sign: Tensor) -> Tensor:
        """sign [B,K] -> [B,K,phases,D], the uses of clip b taken out of row b"""
        sign = sign.cpu()
        s, n = self.sum[sign], self.n[sign]
        for b, i in enumerate(clips):
            u, v = self.at[i], self.at[i + 1]
            same = (sign[b][:, None] == self.sign[None, u:v]).float() * self.weight[u:v]
            s[b] -= torch.einsum("kj,jpd->kpd", same, self.use[u:v])
            n[b] -= same.sum(1)
        return s / (n.clamp_min(0) + 1)[..., None, None]
