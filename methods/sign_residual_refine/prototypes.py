"""The usual way to make a sign, on the sign's own clock, as the point from which the flow starts.

V23 starts from noise that says nothing. Here every sign has a prototype [phases, latent]: the mean of its uses in the
training clips after each use is brought to the same number of phases. Laid out on the time line of the plan, the prototypes
are the start of the flow, which then only has to carry the usual form to the form in this sentence.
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
    at = lambda q: flat.gather(1, (own * p + q)[..., None].expand(-1, -1, d))  # noqa: E731
    return torch.lerp(at(lo), at(hi), (x - lo)[..., None].to(flat.dtype)) * tok[..., None]


class Uses:
    """all uses of all signs in the training clips; `without` gives the prototypes that a clip did not help to make"""

    def __init__(self, ys: list[Tensor], plans: list[list], book: SignBook, phases: int = 6):
        sign, use, self.at = [], [], [0]
        for y, q in zip(ys, plans):
            B = book.batch([[g for g, *_ in q]], [np.array([z[1:] for z in q]).reshape(-1, 2)])
            s, c = B["sign"][0], B["cut"][0] * len(y)
            keep = (s != RARE) & (c[:, 1] - c[:, 0] >= 0.25)
            sign.append(s[keep])
            use.append(read_phases(y.float(), c[keep, 0], c[keep, 1], phases))
            self.at.append(self.at[-1] + int(keep.sum()))
        self.sign, self.use = torch.cat(sign), torch.cat(use)
        self.sum = torch.zeros(len(book), phases, self.use.shape[-1]).index_add_(0, self.sign, self.use)
        self.n = torch.bincount(self.sign, minlength=len(book)).float()

    def mean(self) -> Tensor:
        """one more use at the mean of all motion (0) steadies the signs with few uses; a sign without uses gets that mean"""
        return self.sum / (self.n + 1)[:, None, None]

    def without(self, clips: list[int], sign: Tensor) -> Tensor:
        """sign [B,K] -> [B,K,phases,D], the uses of clip b taken out of row b"""
        sign = sign.cpu()
        s, n = self.sum[sign], self.n[sign]
        for b, i in enumerate(clips):
            u, v = self.at[i], self.at[i + 1]
            same = (sign[b][:, None] == self.sign[None, u:v]).float()
            s[b] -= torch.einsum("kj,jpd->kpd", same, self.use[u:v])
            n[b] -= same.sum(1)
        return s / (n + 1)[..., None, None]
