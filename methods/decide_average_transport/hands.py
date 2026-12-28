"""Hand shape as a choice.

The mean of two hand shapes is a half-open hand that nobody signs with. So the renderer also gives, for every frame and
hand, the probability of each class of a code book of real hands, and one class is shown.

Always the likeliest class is right most often, but frequent shapes then come up too often, and the hands are not those of real
signing. The choice here is right most often among all that show every shape as often as real signers do: an optimal transport from
frames to shapes with the probability as gain, which is for a class what the transport of the mean is for a movement. Its dual is
one price per shape, `prices`, found once on renderings of training sentences; afterwards every frame takes the shape whose
probability is best after its price.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .layers import smooth
from .renderer import LEFT, RIGHT


def prices(gain: Tensor, share: Tensor, rounds: int = 600) -> Tensor:
    """gain [N,K] of every class in every frame, share [K] how often each has to be chosen -> price [K]: argmax(gain - price) chooses them
    so often, and no other choice with these shares has a larger total gain"""
    top = gain.topk(2).values
    rate, price, best, off = (top[:, 0] - top[:, 1]).mean(), torch.zeros_like(share), None, 9.0
    for it in range(rounds):
        now = torch.bincount((gain - price).argmax(-1), minlength=len(share)) / len(gain)
        if (d := float((now - share).abs().sum())) < off:
            best, off = price.clone(), d
        price += rate / (1 + it / 40) * ((now + 1e-4) / (share + 1e-4)).log()
    return best - best.mean()


def settled(k: Tensor, seen: Tensor, width: int, classes: int) -> Tensor:
    """class per frame and hand [T,2] -> the most frequent one among the frames within a window of `width` in which the hand is seen
    [T,2]; a tie keeps the class of the frame itself"""
    if width <= 1:
        return k
    n = (F.one_hot(k, classes) * seen[..., None]).float().flatten(1).T[None]
    n = (width * F.avg_pool1d(n, width, 1, width // 2)).round()[0].T.unflatten(1, (2, classes))
    return torch.where(n.gather(-1, k[..., None])[..., 0] >= n.amax(-1), k, n.argmax(-1))


class HandShapes:
    """per hand: centre [2,K,60] finger joints seen from the palm, pose [2,K,45] finger channels of a real frame near it"""

    def __init__(self, joints, k: int = 0, state: dict | None = None, device: str = "cpu"):
        self.joints, self.k = joints, k
        if state:
            self.centre, self.pose, self.inside = (state[n].to(device) for n in ("centre", "pose", "inside"))
            self.k = self.centre.shape[1]

    def state(self) -> dict:
        return dict(centre=self.centre.cpu(), pose=self.pose.cpu(), inside=self.inside.cpu())

    def points(self, x: Tensor) -> Tensor:
        """[...,133] -> [...,2,60] joints of both hands from the wrist, the arms held in one pose"""
        still = torch.zeros_like(x)
        still[..., 30:120] = x[..., 30:120]
        return self.joints(still)[1][..., 1:, :].flatten(-2)

    @torch.no_grad()
    def fit(self, x: Tensor, ok: Tensor, seed: int = 0, frames: int = 100_000, rounds: int = 25) -> HandShapes:
        """k-means on frames x [N,133] in which the hand was found, ok [N,2]"""
        gen, out = torch.Generator().manual_seed(seed), []
        for s, u in enumerate((LEFT, RIGHT)):
            ids = ok[:, s].nonzero()[:, 0]
            ids = ids[torch.randperm(len(ids), generator=gen)[:frames].to(ids.device)]
            z = torch.cat([self.points(x[q])[:, s] for q in ids.split(8192)])
            c = z[:1]  # k-means++
            d = (z - c).pow(2).sum(-1)
            while len(c) < min(self.k, len(z)):
                c = torch.cat((c, z[torch.multinomial(d.cpu() + 1e-9, 1, generator=gen).to(z.device)]))
                d = torch.minimum(d, (z - c[-1:]).pow(2).sum(-1))
            for _ in range(rounds):
                own = torch.cat([torch.cdist(q, c).argmin(1) for q in z.split(65536)])
                n = torch.bincount(own, minlength=len(c)).clamp_min(1)
                c = torch.where(torch.bincount(own, minlength=len(c))[:, None] > 0, torch.zeros_like(c).index_add_(0, own, z) / n[:, None], c)
            d = torch.cat([torch.cdist(q, c) for q in z.split(65536)])
            out.append((c, x[ids[d.argmin(0)]][:, u], d.min(1).values.pow(2).mean()))
        self.centre, self.pose, self.inside = (torch.stack(v) for v in zip(*out))
        return self

    @torch.no_grad()
    def fit_score(self, x: Tensor) -> Tensor:
        """[B,T,133] -> [B,T,2,K], 0 for a frame at the centre of a class, about -1 at the usual distance inside a class"""
        p = self.points(x)
        return -torch.stack([torch.cdist(p[..., s, :].flatten(0, -2), self.centre[s]).pow(2).view(*p.shape[:-2], -1) / self.inside[s] for s in (0, 1)], -2)

    def classes(self, x: Tensor) -> Tensor:
        """[N,133] -> [N,2]"""
        return torch.cat([self.fit_score(q).argmax(-1) for q in x.split(8192)])

    def fingers(self, k: Tensor, seen: Tensor) -> Tensor:
        """class of every frame and hand k [B,T,2] -> its finger channels [B,T,90] where the hand is seen [B,T,2], else 0

        The fingers move from shape to shape in about 5 frames.
        """
        return torch.cat([smooth(smooth(self.pose[s][k[..., s]], seen[..., s], 5), seen[..., s], 3) for s in (0, 1)], -1)
