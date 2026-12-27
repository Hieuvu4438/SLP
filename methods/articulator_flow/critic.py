"""A critic that knows how people move, not what they say.

The error of the benchmark is lowest for a motion in the middle of all likely ones: half closed hands and short ways. No person moves like
that, and a small network tells such a motion from a real one at a glance. In the last phase a network of this kind learns next to the
generator, and what it holds against a motion is the second term of the loss: one term for being right, one for being human (the trade-off
of Blau and Michaeli, arXiv 1711.06077). It looks at some two seconds of 3D motion at a time: at arms and palms, at each hand, and at all
of them together. It is not shown the sentence, so it cannot say what to sign, and not where the signer sits, which no sentence tells.
Real motion is shown to it through the codec, so that it does not ask for what the codec cannot draw, and both are smoothed over a
quarter of a second, so that it does not ask for the shaking of the pose estimates.
Loss: relativistic pairs with zero-centred gradient penalties on both sides (Huang et al., arXiv 2501.05441).
"""

from __future__ import annotations

import random
from collections import deque

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SEEN = dict(arms=("arms", "palms"), left=("left",), right=("right",), whole=("arms", "palms", "left", "right"))


def smooth(x: Tensor, m: Tensor) -> Tensor:
    """[B,S,C]: every state with half of its weight on the two beside it (states are 80 ms apart; nothing is left of a shaking from one
    to the next); at the ends of the clip the state itself stands in for the missing one"""
    near = [torch.where(k > 0, v, x) for v, k in ((F.pad(x[:, :-1], (0, 0, 1, 0)), F.pad(m[:, :-1], (0, 0, 1, 0))), (F.pad(x[:, 1:], (0, 0, 0, 1)), F.pad(m[:, 1:], (0, 0, 0, 1))))]
    return 0.5 * x + 0.25 * (near[0] + near[1])


def views(st: dict[str, Tensor], mask: Tensor) -> dict[str, Tensor]:
    """3D states -> what is judged [B,S,C]: elbows and wrists around their mean place in the clip, the way the palms face, and the
    shape of each hand seen from its palm; all smoothed"""
    m = mask.float()[..., None]
    arms = st["body"][:, :, 3:7].float().flatten(2)
    arms = arms - (arms * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
    x = dict(arms=arms, palms=st["palm_rot"][..., :2].float().flatten(2), left=st["lhand_c"].float().flatten(2), right=st["rhand_c"].float().flatten(2))
    return {k: smooth(v, m) for k, v in x.items()}


class Judge(nn.Module):
    """motion [B,S,C] -> a score for every state from what is around it (29 states)"""

    def __init__(self, channels: int, width: int = 128, reach: tuple[int, ...] = (1, 2, 4)):
        super().__init__()
        self.enter = nn.Conv1d(channels, width, 1)
        self.look = nn.ModuleList(nn.Conv1d(width, width, 5, padding=2 * d, dilation=d) for d in reach)
        self.mix = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in reach)
        self.leave = nn.Conv1d(width, 1, 1)

    def forward(self, x: Tensor, m: Tensor) -> Tensor:
        h = self.enter(x.transpose(1, 2) * m[:, None])
        for f, g in zip(self.look, self.mix):
            h = h + g(F.leaky_relu(f(F.leaky_relu(h, 0.2) * m[:, None]), 0.2))
        return self.leave(F.leaky_relu(h, 0.2))[:, 0]


class Critic(nn.Module):
    def __init__(self, sizes: dict[str, int], penalty: float = 1.0, lr: float = 3e-4, width: int = 128, again: int = 0):
        """again: so many more steps of the critic for each one of the generator, on batches of the last 50 steps: a batch costs the
        critic a hundredth of what it costs the generator (old batches as in Shrivastava et al., arXiv 1612.07828)"""
        super().__init__()
        self.penalty, self.steps, self.again = penalty, 0, again
        self.past, self.pick = deque(maxlen=50), random.Random(0)
        self.judges = nn.ModuleDict({n: Judge(sum(sizes[k] for k in ks), width) for n, ks in SEEN.items()})
        for k, c in sizes.items():
            self.register_buffer(f"mean_{k}", torch.zeros(c))
            self.register_buffer(f"unit_{k}", torch.ones(()))
        self.opt = torch.optim.AdamW(self.judges.parameters(), lr, betas=(0.0, 0.99), weight_decay=0.0)

    @classmethod
    def of(cls, real: list[tuple[dict[str, Tensor], Tensor]], **kw) -> Critic:
        """a new critic; real = 3D states of some real clips with their masks, to put every part into units of its own spread"""
        seen = [views(st, m) for st, m in real]
        x = {k: torch.cat([v[k][m] for v, (_, m) in zip(seen, real)]) for k in seen[0]}
        self = cls({k: v.shape[1] for k, v in x.items()}, **kw).to(x["arms"].device)
        self.opt = torch.optim.AdamW(self.judges.parameters(), self.opt.defaults["lr"], betas=(0.0, 0.99), weight_decay=0.0)
        for k, v in x.items():
            getattr(self, f"mean_{k}").copy_(v.mean(0))
            getattr(self, f"unit_{k}").copy_((v - v.mean(0)).square().mean().sqrt())
        return self

    def look(self, st: dict[str, Tensor], mask: Tensor) -> dict[str, Tensor]:
        return {k: (v - getattr(self, f"mean_{k}")) / getattr(self, f"unit_{k}") for k, v in views(st, mask).items()}

    def scores(self, x: dict[str, Tensor], mask: Tensor) -> Tensor:
        """[judges,B,S]"""
        return torch.stack([f(torch.cat([x[k] for k in SEEN[n]], -1), mask.float()) for n, f in self.judges.items()])

    def learn(self, made: dict[str, Tensor], real: dict[str, Tensor], mask: Tensor) -> float:
        """real motion is to score above generated motion: a step on this batch, then on some earlier ones"""
        now = [{k: v.detach() for k, v in self.look(st, mask).items()} for st in (real, made)], mask
        loss = self.step(*now)
        for _ in range(self.again if self.past else 0):
            self.step(*self.pick.choice(self.past))
        if self.again:
            self.past.append(now)
        self.steps += 1
        return loss

    def step(self, seen: list[dict[str, Tensor]], mask: Tensor) -> float:
        m = mask.float()
        with torch.enable_grad(), torch.autocast(m.device.type, enabled=False):
            x = [{k: v.detach().requires_grad_() for k, v in q.items()} for q in seen]
            r, f = (self.scores(v, mask) for v in x)
            loss = (F.softplus(f - r) * m).sum() / (len(r) * m.sum())
            for v, q in zip(x, (r, f)):
                slope = torch.autograd.grad((q * m).sum(), list(v.values()), create_graph=True)
                loss = loss + self.penalty / 2 * sum((g.square().sum(-1) * m).sum() for g in slope) / (len(r) * m.sum())
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        return float(loss.detach())

    def objection(self, made: dict[str, Tensor], real: dict[str, Tensor], mask: Tensor) -> Tensor:
        """what the generator is to lower: how far its motion scores below the real one"""
        m = mask.float()
        with torch.autocast(m.device.type, enabled=False):
            with torch.no_grad():
                r = self.scores(self.look(real, mask), mask)
            self.judges.requires_grad_(False)
            f = self.scores(self.look(made, mask), mask)
            self.judges.requires_grad_(True)
            return (F.softplus(r - f) * m).sum() / (len(r) * m.sum())

    @torch.no_grad()
    def caught(self, made: dict[str, Tensor], real: dict[str, Tensor], mask: Tensor) -> list[float]:
        """share (%) of the moments at which every judge puts the real motion above the generated one; 50 = it cannot tell"""
        r, f = (self.scores(self.look(st, mask), mask) for st in (real, made))
        return [100 * float((a > b)[mask].float().mean()) for a, b in zip(r, f)]


def with_objection(error: Tensor, objection: Tensor, at: Tensor, share: float) -> tuple[Tensor, float]:
    """the value of the error, but the gradient at the generated latents `at` of error + w * objection, w such that the objection pushes
    `share` times as hard as the error; also w. A fixed weight would depend on how sure the critic is of itself at the moment"""
    a = torch.autograd.grad(error, at, retain_graph=True)[0]
    b = torch.autograd.grad(objection, at)[0]
    w = share * a.norm() / b.norm().clamp_min(1e-12)
    return error.detach() + ((a + w * b).detach() * (at - at.detach())).sum(), float(w)
