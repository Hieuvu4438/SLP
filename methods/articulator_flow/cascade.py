"""Kinematic cascade flow: the language model drafts, a flow over the articulators finishes.

V23 sends one token per moment, holding the whole person, six times through the language model, and starts from noise that it
then ignores. Here the language model runs once: it settles what is signed and when, and gives a draft. A small transformer
with one stream each for body and face, wrists, left hand and right hand carries the draft to the motion. The streams have
clocks of their own, along the chain of the arm: the body settles first, then the wrists, then the hands, so that a hand is
shaped where it is already placed. After every step all streams see the 3D body that they make together.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .codec import _apply_rope, _rope_cos_sin
from .language import PROPRIO_DIM, STAGGERED_SCHEDULE_6, timestep_embed
from .model import SignAnchorFlow

PARTS = 4  # body and face, wrists, left hand, right hand
ORDER = (0, 1, 2, 2)  # when each settles: column of V23's six-step schedule
TOGETHER = (1, 1, 1, 1)


def attend(q: Tensor, k: Tensor, v: Tensor, heads: int, mask: Tensor | None, rope: bool) -> Tensor:
    q, k, v = (x.unflatten(-1, (heads, -1)).transpose(1, 2) for x in (q, k, v))
    if rope:
        c, s = _rope_cos_sin(q.shape[2], q.shape[3], q.device, q.dtype)
        q, k = _apply_rope(q, c, s), _apply_rope(k, c, s)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2)


class PartBlock(nn.Module):
    """every stream over time, then the streams of one moment among themselves, then a feed-forward net; all steered by c"""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.drop = heads, nn.Dropout(dropout)
        self.norm = nn.ModuleList(nn.LayerNorm(width, elementwise_affine=False) for _ in range(3))
        self.qkv = nn.ModuleList(nn.Linear(width, 3 * width) for _ in range(2))
        self.out = nn.ModuleList(nn.Linear(width, width) for _ in range(2))
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(4 * width, width))
        self.steer = nn.Sequential(nn.SiLU(), nn.Linear(width, 9 * width))
        nn.init.zeros_(self.steer[-1].weight)
        nn.init.zeros_(self.steer[-1].bias)

    def forward(self, x: Tensor, c: Tensor, seen: Tensor) -> Tensor:
        """x, c [B,P,M,W]; seen [B,M], or [B,M,M]: which tokens every token sees"""
        b, p, m, w = x.shape
        s = self.steer(c).chunk(9, -1)
        h = self.norm[0](x) * (1 + s[0]) + s[1]
        key = (seen[:, None] if seen.dim() == 3 else seen[:, None, None]).expand(b, p, m, m).reshape(b * p, 1, m, m)
        h = attend(*self.qkv[0](h).reshape(b * p, m, -1).chunk(3, -1), self.heads, key, True).view(b, p, m, w)
        x = x + s[2] * self.drop(self.out[0](h))
        h = (self.norm[1](x) * (1 + s[3]) + s[4]).transpose(1, 2).reshape(b * m, p, w)
        h = attend(*self.qkv[1](h).chunk(3, -1), self.heads, None, False).view(b, m, p, w).transpose(1, 2)
        x = x + s[5] * self.drop(self.out[1](h))
        return x + s[8] * self.drop(self.ffn(self.norm[2](x) * (1 + s[6]) + s[7]))


class Articulators(nn.Module):
    def __init__(self, context: int, latent: int, width: int = 384, depth: int = 6, heads: int = 6, dropout: float = 0.1):
        super().__init__()
        d = latent // PARTS
        self.enter = nn.ModuleList(nn.Linear(2 * d, width) for _ in range(PARTS))
        self.feel = nn.ModuleList(nn.Sequential(nn.LayerNorm(PROPRIO_DIM), nn.Linear(PROPRIO_DIM, width)) for _ in range(PARTS))
        self.part = nn.Parameter(torch.randn(PARTS, 1, width) * 0.02)
        self.context = nn.Sequential(nn.LayerNorm(context), nn.Linear(context, width))
        self.time = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(PartBlock(width, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.leave = nn.ModuleList(nn.Linear(width, d) for _ in range(PARTS))
        for q in self.leave:
            nn.init.zeros_(q.weight)
            nn.init.zeros_(q.bias)

    def forward(self, state: Tensor, y: Tensor, t: Tensor, draft: Tensor, body: Tensor, tok: Tensor) -> Tensor:
        """state [B,M,C] of the language model, y [B,M,D] at times t [B,P] -> what to change about the draft [B,M,D]"""
        z = torch.cat([y.unflatten(-1, (PARTS, -1)), draft.unflatten(-1, (PARTS, -1))], -1)
        x = torch.stack([f(z[:, :, k]) + g(body) for k, (f, g) in enumerate(zip(self.enter, self.feel))], 1) + self.part
        c = self.time(timestep_embed(t.reshape(-1), 64)).view(len(t), PARTS, 1, -1) + self.context(state)[:, None] + self.part
        seen = tok | ~tok.any(1, keepdim=True)
        for f in self.blocks:
            x = f(x, c, seen)
        x = self.norm(x)
        return torch.cat([f(x[:, k]) for k, f in enumerate(self.leave)], -1) * tok[..., None]


def over_signers(x: Tensor, share: Tensor) -> Tensor:
    """x [B*P,...] holds every sentence P times in a row, once per signer -> their mean [B,...], in which signer p counts share[p]
    (the shares add up to one): what to expect of a sentence when nobody says who signs it"""
    return torch.einsum("bp...,p->b...", x.unflatten(0, (-1, len(share))), share.to(x))


def spread_times(t: Tensor, latent: int) -> Tensor:
    """times of the streams [B,P] -> of the latent channels [B,1,D]"""
    return t.repeat_interleave(latent // PARTS, 1)[:, None]


class DraftFlow(SignAnchorFlow):
    """the language model runs once, and what it makes of the forms of the signs is the estimate. Nothing is drawn; what the estimate
    lacks of real motion is the work of transport.py"""

    def draft(self, text: Tensor, text_mask: Tensor, lang: Tensor, tok: Tensor, anchor: Tensor | None = None, who: Tensor | None = None, base: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """the one pass of the language model: its state [B,M,C] and the draft [B,M,D].
        base = the usual forms of the signs on the time line: the draft is what this sentence makes of them"""
        start = torch.zeros(*tok.shape, self.latent_dim, device=tok.device) if base is None else base
        return self.flow(text, text_mask, lang, start, torch.zeros_like(tok, dtype=torch.float), tok, anchor, None, who, base=base, state=True)

    def settle(self, text: Tensor, text_mask: Tensor, lang: Tensor, tok: Tensor, noise: Tensor, anchor: Tensor | None, who: Tensor | None, base: Tensor | None, calm: Tensor | None, trunk: int, share: Tensor | None):
        """the draft for `rollout`, whose arguments these are -> state of the language model, that for calm anchors, draft, tok, noise"""
        state, draft = self.draft(text, text_mask, lang, tok, anchor, who, base)
        low = None if calm is None else self.draft(text, text_mask, lang, tok, calm, who, base)
        if share is not None:
            state, draft = over_signers(state, share), over_signers(draft, share)
            low = low and tuple(over_signers(x, share) for x in low)
            tok, noise = tok[:: len(share)], noise[:: len(share)]
        return state, None if low is None else low[0], draft if low is None else torch.cat([low[1][..., :trunk], draft[..., trunk:]], -1), tok, noise

    def rollout(self, text: Tensor, text_mask: Tensor, lang: Tensor, tok: Tensor, noise: Tensor, anchor: Tensor | None = None,
                feel: Callable[[Tensor, Tensor], Tensor] | None = None, who: Tensor | None = None, crowd: int = 1, together: int = 6, level: Tensor | None = None, body: Tensor | None = None,
                base: Tensor | None = None, calm: Tensor | None = None, trunk: int = 32, both: bool = False, share: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        """the draft; the arguments are those of CascadeFlow.rollout"""
        *_, draft, tok, _ = self.settle(text, text_mask, lang, tok, noise, anchor, who, base, calm, trunk, share)
        y = draft * tok.float()[..., None]
        return (y, y) if both else y


class CascadeFlow(DraftFlow):
    def __init__(self, signs: int, *, order: tuple[int, ...] = ORDER, spread: float = 0.3, blind: bool = False, width: int = 384, depth: int = 6, **kw):
        """blind: the streams see the draft and the body but not the language model, so the flow cannot draw another reading of the
        sentence, only one of the motions that go with the draft"""
        super().__init__(signs, **kw)
        self.order, self.spread, self.blind = tuple(order), spread, blind
        self.articulators = Articulators(self.dim, self.latent_dim, width, depth, 6 if width % 64 == 0 else 4, kw.get("dropout", 0.1))

    def finish(self, state: Tensor, y: Tensor, t: Tensor, draft: Tensor, body: Tensor, tok: Tensor) -> Tensor:
        """clean estimate [B,M,D] from y at times t [B,P]"""
        return draft + self.articulators(torch.zeros_like(state) if self.blind else state, y, t, draft, body, tok)

    def rollout(self, text: Tensor, text_mask: Tensor, lang: Tensor, tok: Tensor, noise: Tensor, anchor: Tensor | None = None,
                feel: Callable[[Tensor, Tensor], Tensor] | None = None, who: Tensor | None = None, crowd: int = 1, together: int = 6, level: Tensor | None = None, body: Tensor | None = None,
                base: Tensor | None = None, calm: Tensor | None = None, trunk: int = 32, both: bool = False, share: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        """six steps from the draft. noise: without the forms, which belong to the draft; both: returns the draft too;
        calm = other anchors for trunk, neck and head as in SignAnchorFlow.rollout (`crowd`, `level`, `body` do not exist here);
        share [P]: the batch holds every sentence P times in a row, once per signer `who`; the flow starts from the mean of their
        drafts, in which signer p counts share[p], and only one motion per sentence comes out"""
        state, low, draft, tok, noise = self.settle(text, text_mask, lang, tok, noise, anchor, who, base, calm, trunk, share)
        w = tok.float()[..., None]
        plan = torch.tensor(STAGGERED_SCHEDULE_6, device=tok.device)[:, list(self.order)]
        y, x1 = (draft.detach() + self.spread * noise.float()) * w, draft

        def step(x: Tensor, y: Tensor, k: int) -> Tensor:
            t, seen = plan[k][None].expand(len(tok), -1), feel(x, tok)
            z = self.finish(state, y, t, draft, seen, tok)
            return z if low is None else torch.cat([self.finish(low, y, t, draft, seen, tok)[..., :trunk], z[..., trunk:]], -1)

        for k in range(len(plan) - 1):
            t, u = (spread_times(plan[q][None], self.latent_dim) for q in (k, k + 1))
            x1 = checkpoint(step, x1, y, k, use_reentrant=False) if torch.is_grad_enabled() else step(x1, y, k)  # six 3D bodies do not fit
            y = (y + (u - t) * (x1 - y) / (1 - t).clamp_min(1e-4)) * w
        return (x1 * w, draft * w) if both else x1 * w
