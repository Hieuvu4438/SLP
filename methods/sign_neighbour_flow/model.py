"""Prototypes of the signs laid out in time, corrected by the language model; the correction is either sampled by a flow or refined in 3D.

Everything up to the correction is `sign_residual_flow`: [sentence | plan of signs] is read once and tells how long every sign lasts,
every motion token is told which sign it belongs to and where in that sign it stands, and the prototypes are laid out on that time line.
What differs is `ESTIMATORS`, how the clean latent is then found:

  flow     the reported method: noise around the prototypes, six coarse-to-fine steps of an ODE, trained by flow matching
  refine   no noise, no ODE state, no clock per token: the network sees the prototypes and the 3D body of its last estimate, and corrects
           the prototypes again; trained by regression. The passes are joined by the body alone, which carries no gradient, so training runs
           a random number of them and learns from the last one, as in the recycling of AlphaFold 2
  once     the first pass of `refine` alone

Two options for the signs themselves:

  writes   the network writes the usual form of a sign from its name, by least squares, instead of looking it up in a table of means
  clarity  the network is told how surely every sign of the plan is really signed in the clip, as measured by an aligner that has not
           seen the clip; many words of a sentence are not signed. At inference it is asked for signs as clear as where they are signed
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import Qwen3Config, Qwen3Model

from .language import (
    DEFAULT_QWEN_PATH,
    PROPRIO_DIM,
    STAGGERED_SCHEDULE_6,
    CalibratedDurationField,
    build_bidirectional_4d_mask,
    timestep_embed,
    token_scale_ids,
)
from .prototypes import lay_out

UNUSED = ("lpa_in.", "null_text_emb.", "sal_emb.")  # parts of V23 that are not taken over
NEW = ("signs", "proto", "plan_sep", "length", "anchor", "anchor_norm", "form", "form_clear", "clear", "usual", "signed")  # parts that V23 does not have
ESTIMATORS = ("flow", "refine", "once")
WAVES = 4


def layout(log_len: Tensor, item: Tensor, tok: Tensor) -> tuple[Tensor, Tensor]:
    """log-durations [B,K] of the items and the number of tokens per clip -> start and end [B,K] in tokens"""
    d = log_len.float().exp() * item
    end = (d / d.sum(1, keepdim=True).clamp_min(1e-6)).cumsum(1) * tok.sum(1, keepdim=True)
    return torch.cat([torch.zeros_like(end[:, :1]), end[:, :-1]], 1), end


def owners(start: Tensor, end: Tensor, item: Tensor, tok: Tensor) -> tuple[Tensor, Tensor]:
    """item of every token [B,M] and where in it the token stands: waves of the place and the logarithm of the length"""
    m = torch.arange(tok.shape[1], device=tok.device)[None, :, None] + 0.5
    own = ((m >= end[:, None]) & item[:, None]).sum(-1).clamp(max=(item.sum(1, keepdim=True) - 1).clamp_min(0))
    a, e = start.gather(1, own), end.gather(1, own)
    n = (e - a).clamp_min(0.25)
    u = ((m[..., 0] - a) / n).clamp(0, 1)
    k = torch.arange(1, WAVES + 1, device=tok.device) * math.pi
    return own, torch.cat([(u[..., None] * k).sin(), (u[..., None] * k).cos(), n.log()[..., None] / 2], -1)


def windows(own: Tensor, mask: Tensor, reach: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """every sign of a batch with its neighbours. own [B,M]: sign of every place, never falling; mask [B,M]
    -> clip [W] and sign [W] of every window, its places [W,L] in the clip, which of them are used, which of them belong to the sign itself.
    A reach beyond the plan gives one window per clip, in which all places are their own"""
    n = own.shape[1]
    if reach >= int(own.max()):
        b = torch.arange(len(own), device=own.device)
        return b, torch.zeros_like(b), torch.arange(n, device=own.device).expand(len(own), -1), mask, mask
    here = F.one_hot(own, int(own.max()) + 1).bool() & mask[..., None]
    b, k = here.any(1).nonzero(as_tuple=True)
    near = ((own[b] - k[:, None]).abs() <= reach) & mask[b]
    long, lo = near.sum(1), near.long().argmax(1)
    at = lo[:, None] + torch.arange(int(long.max()), device=own.device)
    keep = at < (lo + long)[:, None]
    at = at.clamp(max=n - 1)
    return b, k, at, keep, keep & (own[b[:, None], at] == k[:, None])


def shown(evidence: Tensor) -> Tensor:
    """evidence z of every item, nan = not known -> what a network is shown of it [..., 3]"""
    z = evidence.nan_to_num().clamp(-3, 5) / 3
    return torch.stack([z, z.square(), (~evidence.isnan()).to(z.dtype)], -1)


EVEN_SCHEDULE_6 = tuple((a + b + 2 * c) / 4 for a, b, c in STAGGERED_SCHEDULE_6)  # the mean of the staggered one over the tokens


class SignNetwork(nn.Module):
    def __init__(self, signs: int, *, estimator: str = "flow", steps: int = 6, qwen_path=DEFAULT_QWEN_PATH, qwen_config: dict | None = None,
                 phases: int = 0, writes: bool = False, clarity: bool = False, even: bool = False, latent_dim: int = 128, langs: int = 3, dropout: float = 0.1, gp_ell: float = 1.15, reach: int | None = None):
        """signs = number of entries; a rare name shares one and is told apart by its word pieces.
        phases > 0: there are prototypes of the signs (see prototypes.py); steps: passes of `refine` (`flow` has six)
        even: all tokens of a clip have one clock; otherwise every fourth token of the flow is settled first, as in V23
        reach: how a sign is made depends on the signs up to so many places away and on nothing else of the clip, neither on the sentence nor
        on farther motion; the sentence and the whole plan still decide how long the clip and its signs last. None = everything sees everything.
        The parameters are the same for every reach"""
        super().__init__()
        self.reach = reach
        if estimator not in ESTIMATORS:
            raise ValueError(f"estimator {estimator!r} is none of {ESTIMATORS}")
        self.estimator, self.steps = estimator, dict(flow=6, refine=steps, once=1)[estimator]
        self.staggered = estimator == "flow" and not even
        self.qwen = Qwen3Model.from_pretrained(str(qwen_path), local_files_only=True, dtype=torch.float32) if qwen_config is None else Qwen3Model(Qwen3Config(**qwen_config))
        self.qwen.embed_tokens.requires_grad_(False)
        self.dim = dim = int(self.qwen.config.hidden_size)
        self.latent_dim, self.gp_ell = latent_dim, gp_ell
        # --- as in V23
        self.sep_emb = nn.Embedding(langs, dim)
        self.scale_emb = nn.Embedding(3, 32)
        d = latent_dim + 64 + 16 + 32
        self.motion_in = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        self.text_drop = nn.Dropout(dropout)
        self.prop_in = nn.Sequential(nn.LayerNorm(PROPRIO_DIM), nn.Linear(PROPRIO_DIM, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.out_norm = nn.LayerNorm(dim)
        self.out_mod = nn.Sequential(nn.Linear(64 + 32, dim), nn.SiLU(), nn.Linear(dim, dim * 2))
        self.out_head = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, latent_dim))
        self.duration_field = CalibratedDurationField(hidden_dim=dim, num_langs=langs)
        # --- sign anchors
        self.signs = nn.Embedding(signs, dim)
        nn.init.zeros_(self.signs.weight)
        self.register_buffer("proto", torch.zeros(signs, phases, latent_dim) if phases and not writes else None)
        self.plan_sep = nn.Parameter(torch.randn(dim) * 0.02)
        self.length = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256), nn.SiLU(), nn.Linear(256, 1))
        self.anchor = nn.Sequential(nn.Linear(dim + 2 * WAVES + 1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.anchor_norm = nn.LayerNorm(dim)
        told = lambda: nn.Sequential(nn.Linear(3, 256), nn.SiLU(), nn.Linear(256, dim)) if clarity else None  # noqa: E731
        self.form = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, phases * latent_dim)) if phases and writes else None
        self.clear, self.form_clear = told(), told() if self.form is not None else None
        self.register_buffer("usual", torch.zeros(signs) if clarity else None)  # mean evidence of every sign in the training clips
        self.register_buffer("signed", torch.zeros(signs) if clarity else None)  # and where it is signed at all, see plans.evidence_of_names
        for q in (self.length, self.anchor, self.form, self.clear, self.form_clear):
            if q is not None:
                nn.init.zeros_(q[-1].weight)
                nn.init.zeros_(q[-1].bias)

    def load_v23(self, state: dict[str, Tensor]) -> None:
        own = self.state_dict()
        state = {k: v for k, v in state.items() if not k.startswith(UNUSED)}
        missing = [k for k in own if k not in state and k.split(".")[0] not in NEW and "embed_tokens" not in k]
        extra = [k for k in state if k not in own]
        if missing or extra:
            raise ValueError(f"not a V23 state: missing {missing[:4]}, unknown {extra[:4]}")
        self.load_state_dict(state, strict=False)

    def compact_state(self) -> dict[str, Tensor]:
        """weights to store: the transformer in bf16, without the frozen word embeddings"""
        return {k: v.detach().cpu().to(torch.bfloat16 if k.startswith("qwen.") else v.dtype).clone() for k, v in self.state_dict().items() if "embed_tokens" not in k}

    def _qwen(self, x: Tensor, mask: Tensor) -> Tensor:
        """both directions; positions count the valid tokens only, so padding between the parts does not matter"""
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        pos = (mask.long().cumsum(1) - 1).clamp_min(0)
        return self.qwen(inputs_embeds=x.to(dtype), attention_mask=build_bidirectional_4d_mask(mask, dtype=dtype), position_ids=pos, use_cache=False).last_hidden_state.float()

    def read(self, text: Tensor, text_mask: Tensor, lang: Tensor, sign: Tensor | None = None, pieces: Tensor | None = None, item: Tensor | None = None) -> dict[str, Tensor]:
        """[sentence | plan] -> number of tokens of the clip, state and log-duration of every sign.
        sign [B,K] entries, pieces [B,K,P] embedding ids of the word pieces of every name (-1 = none), item [B,K] mask"""
        x, m = self.qwen.embed_tokens(text).float(), text_mask.bool()
        t = x.shape[1]
        if sign is not None:
            x = torch.cat([x, self.plan_sep.expand(len(x), 1, -1), self.names(sign, pieces)], 1)
            m = torch.cat([m, torch.ones_like(m[:, :1]), item], 1)
        h = self._qwen(x, m)
        out = {"units": self.duration_field(h[:, :t], text_mask.bool(), lang)["total_units"]}
        if sign is not None:
            out["state"] = h[:, t + 1 :]
            out["log_len"] = self.length(out["state"]).squeeze(-1) + math.log(3.0)
            if self.reach is not None:  # the time line is told by the sentence; a sign is read alone, its neighbours come in with the motion
                at = torch.arange(item.shape[1], device=item.device).expand_as(item)
                out["state"] = self.nearby(x[:, t + 1 :], at, item, x[:, t : t + 1], 0)
        return out

    def nearby(self, x: Tensor, own: Tensor, mask: Tensor, first: Tensor, reach: int) -> Tensor:
        """the transformer on every sign with its neighbours, each as a sequence of its own: x [B,M,dim], own [B,M] = sign of every place
        (never falling), first [B,1,dim] opens every sequence -> [B,M,dim], every place as its own sign saw it.
        One mask inside the whole sequence would not do: over the layers information would walk from sign to sign"""
        b, k, at, keep, mine = windows(own, mask, reach)
        h = self._qwen(torch.cat([first[b], x[b[:, None], at] * keep[..., None]], 1), torch.cat([torch.ones_like(keep[:, :1]), keep], 1))[:, 1:]
        out = h.new_zeros(*own.shape, h.shape[-1])
        row, col = mine.nonzero(as_tuple=True)
        return out.index_put((b[row], at[row, col]), h[row, col])

    def names(self, sign: Tensor, pieces: Tensor) -> Tensor:
        """a sign = the mean of the word pieces of its name + an entry of its own"""
        w = (pieces >= 0).float()[..., None]
        return (self.qwen.embed_tokens(pieces.clamp_min(0)).float() * w).sum(-2) / w.sum(-2).clamp_min(1) + self.signs(sign)

    def anchors(self, state: Tensor, start: Tensor, end: Tensor, item: Tensor, tok: Tensor, evidence: Tensor | None = None) -> Tensor:
        """what every motion token is told about its sign [B,M,dim]; evidence [B,K]: z of every item, nan = not known"""
        own, place = owners(start, end, item, tok)
        h = self.anchor_norm(state).gather(1, own[..., None].expand(-1, -1, state.shape[-1]))
        x = self.anchor(torch.cat([h, place], -1))
        if self.clear is not None and evidence is not None:
            x = x + self.clear(shown(evidence).to(h.dtype)).gather(1, own[..., None].expand(-1, -1, x.shape[-1]))
        return x * tok[..., None]

    def forms(self, sign: Tensor, pieces: Tensor, evidence: Tensor | None = None) -> Tensor | None:
        """the usual way to make every sign of a plan [B,K,phases,D]: written from its name, or looked up. Written by least squares it is
        the same mean, but a rare name gets what its word pieces suggest, and no training motion is kept"""
        if self.form is None:
            return None if self.proto is None else self.proto[sign]
        x = self.names(sign, pieces)
        if self.form_clear is not None and evidence is not None:
            x = x + self.form_clear(shown(evidence).to(x.dtype))
        return self.form(x).float().unflatten(-1, (-1, self.latent_dim))

    def source(self, proto: Tensor, start: Tensor, end: Tensor, item: Tensor, tok: Tensor) -> Tensor:
        """prototypes [B,K,phases,D] of the plan on its time line"""
        return lay_out(proto, owners(start, end, item, tok)[0], start, end, tok)

    def estimate(self, text: Tensor, text_mask: Tensor, lang: Tensor, y: Tensor, t: Tensor, tok: Tensor, anchor: Tensor | None = None, body: Tensor | None = None, base: Tensor | None = None, own: Tensor | None = None) -> Tensor:
        """one pass over [sentence | motion y at times t [B,M]] -> clean latent [B,M,D]; body = 3D state of the last estimate.
        base = the prototypes on the time line: the network then only says what to change about them.
        own [B,M]: sign of every token, for a network with a `reach`"""
        b, n, _ = y.shape
        w = tok.float()[..., None]
        time = timestep_embed(t.reshape(-1), 64).view(b, n, 64)
        phi = ((torch.arange(n, device=y.device)[None] + 0.5) / tok.sum(1, keepdim=True).clamp_min(1)).clamp(0, 1)
        if self.reach is not None:  # nor does a sign know where in the clip it stands; its neighbours at the ends of the plan are the rest positions
            phi = torch.full_like(phi, 0.5)
        level = token_scale_ids(n, y.device) if self.staggered else torch.zeros(n, dtype=torch.long, device=y.device)
        level = self.scale_emb(level.expand(b, -1))
        x = self.motion_in(torch.cat([y.float(), time, timestep_embed(phi.reshape(-1), 16).view(b, n, 16), level], -1))
        if body is not None:
            x = x + self.prop_in(body.float())
        if anchor is not None:
            x = x + anchor
        if self.reach is None:
            words = self.text_drop(self.qwen.embed_tokens(text).float())
            h = self._qwen(torch.cat([words, self.sep_emb(lang)[:, None], x * w], 1), torch.cat([text_mask.bool(), torch.ones_like(tok[:, :1]), tok], 1))[:, -n:]
        else:
            h = self.nearby(x, own, tok, self.sep_emb(lang)[:, None], self.reach)
        scale, shift = self.out_mod(torch.cat([time, level], -1)).chunk(2, -1)
        out = self.out_head(self.out_norm(h) * (1 + scale) + shift)
        return (out if base is None else base + out) * w

    def generate(self, text: Tensor, text_mask: Tensor, lang: Tensor, tok: Tensor, start: Tensor, anchor: Tensor | None = None, feel: Callable[[Tensor, Tensor], Tensor] | None = None, base: Tensor | None = None, passes: int | None = None,
                 calm: Tensor | None = None, trunk: int = 32, own: Tensor | None = None) -> Tensor:
        """all passes; start = where the flow starts, for the other estimators the prototypes themselves.
        feel(x1, tok) = 3D state of an estimate, shown to the next pass; passes: stop after so many (not for the flow).
        Without a flow only the last pass has a gradient.
        calm = other anchors for the first `trunk` entries of the latent, the stream of trunk, neck and head: the arms may sign clearly
        while the posture stays the usual one; twice the work"""
        n, w = tok.shape[1], tok.float()[..., None]
        flow, steps = self.estimator == "flow", self.steps
        last = steps if flow else min(passes or steps, steps)
        if self.staggered:
            clock = torch.tensor(STAGGERED_SCHEDULE_6, device=tok.device)[:, token_scale_ids(n, tok.device).expand(len(tok), -1)]
        elif flow:
            clock = torch.tensor(EVEN_SCHEDULE_6, device=tok.device)[:, None, None].expand(-1, len(tok), n)
        else:  # the clock only says which pass this is
            clock = (torch.arange(steps + 1, device=tok.device) / steps)[:, None, None].expand(-1, len(tok), n)
        y, body = start.float() * w, None
        for k in range(last):
            t, u = clock[k], clock[k + 1]
            with torch.set_grad_enabled(torch.is_grad_enabled() and (flow or k == last - 1)):
                x1 = self.estimate(text, text_mask, lang, y, t, tok, anchor, body, base, own)
                if calm is not None:
                    x1 = torch.cat([self.estimate(text, text_mask, lang, y, t, tok, calm, body, base, own)[..., :trunk], x1[..., trunk:]], -1)
            if k == last - 1:
                return x1 * w
            if feel is not None:
                body = feel(x1, tok)
            if flow:
                y = (y + (u - t)[..., None] * (x1 - y) / (1 - t).clamp_min(1e-4)[..., None]) * w
