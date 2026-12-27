"""V23's flow transformer with sign anchors instead of a lexical phase.

V23 places its anchors on every fourth token, whatever is signed there, and reads the time of a word off the order of the
spoken sentence. Here the same transformer first reads [sentence | plan of signs] and tells how long every sign lasts; then
every motion token is told which sign it belongs to and where in that sign it stands. The rest is the network of V23, with
the same parameter names, so its weights can be loaded; without a plan it computes what V23 computes without lexical phase.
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


def sign_levels(start: Tensor, end: Tensor, item: Tensor, tok: Tensor) -> Tensor:
    """which tokens [B,M] settle first: 0 = the token at the middle of its sign, 1 = inside the sign, 2 = the first and the last
    fifth, where one sign passes into the next. V23 takes every fourth token instead, whatever is signed there"""
    own, _ = owners(start, end, item, tok)
    a, e = start.gather(1, own), end.gather(1, own)
    m = torch.arange(tok.shape[1], device=tok.device)[None] + 0.5
    u = (m - a) / (e - a).clamp_min(1e-3)
    first = ((a + e) / 2 - m).abs() <= 0.5
    first &= ~(F.pad(first[:, :-1], (1, 0)) & (own == F.pad(own[:, :-1], (1, 0), value=-1)))  # one per sign
    return torch.where(first, 0, torch.where((u - 0.5).abs() <= 0.3, 1, 2))


def loosen(qwen: nn.Module, p: float) -> None:
    """dropout on the attention weights and on both branches of every layer. Qwen was pretrained without any, on far more text
    than there are signed sentences"""
    for layer in qwen.layers:
        layer.self_attn.attention_dropout = p
        layer.self_attn.register_forward_hook(lambda m, _, out: (F.dropout(out[0], p, m.training), *out[1:]))
        layer.mlp.register_forward_hook(lambda m, _, out: F.dropout(out, p, m.training))


DOUBT = 0.2  # share of the neighbours that are exchanged while forms in context are learned


def clarity(evidence: Tensor) -> Tensor:
    """evidence z of every item, nan = not known -> what a network is shown of it [..., 3]"""
    z = evidence.nan_to_num().clamp(-3, 5) / 3
    return torch.stack([z, z.square(), (~evidence.isnan()).to(z.dtype)], -1)


class SignAnchorFlow(nn.Module):
    def __init__(self, signs: int, *, qwen_path=DEFAULT_QWEN_PATH, qwen_config: dict | None = None,
                 signers: int = 0, phases: int = 0, latent_dim: int = 128, langs: int = 3, dropout: float = 0.1, gp_ell: float = 1.15, surety: bool = False, writes: bool = False, tongues: int = 0, beside: int = 0):
        """signs = number of entries; a rare name shares one and is told apart by its word pieces.
        signers = people in the training clips; entry 0 stands for nobody in particular.
        phases > 0: the flow starts from the prototypes of the signs (see prototypes.py);
        writes: the network writes them from the names of the signs, there is no table of means
        beside: written forms: how many signs on either side shape a form, as a sound is shaped by the sounds next to it
        surety: the network is told how surely every sign of the plan is really signed in the clip (see `surety` below)
        tongues > 0: so many corpora share the network and its entries; every sign is told whose it is"""
        super().__init__()
        if qwen_config is None:
            self.qwen = Qwen3Model.from_pretrained(str(qwen_path), local_files_only=True, dtype=torch.float32)
        else:
            self.qwen = Qwen3Model(Qwen3Config(**qwen_config))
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
        for q in (self.sep_emb, self.scale_emb):  # as V23 begins; its weights replace all of this when they are loaded
            nn.init.normal_(q.weight, std=0.02)
        for q in (self.out_mod[-1], self.prop_in[-1]):
            nn.init.zeros_(q.weight)
            nn.init.zeros_(q.bias)
        nn.init.normal_(self.out_head[-1].weight, std=0.02)
        nn.init.zeros_(self.out_head[-1].bias)
        # --- sign anchors
        self.signs = nn.Embedding(signs, dim)
        nn.init.zeros_(self.signs.weight)
        self.who = nn.Embedding(signers + 1, dim) if signers else None
        if signers:
            nn.init.zeros_(self.who.weight)
        self.tongue = nn.Embedding(tongues, dim) if tongues else None
        if tongues:
            nn.init.zeros_(self.tongue.weight)
        self.register_buffer("proto", torch.zeros(signs, phases, latent_dim) if phases and not writes else None)
        self.beside, w, whole = beside if phases and writes else 0, 512, 2 * beside + 1
        self.form = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, phases * latent_dim)) if phases and writes else None
        if self.beside:
            self.form = nn.Sequential(nn.LayerNorm(w * whole), nn.Dropout(dropout), nn.Linear(w * whole, dim), nn.SiLU(), nn.Linear(dim, phases * latent_dim))
            self.form_in = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, w))
            self.form_place = nn.Sequential(nn.Linear(4, 128), nn.SiLU(), nn.Linear(128, w))
        self.plan_sep = nn.Parameter(torch.randn(dim) * 0.02)
        self.length = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256), nn.SiLU(), nn.Linear(256, 1))
        self.form_sure = nn.Sequential(nn.Linear(3, 256), nn.SiLU(), nn.Linear(256, dim)) if self.form is not None and surety else None
        self.anchor = nn.Sequential(nn.Linear(dim + 2 * WAVES + 1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.anchor_norm = nn.LayerNorm(dim)
        self.sure = nn.Sequential(nn.Linear(3, 256), nn.SiLU(), nn.Linear(256, dim)) if surety else None
        self.register_buffer("usual", torch.zeros(signs) if surety else None)  # mean evidence of every sign in the training clips
        self.register_buffer("signed", torch.zeros(signs) if surety else None)  # and where it is signed at all, see plans.evidence_of_names
        for q in (self.length[-1], self.anchor[-1], *((self.sure[-1],) if surety else ()), *((self.form[-1],) if self.form is not None else ()), *((self.form_sure[-1],) if self.form_sure is not None else ())):
            nn.init.zeros_(q.weight)
            nn.init.zeros_(q.bias)

    def load_v23(self, state: dict[str, Tensor]) -> None:
        """also a state from before V23's rollout training, which has no 3D feedback yet: that part then starts without an effect"""
        own = self.state_dict()
        if not any(k.startswith("prop_in.") for k in state):
            state = {**state, **{k: v for k, v in own.items() if k.startswith("prop_in.")}}
        state = {k: v for k, v in state.items() if not k.startswith(UNUSED)}
        missing = [k for k in own if k not in state and k.split(".")[0] not in ("signs", "who", "proto", "plan_sep", "length", "anchor", "anchor_norm", "articulators", "sure", "usual", "signed", "form", "form_in", "form_place", "form_sure", "tongue") and "embed_tokens" not in k]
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


    def read(self, text: Tensor, text_mask: Tensor, lang: Tensor, sign: Tensor | None = None, pieces: Tensor | None = None, item: Tensor | None = None, who: Tensor | None = None) -> dict[str, Tensor]:
        """[sentence | plan] -> number of tokens of the clip, state and log-duration of every sign.
        sign [B,K] entries, pieces [B,K,P] embedding ids of the word pieces of every name (-1 = none), item [B,K] mask"""
        x, m = self.qwen.embed_tokens(text).float(), text_mask.bool()
        t = x.shape[1]
        if sign is not None:
            y = self.names(sign, pieces, lang)
            x = torch.cat([x, self.plan_sep.expand(len(x), 1, -1) + self.person(who), y], 1)
            m = torch.cat([m, torch.ones_like(m[:, :1]), item], 1)
        h = self._qwen(x, m)
        out = {"units": self.duration_field(h[:, :t], text_mask.bool(), lang)["total_units"]}
        if sign is not None:
            out["state"] = h[:, t + 1 :]
            out["log_len"] = self.length(out["state"]).squeeze(-1) + math.log(3.0)
        return out

    def names(self, sign: Tensor, pieces: Tensor, lang: Tensor | None = None) -> Tensor:
        """a sign = the mean of the word pieces of its name + an entry of its own (+ what is common to the corpus `lang` [B])"""
        w = (pieces >= 0).float()[..., None]
        return (self.qwen.embed_tokens(pieces.clamp_min(0)).float() * w).sum(-2) / w.sum(-2).clamp_min(1) + self.signs(sign) + (0.0 if self.tongue is None or lang is None else self.tongue(lang)[:, None])

    def person(self, who: Tensor | None) -> Tensor | float:
        """the signer [B] as an offset [B,1,dim]; nothing for a network without signers"""
        return 0.0 if self.who is None or who is None else self.who(who)[:, None]

    def anchors(self, state: Tensor, start: Tensor, end: Tensor, item: Tensor, tok: Tensor, evidence: Tensor | None = None) -> Tensor:
        """what every motion token is told about its sign [B,M,dim]; evidence [B,K]: z of every item, nan = not known.
        Words of the sentence that the signer left out teach a network to pay no attention to its plan. Told which ones are signed,
        it can follow the plan there and, asked for a high z, everywhere"""
        own, place = owners(start, end, item, tok)
        h = self.anchor_norm(state).gather(1, own[..., None].expand(-1, -1, state.shape[-1]))
        x = self.anchor(torch.cat([h, place], -1))
        if self.sure is not None and evidence is not None:
            x = x + self.sure(clarity(evidence).to(h.dtype)).gather(1, own[..., None].expand(-1, -1, x.shape[-1]))
        return x * tok[..., None]

    def prototypes(self, sign: Tensor, pieces: Tensor, evidence: Tensor | None = None, lang: Tensor | None = None, start: Tensor | None = None, end: Tensor | None = None, item: Tensor | None = None) -> Tensor | None:
        """the usual way to make every sign of a plan [B,K,phases,D]: written from its name, or the mean of its uses in the training
        clips, or nothing for a network that starts from noise. Written by least squares it is the same mean, but a rare name gets
        what its word pieces suggest, and nothing of the training motion is kept. A network that knows evidence writes how a sign
        looks when it is as surely signed as `evidence` says: a word that the signer left out no longer blurs it. With neighbours
        (`beside`) the form is that of this sign after the one before it and ahead of the one after it, in its time [start, end)
        in tokens; item [B,K]: where the plan has a sign. A plan made from a sentence has errors, so in training some neighbours are
        those of other places: the form learns not to hang on one that may not be there"""
        if self.form is None:
            return None if self.proto is None else self.proto[sign]
        x = self.names(sign, pieces, lang)
        if self.form_sure is not None and evidence is not None:
            x = x + self.form_sure(clarity(evidence).to(x.dtype))
        if self.beside:
            k, whole = self.beside, (end * item).amax(1, keepdim=True).clamp_min(1.0)
            long = (end - start).clamp_min(0.25).log()
            place = torch.stack([long - 1.0, long - whole.log() + 2.0, start / whole, end / whole], -1)
            x = side = (self.form_in(x) + self.form_place(place.to(x.dtype))) * item[..., None]
            if self.training:
                some = item.reshape(-1).nonzero()[:, 0]
                other = x.reshape(-1, x.shape[-1])[some[torch.randint(len(some), sign.shape, device=x.device)]]
                side = torch.where((item & (torch.rand(sign.shape, device=x.device) < DOUBT))[..., None], other, x)
            side = F.pad(side, (0, 0, k, k))
            x = torch.cat([x if q == k else side[:, q : q + sign.shape[1]] for q in range(2 * k + 1)], -1)
        return self.form(x).float().unflatten(-1, (-1, self.latent_dim))

    def source(self, proto: Tensor, start: Tensor, end: Tensor, item: Tensor, tok: Tensor) -> Tensor:
        """prototypes [B,K,phases,D] of the plan on its time line = where the flow starts"""
        return lay_out(proto, owners(start, end, item, tok)[0], start, end, tok)

    def flow(self, text: Tensor, text_mask: Tensor, lang: Tensor, y: Tensor, t: Tensor, tok: Tensor, anchor: Tensor | None = None, body: Tensor | None = None, who: Tensor | None = None,
             level: Tensor | None = None, base: Tensor | None = None, state: bool = False) -> Tensor:
        """one pass over [sentence | motion at times t] -> clean latent [B,M,D]; body = 3D state of the last estimate.
        base = the prototypes on the time line: the network then only says what to change about them.
        state = True: also what the transformer holds at every token, first"""
        b, n, _ = y.shape
        w = tok.float()[..., None]
        time = timestep_embed(t.reshape(-1), 64).view(b, n, 64)
        phi = ((torch.arange(n, device=y.device)[None] + 0.5) / tok.sum(1, keepdim=True).clamp_min(1)).clamp(0, 1)
        level = self.scale_emb(token_scale_ids(n, y.device).expand(b, -1) if level is None else level)
        x = self.motion_in(torch.cat([y.float(), time, timestep_embed(phi.reshape(-1), 16).view(b, n, 16), level], -1))
        if body is not None:
            x = x + self.prop_in(body.float())
        x = x + (0.0 if anchor is None else anchor) + self.person(who)
        words = self.text_drop(self.qwen.embed_tokens(text).float())
        h = self._qwen(torch.cat([words, self.sep_emb(lang)[:, None] + self.person(who), x * w], 1), torch.cat([text_mask.bool(), torch.ones_like(tok[:, :1]), tok], 1))[:, -n:]
        scale, shift = self.out_mod(torch.cat([time, level], -1)).chunk(2, -1)
        out = self.out_head(self.out_norm(h) * (1 + scale) + shift)
        out = (out if base is None else base + out) * w
        return (h * w, out) if state else out

    def rollout(self, text: Tensor, text_mask: Tensor, lang: Tensor, tok: Tensor, noise: Tensor, anchor: Tensor | None = None,
                feel: Callable[[Tensor, Tensor], Tensor] | None = None, who: Tensor | None = None, crowd: int = 1, together: int = 6, level: Tensor | None = None, body: Tensor | None = None,
                base: Tensor | None = None, calm: Tensor | None = None, trunk: int = 32) -> Tensor:
        """the six coarse-to-fine steps of V23; feel(x1, tok) = 3D state of the estimate;
        calm = other anchors for the first `trunk` entries of the latent, the stream of trunk, neck and head: the arms may sign
        clearly while the posture stays the usual one;
        body = what the first step is shown, for V23 nothing.
        crowd = P: the batch holds every sentence P times in a row, once per signer. In the first `together` steps, which settle
        the posture, all share the mean of their estimates; after them, that of the first signer of the row"""
        n, w = tok.shape[1], tok.float()[..., None]
        plan = torch.tensor(STAGGERED_SCHEDULE_6, device=tok.device)[:, token_scale_ids(n, tok.device).expand(len(tok), -1) if level is None else level]
        y = noise.float() * w
        for k in range(len(plan) - 1):
            t, u = plan[k], plan[k + 1]
            x1 = self.flow(text, text_mask, lang, y, t, tok, anchor, body, who, level, base)
            if calm is not None:
                x1 = torch.cat([self.flow(text, text_mask, lang, y, t, tok, calm, body, who, level, base)[..., :trunk], x1[..., trunk:]], -1)
            if crowd > 1:
                x1 = x1.unflatten(0, (-1, crowd))
                x1 = (x1.mean(1) if k < together else x1[:, 0]).repeat_interleave(crowd, 0)
            if k == len(plan) - 2:
                return x1 * w
            if feel is not None:
                body = feel(x1, tok)
            y = (y + (u - t)[..., None] * (x1 - y) / (1 - t).clamp_min(1e-4)[..., None]) * w
        return y
