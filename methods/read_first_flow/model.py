"""One network that reads the sentence first and looks at the plan of signs afterwards.

[sentence | plan of signs] tells how long every sign lasts, as in `sign_residual_flow`. There every motion token is told its sign before the first
layer, and the flow starts from the prototypes of the signs. Here the flow starts from noise, and the first `enter` layers see the sentence and the
state of the flow, nothing of the plan. At layer `tell` the motion tokens must already say the whole motion. Only then is every token told its sign
and its prototype, and the other layers correct what has been read. So every clip teaches two lessons in one pass: to sign from the sentence alone,
and to sign with a plan. `accord_flow` needs two passes for that.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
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
NEW = ("signs", "proto", "plan_sep", "length", "anchor", "anchor_norm", "mould", "early_norm", "early_mod", "early_head")  # parts that V23 does not have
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


class ReadFirstNetwork(nn.Module):
    def __init__(self, signs: int, *, qwen_path=DEFAULT_QWEN_PATH, qwen_config: dict | None = None,
                 phases: int = 6, enter: int = 16, tell: int = 16, latent_dim: int = 128, langs: int = 3, dropout: float = 0.1, gp_ell: float = 1.15):
        """signs = number of entries; a rare name shares one and is told apart by its word pieces.
        enter: layers that work without the plan (0 = it is there from the start); tell: layer after which the motion tokens must say the motion"""
        super().__init__()
        self.qwen = Qwen3Model.from_pretrained(str(qwen_path), local_files_only=True, dtype=torch.float32) if qwen_config is None else Qwen3Model(Qwen3Config(**qwen_config))
        self.qwen.embed_tokens.requires_grad_(False)
        self.dim = dim = int(self.qwen.config.hidden_size)
        self.latent_dim, self.gp_ell = latent_dim, gp_ell
        self.enter, self.tell = enter, tell
        if not (0 <= enter <= tell < len(self.qwen.layers)):
            raise ValueError(f"0 <= enter {enter} <= tell {tell} < {len(self.qwen.layers)} layers")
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
        # --- the plan of signs
        self.signs = nn.Embedding(signs, dim)
        nn.init.zeros_(self.signs.weight)
        self.register_buffer("proto", torch.zeros(signs, phases, latent_dim))
        self.plan_sep = nn.Parameter(torch.randn(dim) * 0.02)
        self.length = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256), nn.SiLU(), nn.Linear(256, 1))
        self.anchor = nn.Sequential(nn.Linear(dim + 2 * WAVES + 1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.anchor_norm = nn.LayerNorm(dim)
        self.mould = nn.Linear(latent_dim, dim)
        # --- what the sentence alone says
        self.early_norm = nn.LayerNorm(dim)
        self.early_mod = nn.Sequential(nn.Linear(64 + 32, dim), nn.SiLU(), nn.Linear(dim, dim * 2))
        self.early_head = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, latent_dim))
        for q in (self.length[-1], self.anchor[-1], self.mould, self.early_mod[-1], self.early_head[-1]):
            nn.init.zeros_(q.weight)
            nn.init.zeros_(q.bias)

    def load_v23(self, state: dict[str, Tensor]) -> None:
        """V23 knows no plan; the last layer begins with no change to the prototypes"""
        own = self.state_dict()
        state = {k: v for k, v in state.items() if not k.startswith(UNUSED)}
        missing = [k for k in own if k not in state and k.split(".")[0] not in NEW and "embed_tokens" not in k]
        extra = [k for k in state if k not in own]
        if missing or extra:
            raise ValueError(f"not a V23 state: missing {missing[:4]}, unknown {extra[:4]}")
        self.load_state_dict(state, strict=False)
        nn.init.zeros_(self.out_head[-1].weight)
        nn.init.zeros_(self.out_head[-1].bias)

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
        return out

    def names(self, sign: Tensor, pieces: Tensor) -> Tensor:
        """a sign = the mean of the word pieces of its name + an entry of its own"""
        w = (pieces >= 0).float()[..., None]
        return (self.qwen.embed_tokens(pieces.clamp_min(0)).float() * w).sum(-2) / w.sum(-2).clamp_min(1) + self.signs(sign)

    def anchors(self, state: Tensor, start: Tensor, end: Tensor, item: Tensor, tok: Tensor) -> Tensor:
        """what every motion token is told about its sign [B,M,dim]"""
        own, place = owners(start, end, item, tok)
        h = self.anchor_norm(state).gather(1, own[..., None].expand(-1, -1, state.shape[-1]))
        return self.anchor(torch.cat([h, place], -1)) * tok[..., None]

    def source(self, proto: Tensor, start: Tensor, end: Tensor, item: Tensor, tok: Tensor) -> Tensor:
        """prototypes [B,K,phases,D] of the plan on its time line"""
        return lay_out(proto, owners(start, end, item, tok)[0], start, end, tok)

    def estimate(self, text: Tensor, text_mask: Tensor, lang: Tensor, y: Tensor, t: Tensor, tok: Tensor, anchor: Tensor, base: Tensor, body: Tensor | None = None, only_early: bool = False) -> tuple[Tensor, Tensor | None]:
        """one pass over [sentence | motion y at times t [B,M]] -> (clean latent [B,M,D] by the sentence alone, clean latent with the plan).
        anchor [B,M,dim]: what every token is told about its sign; base [B,M,D]: the prototypes on the time line; body: 3D state of the last estimate.
        The lower layers never see anchor or base. only_early: stop where the plan would come in"""
        b, n, _ = y.shape
        w = tok.float()[..., None]
        time = timestep_embed(t.reshape(-1), 64).view(b, n, 64)
        phi = ((torch.arange(n, device=y.device)[None] + 0.5) / tok.sum(1, keepdim=True).clamp_min(1)).clamp(0, 1)
        level = self.scale_emb(token_scale_ids(n, y.device).expand(b, -1))
        x = self.motion_in(torch.cat([y.float(), time, timestep_embed(phi.reshape(-1), 16).view(b, n, 16), level], -1))
        if body is not None:
            x = x + self.prop_in(body.float())
        words, clock = self.text_drop(self.qwen.embed_tokens(text).float()), torch.cat([time, level], -1)
        h = torch.cat([words, self.sep_emb(lang)[:, None], x * w], 1)
        run = self._layers(torch.cat([text_mask.bool(), torch.ones_like(tok[:, :1]), tok], 1), h)
        early, first = None, 0
        for last in sorted({self.enter, self.tell, len(self.qwen.layers)}):
            h, first = run(h, first, last), last
            if last == self.tell:
                scale, shift = self.early_mod(clock).chunk(2, -1)
                early = self.early_head(self.early_norm(h[:, -n:].float()) * (1 + scale) + shift) * w
                if only_early:
                    return early, None
            if last == self.enter:  # as large as the states that it is added to
                m = h[:, -n:].float()
                size = m.detach().square().mean(-1, keepdim=True).sqrt()
                h = torch.cat([h[:, :-n], (m + size * (anchor + self.mould(base.float())) * w).to(h.dtype)], 1)
        h = self.qwen.norm(h)[:, -n:].float()
        scale, shift = self.out_mod(clock).chunk(2, -1)
        return early, (base + self.out_head(self.out_norm(h) * (1 + scale) + shift)) * w

    def _layers(self, mask: Tensor, x: Tensor):
        """run(states, first, last): the layers first+1 ... last of the transformer, both directions, positions as in `_qwen`"""
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        pos = (mask.long().cumsum(1) - 1).clamp_min(0)
        see, turn = build_bidirectional_4d_mask(mask, dtype=dtype), self.qwen.rotary_emb(x.to(dtype), pos)

        def run(h: Tensor, first: int, last: int) -> Tensor:
            h = h.to(dtype)
            for layer in self.qwen.layers[first:last]:
                h = layer(h, attention_mask=see, position_embeddings=turn, position_ids=pos, use_cache=False)
            return h
        return run

    def generate(self, text: Tensor, text_mask: Tensor, lang: Tensor, tok: Tensor, start: Tensor, anchor: Tensor, base: Tensor, feel: Callable[[Tensor, Tensor], Tensor] | None = None, only_early: bool = False) -> Tensor:
        """all six steps from the noise `start`; feel(x1, tok) = 3D state of an estimate, shown to the next step"""
        n, w = tok.shape[1], tok.float()[..., None]
        clock = torch.tensor(STAGGERED_SCHEDULE_6, device=tok.device)[:, token_scale_ids(n, tok.device).expand(len(tok), -1)]
        y, body, last = start.float() * w, None, len(clock) - 2
        for k in range(last + 1):
            t, u = clock[k], clock[k + 1]
            x1 = self.estimate(text, text_mask, lang, y, t, tok, anchor, base, body, only_early)[0 if only_early else 1]
            if k == last:
                return x1 * w
            if feel is not None:
                body = feel(x1, tok)
            y = (y + (u - t)[..., None] * (x1 - y) / (1 - t).clamp_min(1e-4)[..., None]) * w
