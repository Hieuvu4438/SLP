"""Mask-aware temporal/part neural layers with RoPE and adaLN-Zero conditioning.

Every temporal layer enforces strict padding independence:
  - Padded positions are zeroed before and after every Conv1D and residual sublayer.
  - Key padding masks prevent valid queries from attending to padded keys.
  - Part-axis attention operates exclusively on valid timesteps.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def zero_pad(x: Tensor, mask: Tensor | None) -> Tensor:
    """Zero out padded positions where ``mask`` is False. Supports [B, L, ...] and [B, L]."""
    if mask is None:
        return x
    m = mask.to(dtype=x.dtype)
    while m.ndim < x.ndim:
        m = m.unsqueeze(-1)
    return x * m


def _rope_cos_sin(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
) -> tuple[Tensor, Tensor]:
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, half]
    cos = torch.cos(freqs)[None, None, :, :]  # [1, 1, L, half]
    sin = torch.sin(freqs)[None, None, :, :]  # [1, 1, L, half]
    return cos, sin


def apply_rope(q: Tensor, k: Tensor, base: float = 10000.0) -> tuple[Tensor, Tensor]:
    """Apply 1-D Rotary Position Embedding to Q and K of shape [B, H, L, head_dim]."""
    seq_len = q.shape[-2]
    head_dim = q.shape[-1]
    cos, sin = _rope_cos_sin(seq_len, head_dim, q.device, base=base)

    def _rotate(x: Tensor) -> Tensor:
        dtype = x.dtype
        xf = x.float()
        x1 = xf[..., 0::2]
        x2 = xf[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2).to(dtype=dtype)

    return _rotate(q), _rotate(k)


class TemporalResBlock(nn.Module):
    """Pre-LN -> Conv1D(k=3, same padding, dilation) -> GELU -> Conv1D(k=1) + residual.

    Zeros padded positions before and after each Conv1D so valid outputs are invariant to
    trailing padding in a batch.
    """

    def __init__(self, dim: int, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        h = zero_pad(self.norm(x), mask)
        h = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h = zero_pad(self.act(h), mask)
        h = self.drop(h)
        h = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        h = zero_pad(h, mask)
        return zero_pad(x + h, mask)


class MultiHeadSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention with optional RoPE and strict key-padding masking."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.1, use_rope: bool = True):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = float(dropout)
        self.use_rope = bool(use_rope)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        key_mask: Tensor | None = None,
        attn_mask_2d: Tensor | None = None,
    ) -> Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_rope:
            q, k = apply_rope(q, k)

        # Build boolean mask where True = allowed to attend
        sdpa_mask: Tensor | None = None
        if key_mask is not None:
            km = key_mask.to(torch.bool)
            # Ensure no completely empty key row causes NaN in softmax
            empty_row = ~km.any(dim=-1, keepdim=True)
            km_safe = km | empty_row
            sdpa_mask = km_safe[:, None, None, :]  # [B, 1, 1, L]
        if attn_mask_2d is not None:
            m2 = attn_mask_2d.to(device=x.device, dtype=torch.bool)[None, None, :, :]
            sdpa_mask = m2 if sdpa_mask is None else (sdpa_mask & m2)

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(bsz, seq_len, dim)
        out = self.proj_drop(self.proj(out))
        return zero_pad(out, key_mask)


class MultiHeadCrossAttention(nn.Module):
    """Cross-attention from motion queries [B, S, D] to text keys/values [B, L, D]."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        *,
        query_mask: Tensor | None = None,
        context_mask: Tensor | None = None,
    ) -> Tensor:
        bsz, s_len, dim = x.shape
        c_len = context.shape[1]
        q = self.q_proj(x).reshape(bsz, s_len, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(context).reshape(bsz, c_len, 2, self.heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        sdpa_mask: Tensor | None = None
        if context_mask is not None:
            cm = context_mask.to(torch.bool)
            empty_row = ~cm.any(dim=-1, keepdim=True)
            cm_safe = cm | empty_row
            sdpa_mask = cm_safe[:, None, None, :]  # [B, 1, 1, L]

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(bsz, s_len, dim)
        out = self.proj_drop(self.out_proj(out))
        return zero_pad(out, query_mask)


class FeedForward(nn.Module):
    def __init__(self, dim: int, ffn_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        hidden = int(dim * ffn_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        h = self.drop1(self.act(self.fc1(x)))
        h = self.drop2(self.fc2(h))
        return zero_pad(h, mask)


class TemporalTransformerBlock(nn.Module):
    """Pre-LN bidirectional temporal Transformer block with RoPE and strict padding zeroing."""

    def __init__(
        self,
        dim: int,
        heads: int,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        use_rope: bool = True,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, heads, dropout=dropout, use_rope=use_rope)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_ratio=ffn_ratio, dropout=dropout)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        x = zero_pad(x + self.attn(zero_pad(self.norm1(x), mask), key_mask=mask), mask)
        x = zero_pad(x + self.ffn(zero_pad(self.norm2(x), mask), mask=mask), mask)
        return x


class PartSelfAttentionBlock(nn.Module):
    """Self-attention across the P part tokens at each valid timestep (no RoPE on part axis).

    Processes ONLY valid timesteps (``token_mask == True``) so padded positions never enter
    softmax and remain exact zero.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        cross_part: bool = True,
    ):
        super().__init__()
        self.cross_part = bool(cross_part)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, heads, dropout=dropout, use_rope=False)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_ratio=ffn_ratio, dropout=dropout)

    def forward(self, x: Tensor, token_mask: Tensor | None = None) -> Tensor:
        """x: [B, S, P, D], token_mask: [B, S] bool."""
        bsz, s_len, n_parts, dim = x.shape
        flat = x.reshape(bsz * s_len, n_parts, dim)
        attn_2d = (
            None
            if self.cross_part
            else torch.eye(n_parts, dtype=torch.bool, device=x.device)
        )

        if token_mask is None:
            h = flat + self.attn(self.norm1(flat), attn_mask_2d=attn_2d)
            h = h + self.ffn(self.norm2(h))
            return h.reshape(bsz, s_len, n_parts, dim)

        valid_idx = token_mask.to(torch.bool).reshape(-1)
        out = torch.zeros_like(flat)
        if valid_idx.any():
            sel = flat[valid_idx]  # [N_valid, P, D]
            h = sel + self.attn(self.norm1(sel), attn_mask_2d=attn_2d)
            h = h + self.ffn(self.norm2(h))
            out[valid_idx] = h.to(out.dtype)
        return out.reshape(bsz, s_len, n_parts, dim)


class FourierTimestepEmbedding(nn.Module):
    """Sinusoidal Fourier embedding + 2-layer SiLU MLP for continuous scalar inputs (t or log S)."""

    def __init__(self, out_dim: int, freq_dim: int = 256, max_period: float = 10000.0):
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.max_period = float(max_period)
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, values: Tensor) -> Tensor:
        """values: [B] scalar tensor -> [B, out_dim]."""
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=values.device, dtype=torch.float32)
            / max(half, 1)
        )
        args = values.float().unsqueeze(-1) * freqs.unsqueeze(0)  # [B, half]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.freq_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNZeroFlowBlock(nn.Module):
    """Bidirectional DiT block with RoPE self-attn, text cross-attn, FFN, and adaLN-Zero.

    Produces (shift, scale, gate) for all 3 sublayers (9 * dim) with gates initialized to 0.
    Supports passing an external shared modulation MLP if ``shared_modulation=True``.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        ffn_ratio: int = 4,
        dropout: float = 0.0,
        use_own_modulation: bool = True,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = MultiHeadSelfAttention(dim, heads, dropout=dropout, use_rope=True)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = MultiHeadCrossAttention(dim, heads, dropout=dropout)

        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ffn = FeedForward(dim, ffn_ratio=ffn_ratio, dropout=dropout)

        if use_own_modulation:
            self.adaLN_modulation: nn.Module | None = nn.Sequential(
                nn.SiLU(),
                nn.Linear(dim, 9 * dim),
            )
            nn.init.zeros_(self.adaLN_modulation[1].weight)
            nn.init.zeros_(self.adaLN_modulation[1].bias)
        else:
            self.adaLN_modulation = None

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        text_kv: Tensor,
        *,
        motion_mask: Tensor | None = None,
        text_mask: Tensor | None = None,
        modulation_override: Tensor | None = None,
    ) -> Tensor:
        if modulation_override is not None:
            mod = modulation_override
        elif self.adaLN_modulation is not None:
            mod = self.adaLN_modulation(cond)
        else:
            raise RuntimeError("No modulation MLP or override supplied to AdaLNZeroFlowBlock")

        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = mod.chunk(9, dim=-1)

        h1 = zero_pad(_modulate(self.norm1(x), s1, sc1), motion_mask)
        x = zero_pad(x + g1.unsqueeze(1) * self.self_attn(h1, key_mask=motion_mask), motion_mask)

        h2 = zero_pad(_modulate(self.norm2(x), s2, sc2), motion_mask)
        x = zero_pad(
            x
            + g2.unsqueeze(1)
            * self.cross_attn(h2, text_kv, query_mask=motion_mask, context_mask=text_mask),
            motion_mask,
        )

        h3 = zero_pad(_modulate(self.norm3(x), s3, sc3), motion_mask)
        x = zero_pad(x + g3.unsqueeze(1) * self.ffn(h3, mask=motion_mask), motion_mask)
        return x
