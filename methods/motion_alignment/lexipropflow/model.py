"""Method 8: LexiPropFlow — Lexical-Scale Token-Focused 3D Proprioceptive Flow (Single-Encoder mBART).

Directly resolves the 3-corpus long-sentence & lexical-focus bottlenecks diagnosed across
PHOENIX-2014T, CSL-Daily, and How2Sign while keeping ONE single clean text encoder (mBART):
  1. Multi-Scale Local Syntactic Text Conv (k=3, 5 depthwise residual) before the text adapter:
     composes multi-token compounds/idioms into local sign-unit representations.
  2. Lexical-Scale Adaptive Monotonic Cross-Attention:
     replaces length-blind normalized Gaussian bias -alpha_h * (phi_s - psi_j)^2 (which blurs
     8-12 words together on 35-word CSL/How2Sign sentences!) with token-index-scaled bias
     -alpha_h * (L_eff * (phi_s - psi_j))^2 with diverse per-head bandwidths spanning global
     prosody (bw ~ 0.015) to razor-sharp 1-2 sign lexical focus (bw ~ 0.75).
  3. Interleaved with RoPE Temporal Self-Attention, Elastic Lexical-Duration Field, and 4-Step
     Closed-Loop 150-D 3D Proprioceptive Geometric Feedback Flow Head.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.codec.layers import TemporalTransformerBlock
from ..kineflow_llm.kinematic_flow import ArticulatedKinematicFlowHead
from ..kineflow_llm.qwen_backbone import PART_DIMS, ElasticDurationField, fourier_phase_embed


class MultiScaleTextConv(nn.Module):
    """Masked multi-scale depthwise residual text conv (k=3, 5) for compound/idiom sign composition."""

    def __init__(self, width: int, dropout: float = 0.12):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv3 = nn.Conv1d(width, width, kernel_size=3, padding=1, groups=width)
        self.conv5 = nn.Conv1d(width, width, kernel_size=5, padding=2, groups=width)
        self.mix = nn.Sequential(
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, h: Tensor, mask: Tensor) -> Tensor:
        mf = mask.float().unsqueeze(-1)
        x = (self.norm(h) * mf).transpose(1, 2)  # [B, W, L]
        c3 = self.conv3(x).transpose(1, 2)
        c5 = self.conv5(x).transpose(1, 2)
        delta = self.mix(torch.cat([c3, c5], dim=-1))
        return (h + delta) * mf


class LexicalScaleCrossAttention(nn.Module):
    """Multi-head cross-attention with token-index-scaled monotonic Gaussian lexical focus."""

    def __init__(self, width: int, heads: int = 8, dropout: float = 0.10):
        super().__init__()
        assert width % heads == 0
        self.width = int(width)
        self.heads = int(heads)
        self.head_dim = width // heads
        self.norm_q = nn.LayerNorm(width)
        self.norm_kv = nn.LayerNorm(width)
        self.q_proj = nn.Linear(width, width)
        self.kv_proj = nn.Linear(width, width * 2)
        self.out_proj = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        # Per-head positive lexical bandwidths in token-index units:
        # softplus(log_bw) spans ~0.015 (broad clause/prosody) to ~0.75 (sharp 1-2 sign lexical focus!)
        targets = torch.logspace(math.log10(0.015), math.log10(0.75), heads)
        init_raw = torch.log(torch.expm1(targets).clamp_min(1e-4))
        self.log_bw = nn.Parameter(init_raw)

    def forward(
        self,
        x: Tensor,
        kv: Tensor,
        kv_mask: Tensor,
        motion_phase: Tensor,
        text_phase: Tensor,
        motion_mask: Tensor,
        eff_text_len: Tensor,
    ) -> Tensor:
        bsz, seq_s, _ = x.shape
        seq_l = kv.shape[1]
        q = self.q_proj(self.norm_q(x)).view(bsz, seq_s, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(self.norm_kv(kv)).chunk(2, dim=-1)
        k = k.view(bsz, seq_l, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_l, self.heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Token-index-scaled monotonic Gaussian bias: -alpha_h * (L_eff * (phi_s - psi_j))^2
        bw = F.softplus(self.log_bw)[None, :, None, None]  # [1, H, 1, 1]
        scale = eff_text_len.float().clamp(4.0, 48.0)[:, None, None, None]  # [B, 1, 1, 1]
        tok_dist_sq = ((motion_phase[:, None, :, None] - text_phase[:, None, None, :]) * scale).square()
        logits = logits - bw * tok_dist_sq
        logits = logits.masked_fill(~kv_mask[:, None, None, :].bool(), -1e9)
        attn = self.drop(F.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_s, self.width)
        return (x + self.drop(self.out_proj(out))) * motion_mask.float().unsqueeze(-1)


class _LexiCrossAttnBlock(nn.Module):
    """Interleaved Lexical-Scale Cross-Attention + FFN + RoPE Temporal Self-Attention."""

    def __init__(self, width: int, heads: int = 8, dropout: float = 0.12):
        super().__init__()
        self.xattn = LexicalScaleCrossAttention(width, heads=heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * 3),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 3, width),
            nn.Dropout(dropout),
        )
        self.self_blk = TemporalTransformerBlock(width, heads=heads, dropout=dropout)

    def forward(
        self,
        x: Tensor,
        kv: Tensor,
        kv_mask: Tensor,
        motion_phase: Tensor,
        text_phase: Tensor,
        motion_mask: Tensor,
        eff_text_len: Tensor,
    ) -> Tensor:
        mf = motion_mask.float().unsqueeze(-1)
        x = self.xattn(x, kv, kv_mask, motion_phase, text_phase, motion_mask, eff_text_len)
        x = (x + self.ffn(self.ffn_norm(x))) * mf
        x = self.self_blk(x, motion_mask)
        return x * mf


class LexiPropFlowTransducer(nn.Module):
    """Single-encoder (mBART) Lexical-Scale Transducer with Multi-Scale Text Conv & Elastic Duration."""

    def __init__(
        self,
        text_dim: int = 1024,
        *,
        width: int = 512,
        heads: int = 8,
        layers: int = 6,
        text_layers: int = 3,
        dropout: float = 0.16,
        text_token_drop: float = 0.10,
        latent_dim: int = 96,
        num_langs: int = 3,
    ):
        super().__init__()
        self.text_dim = int(text_dim)
        self.width = int(width)
        self.heads = int(heads)
        self.layers = int(layers)
        self.text_layers = int(text_layers)
        self.dropout = float(dropout)
        self.text_token_drop = float(text_token_drop)
        self.latent_dim = int(latent_dim)

        self.text_in = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.lang_text = nn.Embedding(num_langs, width)
        self.text_conv = MultiScaleTextConv(width, dropout=dropout)
        self.text_encoder = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=width,
                    nhead=heads,
                    dim_feedforward=width * 3,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(text_layers)
            ]
        )
        self.text_norm = nn.LayerNorm(width)

        self.duration_field = ElasticDurationField(
            hidden_dim=width,
            num_langs=num_langs,
            lang_dim=32,
            mlp_dim=256,
            dropout=dropout,
            min_tokens=16,
            max_tokens=220,
        )

        self.text_phase_emb = nn.Sequential(
            nn.Linear(33, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, width),
        )
        self.motion_lang = nn.Embedding(num_langs, width)
        self.motion_init = nn.Sequential(
            nn.Linear(34, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

        self.blocks = nn.ModuleList(
            [_LexiCrossAttnBlock(width, heads=heads, dropout=dropout) for _ in range(layers)]
        )
        self.out_norm = nn.LayerNorm(width)
        self.anchor_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(width, width // 2),
                    nn.SiLU(),
                    nn.Linear(width // 2, d),
                )
                for d in PART_DIMS
            ]
        )

    def encode_text(
        self,
        text_tokens: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        tm = text_mask.to(torch.bool)
        h = self.text_in(text_tokens.float()) + self.lang_text(lang_ids.long())[:, None, :]
        h = h * tm.float().unsqueeze(-1)
        h = self.text_conv(h, tm)
        for blk in self.text_encoder:
            h = blk(h, src_key_padding_mask=~tm)
        h = self.text_norm(h) * tm.float().unsqueeze(-1)
        dur_out = self.duration_field(h, tm, lang_ids)
        return h, dur_out

    def decode_states(
        self,
        h_text: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        motion_mask: Tensor,
        *,
        text_phase: Tensor | None = None,
    ) -> dict[str, Tensor]:
        dev = h_text.device
        bsz, seq_l, _ = h_text.shape
        seq_s = motion_mask.shape[1]
        tm = text_mask.to(torch.bool)
        mm = motion_mask.to(torch.bool)

        eff_t_len = tm.float().sum(dim=1).clamp_min(1.0)
        if text_phase is None:
            text_phase = ((torch.arange(seq_l, device=dev, dtype=torch.float32)[None] + 0.5) / eff_t_len[:, None]).clamp(0.0, 1.0)

        if self.training and self.text_token_drop > 0.0 and seq_l > 2:
            keep = torch.rand((bsz, seq_l), device=dev) >= self.text_token_drop
            keep[:, 0] = True
            tm_eff = tm & keep
        else:
            tm_eff = tm

        kv = (h_text.float() + self.text_phase_emb(fourier_phase_embed(text_phase, 33))) * tm_eff.float().unsqueeze(-1)

        m_lens = mm.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        m_phase = ((torch.arange(seq_s, device=dev, dtype=torch.float32)[None] + 0.5) / m_lens).clamp(0.0, 1.0)
        log_len = torch.log(m_lens / 60.0).expand(bsz, seq_s).unsqueeze(-1)
        x = self.motion_init(torch.cat([fourier_phase_embed(m_phase, 33), log_len], dim=-1))
        x = (x + self.motion_lang(lang_ids.long())[:, None, :]) * mm.float().unsqueeze(-1)

        for blk in self.blocks:
            x = blk(x, kv, tm_eff, m_phase, text_phase, mm, eff_t_len)

        z_kin = self.out_norm(x) * mm.float().unsqueeze(-1)
        mu = torch.cat([head(z_kin) for head in self.anchor_heads], dim=-1) * mm.float().unsqueeze(-1)
        return {"z_kin": z_kin, "mu_anchor": mu}


def build_lexipropflow_flow_head(
    *,
    width: int = 512,
    heads: int = 8,
    layers: int = 4,
    dropout: float = 0.12,
    sigma_body: float = 0.28,
    sigma_hand: float = 0.55,
) -> ArticulatedKinematicFlowHead:
    return ArticulatedKinematicFlowHead(
        llm_dim=width,
        latent_dim=96,
        width=width,
        heads=heads,
        layers=layers,
        dropout=dropout,
        sigma_body=sigma_body,
        sigma_hand=sigma_hand,
    )
