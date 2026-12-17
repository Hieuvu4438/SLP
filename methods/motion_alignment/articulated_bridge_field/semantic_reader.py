"""Train-only Nonlinear-Text / Linear-Path Contrastive Functional Reader + Exact Gaussian Pullback.

Key theorem:
  Let Phi(y) in R^{M x D} be a fixed multi-scale temporal-binning operator (linear in latent path y),
  W_M in R^{(M*D) x E} be a bias-free linear motion map, and q_phi(c) in R^E be an arbitrarily
  nonlinear text encoder normalized to unit sphere. Then the cross-modal similarity
      S(c, y) = <q_phi(c), Phi(y) W_M> = <q_phi(c) W_M^T, Phi(y)> = <F_phi(c), Phi(y)>
  is STRICTLY LINEAR in the latent path y!

  Consequently, under a Gaussian Path Field y | (c, S) ~ N(mu, A K A^T), the decision margin
  against any hard negative caption c^-:
      M_{c, c^-}(y) = <F_phi(c) - F_phi(c^-), Phi(y)>
  follows an EXACT closed-form Gaussian distribution whose mean, variance (accounting for ALL
  cross-time and cross-articulator covariances via pullback B^T A^T f), and expected hinge
  shortfall E[max(0, margin - M)] are computed analytically without Monte Carlo variance.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..a4_phase_planner.planner import phase
from ..ordered_path_field.semantic_path import analysis, expected_shortfall


def multiscale_temporal_basis(mask: Tensor, bin_scales: Sequence[int] = (4, 8)) -> Tensor:
    """Stack multi-scale normalized triangular temporal bins -> [B, sum(bin_scales), S]."""
    return torch.cat([analysis(mask, int(b)) for b in bin_scales], dim=1)


class ContrastiveLinearPathReader(nn.Module):
    """Nonlinear text-to-functional encoder paired with a strictly linear multi-scale path map.

    Trained strictly on the train split via multi-positive symmetric InfoNCE (zero SiCLIP leakage).
    """

    def __init__(
        self,
        text_dim: int = 1024,
        latent_dim: int = 96,
        *,
        bin_scales: Sequence[int] = (4, 8),
        embed_dim: int = 256,
        hidden_dim: int = 256,
        heads: int = 4,
        num_langs: int = 3,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.text_dim = int(text_dim)
        self.latent_dim = int(latent_dim)
        self.bin_scales = tuple(int(b) for b in bin_scales)
        self.total_bins = sum(self.bin_scales)
        self.embed_dim = int(embed_dim)

        # Strictly linear (no bias, no nonlinearity) motion projection for exact Gaussian pullback
        self.motion_proj = nn.Linear(self.total_bins * self.latent_dim, self.embed_dim, bias=False)

        # Nonlinear text tower: project mBART tokens + multi-bin attention pooling + residual MLP
        self.text_in = nn.Sequential(nn.LayerNorm(self.text_dim), nn.Linear(self.text_dim, hidden_dim))
        self.lang_emb = nn.Embedding(num_langs, hidden_dim)
        self.text_block = nn.TransformerEncoderLayer(
            hidden_dim,
            heads,
            3 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.bin_queries = nn.Parameter(torch.randn(1, self.total_bins, hidden_dim) * 0.02)
        self.cross = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.text_head = nn.Sequential(
            nn.LayerNorm(self.total_bins * hidden_dim),
            nn.Linear(self.total_bins * hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, self.embed_dim),
        )
        # Learnable log-temperature for InfoNCE training + fixed calibrated gain for pullback margins
        self.logit_scale = nn.Parameter(torch.tensor(2.65926))  # log(1 / 0.07)
        self.register_buffer("motion_rms", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("margin_gain", torch.tensor(1.0, dtype=torch.float32))

    def encode_text(self, tokens: Tensor, text_mask: Tensor, lang_ids: Tensor) -> Tensor:
        """Encode text -> L2-normalized embedding q_phi(c) of shape [B, E]."""
        tm = text_mask.to(torch.bool)
        h = self.text_in(tokens.float()) + self.lang_emb(lang_ids.long()).unsqueeze(1)
        h = self.text_block(h, src_key_padding_mask=~tm)
        bsz = h.shape[0]
        q = self.bin_queries.expand(bsz, -1, -1)
        # Soft monotonic bias from bin centers to token phase so temporal bins align with text order
        u_bins = torch.cat(
            [(torch.arange(b, device=h.device, dtype=torch.float32) + 0.5) / b for b in self.bin_scales]
        )  # [M]
        v_tok = phase(tm)  # [B, L]
        bias = -(u_bins[None, :, None] - v_tok[:, None, :]).square() / (2.0 * 0.25**2)
        bias = bias.masked_fill(~tm[:, None, :], -torch.inf)
        bias_h = bias.unsqueeze(1).expand(bsz, self.cross.num_heads, -1, -1).reshape(
            bsz * self.cross.num_heads, self.total_bins, tm.shape[1]
        )
        pooled = self.cross(q, h, h, attn_mask=bias_h, need_weights=False)[0]
        emb = self.text_head(pooled.flatten(1))
        return F.normalize(emb, dim=-1, eps=1e-6)

    def encode_motion_linear(self, y: Tensor, token_mask: Tensor) -> Tensor:
        """Strictly linear map Phi(y) W_M / motion_rms -> [B, E]."""
        agg = multiscale_temporal_basis(token_mask, self.bin_scales)  # [B, M, S]
        pooled = (agg @ y.float()).flatten(1)  # [B, M*D]
        return self.motion_proj(pooled) / self.motion_rms.clamp_min(1e-4)

    def text_to_path_functional(self, tokens: Tensor, text_mask: Tensor, lang_ids: Tensor) -> Tensor:
        """Map text c -> linear functional F_phi(c) in R^{B x M x D} with calibrated margin gain."""
        q = self.encode_text(tokens, text_mask, lang_ids)  # [B, E]
        # motion_proj.weight has shape [E, M*D] -> q @ W gives [B, M*D]
        scale = self.margin_gain / self.motion_rms.clamp_min(1e-4)
        func = (q @ self.motion_proj.weight) * scale
        return func.view(q.shape[0], self.total_bins, self.latent_dim)

    def contrastive_loss(
        self,
        y: Tensor,
        token_mask: Tensor,
        tokens: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        labels: Tensor,
    ) -> dict[str, Tensor]:
        """Multi-positive symmetric InfoNCE keeping motion_proj strictly linear in y."""
        q = self.encode_text(tokens, text_mask, lang_ids)  # unit-norm [B, E]
        zm_raw = self.motion_proj((multiscale_temporal_basis(token_mask, self.bin_scales) @ y.float()).flatten(1))
        # Normalize using batch RMS (scalar, not per-sample norm!) so linearity is preserved at eval
        rms = zm_raw.norm(dim=-1).mean().clamp_min(1e-4)
        if self.training:
            with torch.no_grad():
                self.motion_rms.mul_(0.95).add_(rms.detach() * 0.05)
        zm = zm_raw / rms
        scale = self.logit_scale.exp().clamp(1.0, 40.0)
        logits = (zm @ q.T) * scale  # [B, B]

        pos = (labels[:, None] == labels[None, :])
        pos_f = pos.float()
        has_neg = (~pos).any(dim=1)
        if not has_neg.all():
            zero = logits.new_zeros(())
            return {"loss": zero, "acc": zero}

        l_m2t = -((F.log_softmax(logits, dim=1) * pos_f).sum(dim=1) / pos_f.sum(dim=1)).mean()
        l_t2m = -((F.log_softmax(logits.T, dim=1) * pos_f).sum(dim=1) / pos_f.sum(dim=1)).mean()
        # Mild norm regularization prevents motion_proj scaling degeneracy
        reg = 0.01 * (zm.norm(dim=-1) - 1.0).square().mean()
        loss = 0.5 * (l_m2t + l_t2m) + reg
        acc = (logits.argmax(dim=1) == torch.arange(len(logits), device=logits.device)).float().mean()
        return {"loss": loss, "acc": acc}

    @torch.no_grad()
    def calibrate_margin_gain(self, functionals: Tensor, pooled_y: Tensor) -> float:
        """Set margin_gain so off-diagonal negative score std equals 1.0 (matches unit hinge margin)."""
        f_flat = functionals.flatten(1).float()
        y_flat = pooled_y.flatten(1).float()
        neg = (y_flat * f_flat.roll(1, dims=0)).sum(dim=1)
        gain = float(1.0 / max(float(neg.std().item()), 1e-4))
        self.margin_gain.fill_(gain)
        return gain


def exact_gaussian_semantic_shortfall(
    mu: Tensor,
    pullback_fn,
    token_mask: Tensor,
    functionals: Tensor,
    positive_mask: Tensor,
    *,
    bin_scales: Sequence[int] = (4, 8),
    temperature: float = 0.55,
    top_k_neg: int = 6,
    margin: float = 1.0,
) -> dict[str, Tensor]:
    """Exact analytical Gaussian expected hinge shortfall E[relu(margin - <Delta F, Phi(y)>)]!

    Args:
        mu:            [B, S, D] conditional path mean
        pullback_fn:   callable mapping token-space fields [B, K, S, D] -> white-driver coeffs [B, K, C, L_drv]
        token_mask:    [B, S] bool
        functionals:   [B, M, D] calibrated text functionals F_phi(c) from frozen train-only reader
        positive_mask: [B, B] bool (True for same-caption positive pairs)
    """
    agg = multiscale_temporal_basis(token_mask, bin_scales)  # [B, M, S]
    pooled_mu = agg @ mu.float()  # [B, M, D]
    logits = pooled_mu.flatten(1) @ functionals.flatten(1).float().T  # [B, B]

    k_neg = min(len(logits) - 1, int(top_k_neg))
    if k_neg < 1:
        zero = mu.new_zeros(())
        return {"loss": zero, "mean_margin": zero, "margin_std": zero}

    bad_vals, neg_idx = logits.detach().masked_fill(positive_mask, -torch.inf).topk(k_neg, dim=1)
    valid = bad_vals.isfinite()  # [B, K]
    if not valid.any():
        zero = mu.new_zeros(())
        return {"loss": zero, "mean_margin": zero, "margin_std": zero}

    # Difference functional Delta F = F(c_i) - F(c_neg) in [B, K, M, D]
    delta_f = functionals.float()[:, None] - functionals.float()[neg_idx]  # [B, K, M, D]
    # Lift to token space: fields[b, k, s, d] = sum_m agg[b, m, s] * delta_f[b, k, m, d]
    fields = torch.einsum("bms,bkmd->bksd", agg, delta_f)  # [B, K, S, D]

    # Exact Gaussian mean & variance of margin M = <fields, y>
    mean_m = torch.einsum("bsd,bksd->bk", mu.float(), fields)
    coeffs = pullback_fn(fields)  # [B, K, drivers, L_drv]
    var_m = (float(temperature) ** 2) * coeffs.float().square().sum(dim=(-1, -2))

    shortfall = expected_shortfall(mean_m, var_m, float(margin))
    loss = (shortfall * valid).sum() / valid.sum().clamp_min(1.0)
    return {
        "loss": loss,
        "mean_margin": (mean_m * valid).sum() / valid.sum().clamp_min(1.0),
        "margin_std": (var_m.clamp_min(1e-12).sqrt() * valid).sum() / valid.sum().clamp_min(1.0),
    }


def exact_gaussian_semantic_shortfall_global_bank(
    mu: Tensor,
    pullback_fn,
    token_mask: Tensor,
    batch_functionals: Tensor,
    batch_labels: Tensor,
    bank_functionals: Tensor,
    bank_labels: Tensor,
    *,
    bin_scales: Sequence[int] = (4, 8),
    temperature: float = 0.55,
    top_k_neg: int = 8,
    margin: float = 2.0,
) -> dict[str, Tensor]:
    """Mine hardest non-identical captions from the ENTIRE train functional bank [N_train, M, D]
    and compute exact closed-form Gaussian expected hinge shortfall E[relu(margin - M)]."""
    agg = multiscale_temporal_basis(token_mask, bin_scales)  # [B, M, S]
    pooled_mu = agg @ mu.float()  # [B, M, D]
    q_flat = pooled_mu.flatten(1)  # [B, M*D]
    bank_flat = bank_functionals.flatten(1).float()  # [N, M*D]

    with torch.no_grad():
        scores = q_flat @ bank_flat.T  # [B, N]
        same = batch_labels[:, None] == bank_labels[None, :]
        scores = scores.masked_fill(same, -torch.inf)
        k_neg = min(int(top_k_neg), max(1, bank_flat.shape[0] - 1))
        bad_vals, neg_idx = scores.topk(k_neg, dim=1)
        valid = bad_vals.isfinite()

    if not valid.any():
        zero = mu.new_zeros(())
        return {"loss": zero, "mean_margin": zero, "margin_std": zero}

    neg_funcs = bank_functionals[neg_idx].float()  # [B, K, M, D]
    delta_f = batch_functionals.float()[:, None] - neg_funcs  # [B, K, M, D]
    fields = torch.einsum("bms,bkmd->bksd", agg, delta_f)  # [B, K, S, D]

    mean_m = torch.einsum("bsd,bksd->bk", mu.float(), fields)
    coeffs = pullback_fn(fields)
    var_m = (float(temperature) ** 2) * coeffs.float().square().sum(dim=(-1, -2))

    shortfall = expected_shortfall(mean_m, var_m, float(margin))
    loss = (shortfall * valid).sum() / valid.sum().clamp_min(1.0)
    return {
        "loss": loss,
        "mean_margin": (mean_m * valid).sum() / valid.sum().clamp_min(1.0),
        "margin_std": (var_m.clamp_min(1e-12).sqrt() * valid).sum() / valid.sum().clamp_min(1.0),
    }
