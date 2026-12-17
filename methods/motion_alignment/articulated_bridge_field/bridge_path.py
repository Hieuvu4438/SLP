"""Articulated Semantic-Bridge Path Field (BridgePathField) + Analytical Woodbury Bridge Conditioning.

A single-pass, non-stationary, part-factored Gaussian Process over standardized 96-D A4 latent paths:
    y | (c, S) ~ N(mu_theta(c, S), Sigma_theta(c, S))
    y_i = mu_i(c, S) + tau * A_i(c, S) (B * eps)_i,   eps ~ N(0, I)

Architectural innovations over Codex's 1.3M PathField:
  1. Deep 4-layer interleaved Cross-Attention + RoPE Temporal Self-Attention backbone (width 320,
     8 heads, ~6.5M params) with LEARNED per-head monotonic Gaussian alignment bandwidths sigma_h.
  2. Part-factored mean and loading heads aligned to A4's [body(24), lhand(24), rhand(24), coord(24)]:
     - K_global=8 shared multi-scale filter pairs coupled across all 4 parts (global coordination)
     - K_local=4 dedicated local filter pairs per part (fine-grained articulator dynamics)
     - Zero rank-64 bottleneck (full 24x24 loading capacity per part, exact block-sparse lag covariance).
  3. Exact analytical pullback B^T A^T f for closed-form Gaussian semantic margin risk.
  4. Articulator-aware closed-form Woodbury Bridge Conditioning constraining coarse multi-bin
     integrals of BOTH 12-joint upper-body AND 2x21-joint hand physical readouts with separate
     slacks (slack_body, slack_hand).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..a4_phase_planner.planner import phase
from ..core.codec.layers import MultiHeadSelfAttention, zero_pad
from ..ordered_path_field.ordered_path import filter_covariance
from ..ordered_path_field.semantic_path import analysis

PART_DIMS: tuple[int, int, int, int] = (24, 24, 24, 24)


def make_filter_bank(n_drivers: int, radius: int, lo_scale: float, hi_scale: float) -> Tensor:
    """Create [n_drivers, 2, 2*radius+1] unit-norm orthogonal even/odd Gaussian derivative filters."""
    t = torch.arange(-radius, radius + 1, dtype=torch.float32)
    scales = torch.logspace(math.log10(lo_scale), math.log10(hi_scale), n_drivers)[:, None]
    g = torch.exp(-0.5 * (t / scales).square())
    return F.normalize(torch.stack((g, t * g), dim=1), dim=-1)


class _LearnedMonotonicCrossAttnBlock(nn.Module):
    """Interleaved Learned-Bandwidth Monotonic Cross-Attn + RoPE Self-Attn + GELU FFN."""

    def __init__(self, width: int, heads: int, dropout: float = 0.12, ffn_ratio: int = 3):
        super().__init__()
        if heads % 2 != 0:
            raise ValueError(f"heads must be even, got {heads}")
        self.width = width
        self.heads = heads
        self.half_heads = heads // 2

        self.norm_q = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        # Learned positive per-head alignment bandwidths for the first half of heads
        init_sigmas = torch.logspace(math.log10(0.08), math.log10(0.40), self.half_heads)
        self.raw_sigma = nn.Parameter(torch.log(torch.expm1((init_sigmas - 0.04).clamp_min(1e-3))))

        self.norm_sa = nn.LayerNorm(width)
        self.self_attn = MultiHeadSelfAttention(width, heads, dropout=dropout, use_rope=True)

        self.norm_ff = nn.LayerNorm(width)
        hidden = width * ffn_ratio
        self.ffn = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    @property
    def sigmas(self) -> Tensor:
        return F.softplus(self.raw_sigma) + 0.04

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        *,
        motion_mask: Tensor,
        text_mask: Tensor,
        u_motion: Tensor,
        v_text: Tensor,
    ) -> Tensor:
        bsz, s_len, _ = x.shape
        l_len = memory.shape[1]
        tm = text_mask.to(torch.bool)
        mm = motion_mask.to(torch.bool)

        # Build per-head attention bias: first half monotonic Gaussian with learned sigma_h, second half free
        sq_dist = (u_motion[:, :, None] - v_text[:, None, :]).square()  # [B, S, L]
        inv_2var = -0.5 / self.sigmas.square()  # [H/2]
        mono_bias = sq_dist[:, None, :, :] * inv_2var[None, :, None, None]  # [B, H/2, S, L]
        free_bias = torch.zeros_like(mono_bias)
        bias = torch.cat([mono_bias, free_bias], dim=1)  # [B, H, S, L]
        bias = bias.masked_fill(~tm[:, None, None, :], -torch.inf)
        bias_flat = bias.reshape(bsz * self.heads, s_len, l_len).to(dtype=x.dtype)

        q = zero_pad(self.norm_q(x), mm)
        ca_out = self.cross(q, memory, memory, attn_mask=bias_flat, need_weights=False)[0]
        x = zero_pad(x + ca_out, mm)

        sa_out = self.self_attn(zero_pad(self.norm_sa(x), mm), key_mask=mm)
        x = zero_pad(x + sa_out, mm)

        ff_out = self.ffn(zero_pad(self.norm_ff(x), mm))
        return zero_pad(x + ff_out, mm)


class BridgePathField(nn.Module):
    """Part-factored deep non-stationary Gaussian Path Field for 1-pass 3D SLP."""

    def __init__(
        self,
        text_dim: int = 1024,
        part_dims: Sequence[int] = PART_DIMS,
        *,
        width: int = 256,
        heads: int = 8,
        layers: int = 3,
        text_layers: int = 2,
        k_global: int = 8,
        k_local: int = 4,
        radius: int = 14,
        dropout: float = 0.20,
        text_token_drop: float = 0.10,
        num_langs: int = 3,
    ):
        super().__init__()
        self.part_dims = tuple(int(d) for d in part_dims)
        self.n_parts = len(self.part_dims)
        self.dim = sum(self.part_dims)
        self.width = int(width)
        self.heads = int(heads)
        self.layers = int(layers)
        self.text_layers = int(text_layers)
        self.k_global = int(k_global)
        self.k_local = int(k_local)
        self.radius = int(radius)
        self.text_token_drop = float(text_token_drop)
        self.n_drivers = self.k_global + self.n_parts * self.k_local  # default 8 + 4*4 = 24
        self.n_filtered = 2 * self.n_drivers                          # default 48
        self.part_eff_channels = 2 * (self.k_global + self.k_local)   # default 24 per part

        # Multi-scale filter banks: global (broader scales 0.6..6.0) + local (sharper 0.5..3.0)
        g_bank = make_filter_bank(self.k_global, self.radius, 0.60, 6.00)
        l_banks = [make_filter_bank(self.k_local, self.radius, 0.50, 3.00) for _ in range(self.n_parts)]
        self.register_buffer("bank", torch.cat([g_bank, *l_banks], dim=0))  # [n_drivers, 2, 2r+1]

        self.text_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.text_lang_emb = nn.Embedding(num_langs, width)
        self.text_blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    heads,
                    3 * width,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(self.text_layers)
            ]
        )
        self.text_norm = nn.LayerNorm(width)
        self.lang_emb = nn.Embedding(num_langs, width)
        self.n_harmonics = 12
        q_in_dim = 2 + 2 * self.n_harmonics  # 26
        self.query_mlp = nn.Sequential(nn.Linear(q_in_dim, width), nn.SiLU(), nn.Linear(width, width))

        self.blocks = nn.ModuleList(
            [_LearnedMonotonicCrossAttnBlock(width, heads, dropout=dropout) for _ in range(layers)]
        )
        self.final_norm = nn.LayerNorm(width)

        # Part-factored mean and loading heads (no rank bottleneck!)
        self.mean_heads = nn.ModuleList([nn.Linear(width, d) for d in self.part_dims])
        self.load_heads = nn.ModuleList(
            [nn.Linear(width, d * self.part_eff_channels) for d in self.part_dims]
        )
        for head in self.load_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.base_loads = nn.ParameterList(
            [nn.Parameter(torch.randn(d, self.part_eff_channels) * 0.65) for d in self.part_dims]
        )

    def _assemble_full_loading(self, part_loads: list[Tensor]) -> Tensor:
        """Scatter per-part [B, S, d_p, 2*(k_g + k_l)] into block-structured [B, S, D, 2*n_drivers]."""
        bsz, s_len = part_loads[0].shape[:2]
        dev = part_loads[0].device
        dtype = part_loads[0].dtype
        full = torch.zeros((bsz, s_len, self.dim, self.n_filtered), device=dev, dtype=dtype)
        g_ch = 2 * self.k_global
        l_ch = 2 * self.k_local
        d_off = 0
        for p_idx, (dp, lp) in enumerate(zip(self.part_dims, part_loads, strict=True)):
            full[:, :, d_off : d_off + dp, :g_ch] = lp[..., :g_ch]
            l_start = g_ch + p_idx * l_ch
            full[:, :, d_off : d_off + dp, l_start : l_start + l_ch] = lp[..., g_ch:]
            d_off += dp
        return full

    def forward(
        self,
        tokens: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        motion_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return (mu [B, S, D], load [B, S, D, 2*n_drivers]) in FP32."""
        mm = motion_mask.to(torch.bool)
        tm = text_mask.to(torch.bool)
        u = phase(mm)
        v = phase(tm)
        harmonics = torch.arange(1, self.n_harmonics + 1, device=u.device, dtype=torch.float32)
        ang = u.unsqueeze(-1) * harmonics * math.pi
        log_len = mm.sum(dim=1, keepdim=True).float().clamp_min(1.0).log().expand_as(u)
        q_feat = torch.cat(
            [(2.0 * u - 1.0).unsqueeze(-1), log_len.unsqueeze(-1), ang.sin(), ang.cos()], dim=-1
        )
        h = zero_pad(
            self.query_mlp(q_feat.to(dtype=self.query_mlp[0].weight.dtype))
            + self.lang_emb(lang_ids.long()).unsqueeze(1),
            mm,
        )
        # Random text token dropout during training prevents caption memorization on small corpora
        eff_tm = tm
        if self.training and self.text_token_drop > 0.0:
            keep = torch.rand(tm.shape, device=tm.device) >= self.text_token_drop
            keep[:, 0] = True  # always keep at least one valid token
            eff_tm = tm & keep
        mem = zero_pad(
            self.text_proj(tokens.to(dtype=self.text_proj[1].weight.dtype))
            + self.text_lang_emb(lang_ids.long()).unsqueeze(1),
            eff_tm,
        )
        for tblk in self.text_blocks:
            mem = zero_pad(tblk(mem, src_key_padding_mask=~eff_tm), eff_tm)
        mem = zero_pad(self.text_norm(mem), eff_tm)

        for blk in self.blocks:
            h = blk(h, mem, motion_mask=mm, text_mask=eff_tm, u_motion=u, v_text=v)
        h = zero_pad(self.final_norm(h), mm)

        scale = 1.0 / math.sqrt(self.part_eff_channels)
        mu_parts: list[Tensor] = []
        load_parts: list[Tensor] = []
        for p_idx, dp in enumerate(self.part_dims):
            mu_p = self.mean_heads[p_idx](h).float()
            raw_l = self.load_heads[p_idx](h).float().unflatten(-1, (dp, self.part_eff_channels))
            lp = (raw_l + self.base_loads[p_idx].float()) * scale
            mu_parts.append(mu_p)
            load_parts.append(lp)

        mu = zero_pad(torch.cat(mu_parts, dim=-1), mm)
        load = self._assemble_full_loading(load_parts) * mm.float()[:, :, None, None]
        return mu, load

    def drive_filters(self, noise: Tensor) -> Tensor:
        """Apply filter bank B: noise [B, n_drivers, S + 2r] -> h [B, S, 2*n_drivers]."""
        return F.conv1d(
            noise.float(), self.bank.flatten(0, 1).unsqueeze(1), groups=self.n_drivers
        ).transpose(1, 2)

    def realize(self, mu: Tensor, load: Tensor, noise: Tensor, temperature: float = 1.0) -> Tensor:
        """Realize one stochastic path y = mu + tau * A (B * eps)."""
        h = self.drive_filters(noise)
        return mu + float(temperature) * (load @ h.unsqueeze(-1)).squeeze(-1)

    def pullback(self, load: Tensor, fields: Tensor) -> Tensor:
        """Exact adjoint B^T A^T f: fields [B, K, S, D] -> coeffs [B, K, n_drivers, S + 2r]."""
        h = torch.einsum("bsde,bksd->bkes", load.float(), fields.float())
        bsz, k_cnt, e_dim, s_len = h.shape
        return F.conv_transpose1d(
            h.reshape(bsz * k_cnt, e_dim, s_len),
            self.bank.flatten(0, 1).unsqueeze(1),
            groups=self.n_drivers,
        ).unflatten(0, (bsz, k_cnt))

    def lag_covariances(self, lags: Sequence[int] = (0, 1, 3, 6)) -> dict[int, Tensor]:
        return {int(lag): filter_covariance(self.bank, int(lag)) for lag in lags}


def fit_articulator_readouts(
    y_train: Tensor,
    body_pts: Tensor,
    hand_pts: Tensor,
    *,
    ridge: float = 1e-3,
) -> dict[str, tuple[Tensor, Tensor, Tensor]]:
    """Fit exact train-only affine ridge readouts from standardized latents -> 3D body & hand points.

    Args:
        y_train:  [N, D] standardized train latents
        body_pts: [N, 36] 12 pelvis-relative upper-body joints (m)
        hand_pts: [N, 36] wrist-relative fingertips+MCPs of both hands (m)
    """
    x = y_train.to(torch.float64)
    x_mean = x.mean(dim=0)
    xc = x - x_mean
    gram = xc.T @ xc + len(x) * float(ridge) * torch.eye(x.shape[1], device=x.device, dtype=torch.float64)

    out: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    for name, pts in (("body", body_pts), ("hand", hand_pts)):
        p = pts.to(torch.float64)
        scale = p.std(dim=0).clamp_min(0.005)
        pn = p / scale
        p_mean = pn.mean(dim=0)
        w = torch.linalg.solve(gram, xc.T @ (pn - p_mean))
        b = p_mean - x_mean @ w
        out[name] = (w.float(), b.float(), scale.float())
    return out


def condition_articulator_bridge(
    load: Tensor,
    mask: Tensor,
    bank: Tensor,
    noise: Tensor,
    readouts: dict[str, tuple[Tensor, Tensor, Tensor]],
    *,
    bins_body: int = 4,
    bins_hand: int = 3,
    slack_body: float = 0.18,
    slack_hand: float = 0.25,
) -> Tensor:
    """Exact closed-form Woodbury Gaussian bridge conditioning with separate body & hand slacks.

    Conditions white noise ``noise`` [B, n_drivers, S+2r] so coarse temporal integrals of
    body and hand physical residuals stay within soft Gaussian tolerances ``(slack_body, slack_hand)``,
    returning filtered features ``h_cond [B, S, 2*n_drivers]``.
    """
    n_drivers = len(bank)
    row_blocks: list[Tensor] = []
    inv_var_blocks: list[Tensor] = []

    for part, n_bins, slack in (
        ("body", int(bins_body), float(slack_body)),
        ("hand", int(bins_hand), float(slack_hand)),
    ):
        if part not in readouts or n_bins < 1 or slack <= 0.0:
            continue
        w = readouts[part][0].to(device=load.device, dtype=torch.float32)  # [D, P_part]
        weights = analysis(mask, n_bins)  # [B, F, S]
        obs = w.T @ load.float()  # [B, S, P_part, 2*n_drivers]
        coeff = weights[:, :, None, None, :] * obs.permute(0, 2, 3, 1)[:, None]  # [B, F, P, E, S]
        bsz, f_cnt, p_cnt, e_dim, s_len = coeff.shape
        p_mat = F.conv_transpose1d(
            coeff.reshape(bsz * f_cnt * p_cnt, e_dim, s_len),
            bank.flatten(0, 1).unsqueeze(1),
            groups=n_drivers,
        ).view(bsz, f_cnt * p_cnt, -1)  # [B, M_part, n_drivers*(S+2r)]
        p_mat = F.normalize(p_mat, dim=-1, eps=1e-6) / slack
        row_blocks.append(p_mat)
        inv_var_blocks.append(torch.ones((f_cnt * p_cnt,), device=load.device, dtype=torch.float32))

    if not row_blocks:
        return F.conv1d(
            noise.float(), bank.flatten(0, 1).unsqueeze(1), groups=n_drivers
        ).transpose(1, 2)

    # Stacked scaled observation operator P_tilde = P / slack -> posterior covariance (I + P_tilde^T P_tilde)^{-1}
    p_all = torch.cat(row_blocks, dim=1)  # [B, M_tot, N_noise]
    gram = (p_all @ p_all.transpose(-1, -2)).double()  # [B, M_tot, M_tot]
    eigvals, eigvecs = torch.linalg.eigh(gram)
    eigvals = eigvals.clamp_min(0.0)
    r = (1.0 + eigvals).sqrt()
    # Exact symmetric square root of (I + P^T P)^{-1}: I - P^T U diag(1 / (r*(r+1))) U^T P
    factor = (1.0 / (r * (r + 1.0))).float()
    v = p_all.transpose(-1, -2) @ eigvecs.float()  # [B, N_noise, M_tot]
    flat = noise.float().flatten(1).unsqueeze(-1)
    adj = flat - v @ (factor.unsqueeze(-1) * (v.transpose(-1, -2) @ flat))
    return F.conv1d(
        adj.view_as(noise), bank.flatten(0, 1).unsqueeze(1), groups=n_drivers
    ).transpose(1, 2)


def bridge_moment_objective(
    mu: Tensor,
    load: Tensor,
    y: Tensor,
    body_pts: Tensor,
    hand_pts: Tensor,
    mask: Tensor,
    readouts: dict[str, tuple[Tensor, Tensor, Tensor]],
    covs: dict[int, Tensor],
) -> tuple[Tensor, Tensor]:
    """Sample-free Stage-1 distributional pre-fit: latent mean + 3D body/hand readout + multi-lag moments."""
    m = mask.to(torch.bool)

    def _avg(v: Tensor, m_cur: Tensor) -> Tensor:
        mf = m_cur.float()
        return ((v * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)).mean()

    # 1. Latent conditional mean MSE
    pos = _avg((mu - y.float()).square().mean(dim=-1), m)

    # 2. Physical 3D body + hand readout error on mean trajectory
    geo = mu.new_zeros(())
    sym_lag = mu.new_zeros(())
    for name, pts, w_g in (("body", body_pts, 0.5), ("hand", hand_pts, 0.5)):
        w, b, scale = readouts[name]
        truth = pts.float() / scale
        pred = mu @ w + b
        geo = geo + w_g * _avg(((truth - pred).square().mean(dim=-1) + 1e-5).sqrt(), m)
        res = truth - pred.detach()
        obs = w.T @ load  # [B, S, P, E]
        part_sym = mu.new_zeros(())
        for lag, cov in covs.items():
            end = mu.shape[1] - lag
            if end < 1:
                continue
            target = res[:, :end, :, None] * res[:, lag:, None, :]
            pred_cov = (obs[:, :end] @ cov) @ obs[:, lag:].transpose(-1, -2)
            part_sym = part_sym + _avg((pred_cov - target).square().mean(dim=(-1, -2)), m[:, lag:])
        sym_lag = sym_lag + w_g * (part_sym / max(1, len(covs)))

    # 3. Full latent residual covariance (diagonal + Gram Frobenius ||L L^T - r r^T||_F^2)
    r = y.float() - mu.detach()
    power = _avg((load.square().sum(dim=-1) - r.square()).square().mean(dim=-1), m)
    gram = load.transpose(-1, -2) @ load
    proj = r.unsqueeze(-2) @ load
    corr = (
        gram.square().sum(dim=(-1, -2))
        - 2.0 * proj.square().sum(dim=(-1, -2))
        + r.square().sum(dim=-1).square()
    ) / float(r.shape[-1] ** 2)
    shape_loss = _avg(corr, m)

    loss = pos + 0.65 * geo + 0.025 * power + 0.45 * shape_loss + 0.15 * sym_lag
    return loss, torch.stack([pos, geo, power, shape_loss, sym_lag]).detach()
