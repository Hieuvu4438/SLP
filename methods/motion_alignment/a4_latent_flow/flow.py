"""Latent flow matching DiT, standardization/whitening, ODE solvers, REPA (F1), and REPA-E (F2).

Implements docs/proposal11_motion_alignment/05_flow.md §1, §3, §4 and 06_experiments.md §1, §5:
  - LatentStandardizer: FP64 per-channel mean/std with floor 0.01, zero-pad AFTER standardization,
    and optional per-group shrinkage whitening W_p = ((1 - s) C_p + s I)^{-1/2}.
  - MaskAwareLatentBatchNorm: optional non-affine mask-aware BN for REPA-E ablation.
  - LatentFlowDiT: 10-block 512-width RoPE + text cross-attn + adaLN-Zero bidirectional DiT
    with anti-leak null-token CFG dropping and prefix-depth extraction for REPA / REPA-E.
  - REPAHeads: 4 alignment MLP heads (512 -> 512 -> SiLU -> d_p) with ramp time weight g(t) = min(1, t/0.25).
  - ODE solvers: Euler / Heun / RK4 in FP32 for velocity prediction, plus exact-endpoint Euler.
  - REPA-E two-forward stop-gradient boundary: FM gradients strictly blocked at encoder while
    alignment gradients flow through x_t into encoder + first `depth` flow blocks.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from ..a4_phase_planner.planner import phase
from ..core.codec.layers import AdaLNZeroFlowBlock, FourierTimestepEmbedding, zero_pad
from ..core.data.text import masked_text_mean
from ..core.teachers.guidance import GROUP_NAMES


# ---------------------------------------------------------------------------
# Latent standardization and optional per-group shrinkage whitening (05_flow.md §1)
# ---------------------------------------------------------------------------


class LatentStandardizer(nn.Module):
    """Per-channel standardization y = (z - m) / max(std, floor) with optional per-group whitening.

    All statistics are accumulated in FP64 on clean train latents (each valid token counted once).
    Padding is always zeroed AFTER standardization and AFTER inverse standardization.
    """

    def __init__(
        self,
        dim: int,
        *,
        std_floor: float = 0.01,
        use_group_whitening: bool = False,
        whitening_shrinkage: float = 0.1,
        z_slices: dict[str, slice] | None = None,
    ):
        super().__init__()
        self.dim = int(dim)
        self.std_floor = float(std_floor)
        self.use_group_whitening = bool(use_group_whitening)
        self.whitening_shrinkage = float(whitening_shrinkage)
        self.z_slices = dict(z_slices) if z_slices is not None else {"all": slice(0, self.dim)}

        self.register_buffer("mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("raw_std", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("scale", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("whiten_mat", torch.eye(self.dim, dtype=torch.float32))
        self.register_buffer("unwhiten_mat", torch.eye(self.dim, dtype=torch.float32))
        self.metadata: dict[str, Any] = {}

    @torch.no_grad()
    def fit_from_latents(
        self,
        latents: Sequence[Tensor],
        *,
        encoder_sha256: str = "",
        preprocessing_version: str = "soke_133_v1",
    ) -> dict[str, Any]:
        """Fit FP64 mean, std, scale, and optional per-group whitening from a list of [S_i, D] tensors."""
        n_total = 0
        sum_x = np.zeros(self.dim, dtype=np.float64)
        sq_x = np.zeros(self.dim, dtype=np.float64)

        for z in latents:
            arr = z.detach().cpu().numpy().astype(np.float64)
            if arr.ndim != 2 or arr.shape[1] != self.dim:
                raise ValueError(f"Expected [S, {self.dim}], got {arr.shape}")
            if arr.shape[0] == 0:
                continue
            n_total += arr.shape[0]
            sum_x += arr.sum(axis=0)
            sq_x += np.square(arr).sum(axis=0)

        if n_total < 2:
            raise ValueError(f"Need at least 2 valid latent tokens to fit stats, got {n_total}")

        mu = sum_x / n_total
        var = np.maximum(sq_x / n_total - np.square(mu), 0.0)
        raw_sd = np.sqrt(var)
        sc = np.maximum(raw_sd, self.std_floor)

        w_mat = np.eye(self.dim, dtype=np.float64)
        uw_mat = np.eye(self.dim, dtype=np.float64)

        if self.use_group_whitening:
            # Second pass: per-group covariance on standardized y = (z - mu) / sc
            cov_sums = {
                name: np.zeros((slc.stop - slc.start, slc.stop - slc.start), dtype=np.float64)
                for name, slc in self.z_slices.items()
            }
            for z in latents:
                arr = z.detach().cpu().numpy().astype(np.float64)
                if arr.shape[0] == 0:
                    continue
                y = (arr - mu) / sc
                for name, slc in self.z_slices.items():
                    yp = y[:, slc]
                    cov_sums[name] += yp.T @ yp

            alpha = self.whitening_shrinkage
            for name, slc in self.z_slices.items():
                d_p = slc.stop - slc.start
                c_p = cov_sums[name] / max(1, n_total - 1)
                c_shrunk = (1.0 - alpha) * c_p + alpha * np.eye(d_p, dtype=np.float64)
                eigvals, eigvecs = np.linalg.eigh(c_shrunk)
                eigvals = np.maximum(eigvals, 1e-8)
                inv_sqrt = (eigvecs / np.sqrt(eigvals)) @ eigvecs.T
                pos_sqrt = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
                w_mat[slc, slc] = inv_sqrt
                uw_mat[slc, slc] = pos_sqrt

        self.mean.copy_(torch.from_numpy(mu.astype(np.float32)).to(self.mean.device))
        self.raw_std.copy_(torch.from_numpy(raw_sd.astype(np.float32)).to(self.raw_std.device))
        self.scale.copy_(torch.from_numpy(sc.astype(np.float32)).to(self.scale.device))
        self.whiten_mat.copy_(torch.from_numpy(w_mat.astype(np.float32)).to(self.whiten_mat.device))
        self.unwhiten_mat.copy_(
            torch.from_numpy(uw_mat.astype(np.float32)).to(self.unwhiten_mat.device)
        )
        self.metadata = {
            "num_tokens": int(n_total),
            "num_floored_channels": int((raw_sd < self.std_floor).sum()),
            "std_floor": self.std_floor,
            "use_group_whitening": self.use_group_whitening,
            "whitening_shrinkage": self.whitening_shrinkage,
            "encoder_sha256": encoder_sha256,
            "preprocessing_version": preprocessing_version,
        }
        return dict(self.metadata)

    def transform(self, z: Tensor, token_mask: Tensor | None = None) -> Tensor:
        """Standardize (and optionally group-whiten) z -> y, zeroing padding AFTER transform."""
        y = (z.float() - self.mean) / self.scale
        if self.use_group_whitening:
            y = y @ self.whiten_mat.T
        return zero_pad(y.to(dtype=z.dtype), token_mask)

    def inverse(self, y: Tensor, token_mask: Tensor | None = None) -> Tensor:
        """Invert standardization (and optional group-whitening) y -> z, zeroing padding."""
        yf = y.float()
        if self.use_group_whitening:
            yf = yf @ self.unwhiten_mat.T
        z = yf * self.scale + self.mean
        return zero_pad(z.to(dtype=y.dtype), token_mask)


class MaskAwareLatentBatchNorm(nn.Module):
    """Non-affine mask-aware BatchNorm for the REPA-E paper-faithful variant (05_flow.md §4)."""

    def __init__(self, dim: int, momentum: float = 0.05, eps: float = 1e-4):
        super().__init__()
        self.dim = int(dim)
        self.momentum = float(momentum)
        self.eps = float(eps)
        self.update_stats = True
        self.register_buffer("running_mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(self.dim, dtype=torch.float32))

    def init_from_standardizer(self, stdz: LatentStandardizer) -> None:
        self.running_mean.copy_(stdz.mean.float())
        self.running_var.copy_(stdz.scale.float().square())

    def forward(self, z: Tensor, token_mask: Tensor) -> Tensor:
        m = token_mask.to(torch.bool)
        zf = z.float()
        if self.training and self.update_stats and m.any():
            valid = zf[m]  # [N, D]
            b_mean = valid.mean(dim=0)
            b_var = valid.var(dim=0, unbiased=False).clamp_min(self.eps)
            with torch.no_grad():
                self.running_mean.mul_(1.0 - self.momentum).add_(b_mean.detach(), alpha=self.momentum)
                self.running_var.mul_(1.0 - self.momentum).add_(b_var.detach(), alpha=self.momentum)
            mean, var = b_mean, b_var
        else:
            mean = self.running_mean
            var = self.running_var.clamp_min(self.eps)
        y = (zf - mean) / torch.sqrt(var + self.eps)
        return zero_pad(y.to(dtype=z.dtype), m)

    def inverse(self, y: Tensor, token_mask: Tensor | None = None) -> Tensor:
        z = y.float() * torch.sqrt(self.running_var.clamp_min(self.eps) + self.eps) + self.running_mean
        return zero_pad(z.to(dtype=y.dtype), token_mask)


# ---------------------------------------------------------------------------
# Latent Flow Matching DiT (05_flow.md §3–4)
# ---------------------------------------------------------------------------


class LatentFlowDiT(nn.Module):
    """Bidirectional text-conditioned DiT flow generator (10 blocks, width 512, 8 heads, RoPE)."""

    def __init__(
        self,
        latent_dim: int = 96,
        text_dim: int = 1024,
        *,
        width: int = 512,
        heads: int = 8,
        blocks: int = 10,
        ffn_ratio: int = 4,
        dropout: float = 0.0,
        num_langs: int = 3,
        shared_modulation: bool = False,
        phase_conditioning: bool = False,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.text_dim = int(text_dim)
        self.width = int(width)
        self.heads = int(heads)
        self.num_blocks = int(blocks)
        self.shared_modulation = bool(shared_modulation)

        self.in_proj = nn.Linear(self.latent_dim, self.width)
        # RoPE rotates attention scores only. Explicit phase also differentiates
        # values and text queries when the motion input has no temporal contrast.
        self.phase_proj = nn.Linear(17, self.width) if phase_conditioning else None
        self.text_tok_proj = nn.Linear(self.text_dim, self.width)
        self.text_global_proj = nn.Linear(self.text_dim, self.width)
        self.lang_tok_emb = nn.Embedding(int(num_langs), self.width)
        self.lang_global_emb = nn.Embedding(int(num_langs), self.width)

        # Learned null text representations for CFG (05_flow.md §2 anti-leak rule)
        self.null_text_token = nn.Parameter(torch.randn(1, 1, self.width) * 0.02)
        self.null_text_global = nn.Parameter(torch.zeros(1, self.width))

        self.time_emb = FourierTimestepEmbedding(self.width)
        self.length_emb = FourierTimestepEmbedding(self.width)

        if self.shared_modulation:
            self.shared_adaLN: nn.Module | None = nn.Sequential(
                nn.SiLU(),
                nn.Linear(self.width, 9 * self.width),
            )
            nn.init.zeros_(self.shared_adaLN[1].weight)
            nn.init.zeros_(self.shared_adaLN[1].bias)
        else:
            self.shared_adaLN = None

        self.blocks = nn.ModuleList(
            [
                AdaLNZeroFlowBlock(
                    self.width,
                    self.heads,
                    ffn_ratio=ffn_ratio,
                    dropout=dropout,
                    use_own_modulation=not self.shared_modulation,
                )
                for _ in range(self.num_blocks)
            ]
        )

        # Final adaptive LayerNorm + zero-initialized output Linear 512 -> D
        self.final_norm = nn.LayerNorm(self.width, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(self.width, 2 * self.width))
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)
        self.out_proj = nn.Linear(self.width, self.latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _motion_input(self, x: Tensor, mask: Tensor) -> Tensor:
        h = self.in_proj(zero_pad(x, mask))
        if self.phase_proj is not None:
            u = phase(mask).unsqueeze(-1)
            angles = torch.pi * u * torch.arange(1, 9, device=x.device)
            features = torch.cat((2 * u - 1, angles.sin(), angles.cos()), dim=-1)
            h = h + self.phase_proj(features.to(self.phase_proj.weight.dtype))
        return zero_pad(h, mask)

    def _prepare_conditioning(
        self,
        t: Tensor,
        text_tokens: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        motion_mask: Tensor,
        text_drop_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Build (global_cond [B, W], text_kv [B, L, W], eff_text_mask [B, L]).

        For dropped samples, replaces ALL text keys/values with a single valid null token
        at index 0 (so text length never leaks through the padding mask!) and replaces
        the global text mean with ``null_text_global`` while keeping language and log(S).
        """
        bsz, l_len, _ = text_tokens.shape
        dev = text_tokens.device
        dtype = self.in_proj.weight.dtype

        t_mask = text_mask.to(device=dev, dtype=torch.bool)
        tok_proj = self.text_tok_proj(text_tokens.to(dtype=dtype))
        lang_tok = self.lang_tok_emb(lang_ids.long()).unsqueeze(1)  # [B, 1, W]
        text_kv = zero_pad(tok_proj + lang_tok, t_mask)

        mean_txt = masked_text_mean(text_tokens, t_mask).to(dtype=dtype)
        global_txt = self.text_global_proj(mean_txt)  # [B, W]

        if text_drop_mask is not None:
            drop = text_drop_mask.to(device=dev, dtype=torch.bool)
            if drop.any():
                # Build null key/value sequence of length L with ONLY position 0 valid
                null_kv = torch.zeros_like(text_kv)
                null_kv[:, 0:1, :] = self.null_text_token.to(dtype=dtype) + lang_tok
                null_mask = torch.zeros((bsz, l_len), dtype=torch.bool, device=dev)
                null_mask[:, 0] = True

                text_kv = torch.where(drop.view(bsz, 1, 1), null_kv, text_kv)
                t_mask = torch.where(drop.view(bsz, 1), null_mask, t_mask)
                global_txt = torch.where(
                    drop.view(bsz, 1),
                    self.null_text_global.to(dtype=dtype).expand(bsz, -1),
                    global_txt,
                )

        s_lens = motion_mask.to(torch.bool).sum(dim=1).float().clamp_min(1.0)
        cond = (
            global_txt
            + self.lang_global_emb(lang_ids.long()).to(dtype=dtype)
            + self.time_emb(t).to(dtype=dtype)
            + self.length_emb(torch.log(s_lens)).to(dtype=dtype)
        )
        return cond, text_kv, t_mask

    def forward_prefix(
        self,
        x_t: Tensor,
        t: Tensor,
        text_tokens: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        motion_mask: Tensor,
        *,
        depth: int = 3,
        text_drop_mask: Tensor | None = None,
    ) -> Tensor:
        """Run input projection + first ``depth`` blocks (1-indexed) and return hidden [B, S, W]."""
        if not 1 <= depth <= self.num_blocks:
            raise ValueError(f"depth must be in [1, {self.num_blocks}], got {depth}")
        mm = motion_mask.to(torch.bool)
        cond, text_kv, eff_tmask = self._prepare_conditioning(
            t, text_tokens, text_mask, lang_ids, mm, text_drop_mask=text_drop_mask
        )
        mod_override = self.shared_adaLN(cond) if self.shared_adaLN is not None else None
        h = self._motion_input(x_t, mm)
        for idx in range(depth):
            h = self.blocks[idx](
                h, cond, text_kv, motion_mask=mm, text_mask=eff_tmask, modulation_override=mod_override
            )
        return h

    def forward(
        self,
        x_t: Tensor,
        t: Tensor,
        text_tokens: Tensor,
        text_mask: Tensor,
        lang_ids: Tensor,
        motion_mask: Tensor,
        *,
        text_drop_mask: Tensor | None = None,
        return_hidden_layer: int | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        mm = motion_mask.to(torch.bool)
        cond, text_kv, eff_tmask = self._prepare_conditioning(
            t, text_tokens, text_mask, lang_ids, mm, text_drop_mask=text_drop_mask
        )
        mod_override = self.shared_adaLN(cond) if self.shared_adaLN is not None else None
        h = self._motion_input(x_t, mm)
        captured: Tensor | None = None
        for idx, blk in enumerate(self.blocks, start=1):
            h = blk(
                h, cond, text_kv, motion_mask=mm, text_mask=eff_tmask, modulation_override=mod_override
            )
            if return_hidden_layer is not None and idx == return_hidden_layer:
                captured = h

        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        h_final = zero_pad(
            self.final_norm(h) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1), mm
        )
        out = zero_pad(self.out_proj(h_final), mm)
        if return_hidden_layer is not None:
            if captured is None:
                raise ValueError(f"return_hidden_layer={return_hidden_layer} out of range 1..{self.num_blocks}")
            return out, captured
        return out


# ---------------------------------------------------------------------------
# REPA Heads (F1 & F2)
# ---------------------------------------------------------------------------


def repa_lambda_schedule(
    step: int,
    total_steps: int,
    *,
    weight: float = 0.05,
    decay_from: float = 0.30,
    end: float = 0.50,
) -> float:
    """REPA weight schedule: constant ``weight`` up to ``decay_from``, linear to 0 at ``end``."""
    if weight <= 0.0 or total_steps <= 0:
        return 0.0
    frac = step / float(max(1, total_steps))
    if frac <= decay_from:
        return float(weight)
    if end <= decay_from or frac >= end:
        return 0.0
    return float(weight) * (1.0 - (frac - decay_from) / (end - decay_from))


class REPAHeads(nn.Module):
    """4 alignment heads (512 -> 512 -> SiLU -> d_p) with time ramp g(t) = min(1, t / 0.25)."""

    def __init__(
        self,
        flow_width: int,
        teacher_dims: dict[str, int],
        *,
        group_weights: Sequence[float] = (0.20, 0.25, 0.25, 0.30),
        active_groups: Sequence[bool] = (True, True, True, True),
        time_ramp: float = 0.25,
        temporal: bool = False,
    ):
        super().__init__()
        self.time_ramp = float(time_ramp)
        self.temporal = temporal
        raw_w = {
            name: (float(w) if (on and name in teacher_dims) else 0.0)
            for name, w, on in zip(GROUP_NAMES, group_weights, active_groups, strict=True)
        }
        w_sum = sum(raw_w.values())
        self.weights = (
            {k: v / w_sum for k, v in raw_w.items()} if w_sum > 0.0 else {k: 0.0 for k in GROUP_NAMES}
        )
        self.heads = nn.ModuleDict()
        for name in GROUP_NAMES:
            if self.weights[name] > 0.0:
                if temporal:
                    self.heads[name] = nn.Conv1d(flow_width, int(teacher_dims[name]), 3, padding=1)
                    continue
                self.heads[name] = nn.Sequential(
                    nn.Linear(flow_width, flow_width),
                    nn.SiLU(),
                    nn.Linear(flow_width, int(teacher_dims[name])),
                )

    @property
    def enabled(self) -> bool:
        return any(w > 0.0 for w in self.weights.values())

    def forward(
        self,
        hidden: Tensor,
        teacher_feats: dict[str, Tensor],
        token_mask: Tensor,
        t: Tensor,
        *,
        teacher_stats: Any = None,
        teacher_valid: Tensor | None = None,
    ) -> dict[str, Tensor]:
        device = hidden.device
        zero = torch.zeros((), device=device, dtype=torch.float32)
        if not self.enabled:
            return {"loss": zero, "l_repa": zero}

        device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            m = token_mask.to(torch.bool)
            bsz = m.shape[0]
            clip_ok = (
                torch.ones(bsz, dtype=torch.bool, device=device)
                if teacher_valid is None
                else teacher_valid.to(device=device, dtype=torch.bool)
            )
            # g(t) = min(1, t / time_ramp)
            if self.time_ramp > 0.0:
                g_t = (t.float() / self.time_ramp).clamp(0.0, 1.0)  # [B]
            else:
                g_t = torch.ones_like(t.float())

            total = zero
            logs: dict[str, Tensor] = {}
            hf = hidden.float()
            for name in GROUP_NAMES:
                w = self.weights[name]
                if w <= 0.0 or name not in teacher_feats:
                    continue
                f_p = teacher_feats[name].float()
                h_use = hf
                m_use = m
                # Align temporal grid if needed
                if h_use.shape[1] != f_p.shape[1]:
                    if h_use.shape[1] > f_p.shape[1] and h_use.shape[1] % f_p.shape[1] == 0:
                        ratio = h_use.shape[1] // f_p.shape[1]
                        h_use = h_use.reshape(bsz, f_p.shape[1], ratio, h_use.shape[-1]).mean(dim=2)
                        m_use = m_use.reshape(bsz, f_p.shape[1], ratio).all(dim=2)
                    elif f_p.shape[1] > h_use.shape[1] and f_p.shape[1] % h_use.shape[1] == 0:
                        ratio = f_p.shape[1] // h_use.shape[1]
                        f_p = f_p.reshape(bsz, h_use.shape[1], ratio, f_p.shape[-1]).mean(dim=2)
                    else:
                        raise ValueError(f"Incompatible REPA grid: {h_use.shape[1]} vs {f_p.shape[1]}")

                if teacher_stats is not None and name in teacher_stats.mean:
                    f_p = teacher_stats.standardize(name, f_p)
                    act = teacher_stats.active_mask[name].to(device=device)
                else:
                    act = torch.ones(f_p.shape[-1], dtype=torch.bool, device=device)
                if not act.any():
                    continue

                targ = f_p[..., act]
                if self.temporal:
                    # iREPA over valid time positions. Never let right padding alter
                    # the teacher statistics or the last valid convolution output.
                    mask = m_use.unsqueeze(-1)
                    count = mask.sum(1, keepdim=True).clamp_min(1)
                    centered = targ - (targ * mask).sum(1, keepdim=True) / count
                    var = (centered.square() * mask).sum(1, keepdim=True) / count
                    targ = centered * torch.rsqrt(var + 1e-5)
                    proj = self.heads[name](zero_pad(h_use, m_use).transpose(1, 2)).transpose(1, 2)[..., act]
                else:
                    proj = self.heads[name](h_use)[..., act]
                p_u = proj / proj.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                t_u = targ / targ.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                cos_err = 1.0 - (p_u * t_u).sum(dim=-1)  # [B, S]

                counts = m_use.sum(1)
                keep = clip_ok & (counts > 0)
                per_clip = (cos_err * m_use).sum(1) / counts.clamp_min(1)
                g_loss = (g_t * per_clip * keep).sum() / keep.sum().clamp_min(1)
                logs[f"repa_{name}"] = g_loss
                total = total + w * g_loss

            logs["loss"] = total
            logs["l_repa"] = total
            return logs


# ---------------------------------------------------------------------------
# Flow Matching losses (F0 / F1 / F2) & deterministic ODE sampling
# ---------------------------------------------------------------------------


def masked_flow_mse(pred: Tensor, target: Tensor, token_mask: Tensor) -> Tensor:
    """Per-clip mean squared error over valid (S_b, D) entries, then mean across batch in FP32."""
    m = token_mask.to(dtype=torch.float32)  # [B, S]
    sq = (pred.float() - target.float()).square().mean(dim=-1)  # [B, S]
    counts = m.sum(dim=1)
    valid = counts > 0
    if not valid.any():
        return pred.new_zeros((), dtype=torch.float32)
    per_clip = (sq * m).sum(dim=1) / counts.clamp_min(1.0)
    return per_clip[valid].mean()


def sample_flow_pair(
    y: Tensor,
    token_mask: Tensor,
    *,
    source_std: float = 1.0,
    t: Tensor | None = None,
    eps: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Draw t ~ U(0,1) per clip, eps ~ N(0, source_std^2 I) zeroed on padding, x_t = (1-t)*eps + t*y."""
    bsz = y.shape[0]
    m = token_mask.to(torch.bool)
    if t is None:
        t = torch.rand(bsz, device=y.device, dtype=torch.float32, generator=generator)
    else:
        t = t.to(device=y.device, dtype=torch.float32)
    if eps is None:
        eps = torch.randn(y.shape, device=y.device, dtype=torch.float32, generator=generator) * float(
            source_std
        )
    else:
        eps = eps.to(device=y.device, dtype=torch.float32)
    eps = zero_pad(eps, m)
    t_view = t.view(bsz, 1, 1)
    x_t = zero_pad((1.0 - t_view) * eps + t_view * y.float(), m)
    return x_t, eps, t


def trajectory_error(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Mean per-clip error of pooled residuals, including partial final bins."""
    residual = zero_pad(pred.float() - target.float(), mask)
    losses = []
    for k in (4, 12):
        pad = (-mask.shape[1]) % k
        counts = torch.nn.functional.pad(mask.float(), (0, pad)).unflatten(1, (-1, k)).sum(2)
        sums = torch.nn.functional.pad(residual, (0, 0, 0, pad)).unflatten(1, (-1, k)).sum(2)
        means = sums / counts.clamp_min(1).unsqueeze(-1)
        losses.append(masked_flow_mse(means, torch.zeros_like(means), counts > 0))
    return torch.stack(losses).mean()


def compute_flow_step(
    flow: LatentFlowDiT,
    y: Tensor,
    token_mask: Tensor,
    text_tokens: Tensor,
    text_mask: Tensor,
    lang_ids: Tensor,
    *,
    prediction: str = "velocity",
    source_std: float = 1.0,
    text_drop_prob: float = 0.1,
    repa_heads: REPAHeads | None = None,
    repa_layer: int = 3,
    repa_weight: float = 0.0,
    trajectory_weight: float = 0.0,
    teacher_feats: dict[str, Tensor] | None = None,
    teacher_stats: Any = None,
    teacher_valid: Tensor | None = None,
    t: Tensor | None = None,
    eps: Tensor | None = None,
    text_drop_mask: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """Compute F0 (pure FM) or F1 (FM + REPA) loss on standardized latent ``y``."""
    if prediction not in ("velocity", "endpoint"):
        raise ValueError(f"prediction must be 'velocity' or 'endpoint', got {prediction!r}")
    bsz = y.shape[0]
    m = token_mask.to(torch.bool)
    x_t, eps, t = sample_flow_pair(y, m, source_std=source_std, t=t, eps=eps, generator=generator)

    if text_drop_mask is None and text_drop_prob > 0.0 and flow.training:
        text_drop_mask = torch.rand(bsz, device=y.device, generator=generator) < float(text_drop_prob)

    use_repa = (
        repa_heads is not None
        and repa_heads.enabled
        and repa_weight > 0.0
        and teacher_feats is not None
    )
    if use_repa:
        pred, hidden = flow(
            x_t.to(dtype=flow.in_proj.weight.dtype),
            t,
            text_tokens,
            text_mask,
            lang_ids,
            m,
            text_drop_mask=text_drop_mask,
            return_hidden_layer=repa_layer,
        )
    else:
        pred = flow(
            x_t.to(dtype=flow.in_proj.weight.dtype),
            t,
            text_tokens,
            text_mask,
            lang_ids,
            m,
            text_drop_mask=text_drop_mask,
        )
        hidden = None

    target = (y.float() - eps) if prediction == "velocity" else y.float()
    loss_fm = masked_flow_mse(pred, target, m)
    out: dict[str, Tensor] = {"loss": loss_fm, "l_fm": loss_fm}

    if trajectory_weight:
        # Coarse endpoint errors survive token noise and correspond to the slow
        # trajectory. Use the flow output directly, without a train-only head.
        y_hat = x_t + (1 - t[:, None, None]) * pred.float() if prediction == "velocity" else pred.float()
        loss_slow = trajectory_error(y_hat, y, m)
        out["l_trajectory"] = loss_slow
        out["loss"] = out["loss"] + trajectory_weight * loss_slow

    if use_repa and hidden is not None and repa_heads is not None and teacher_feats is not None:
        rep_out = repa_heads(
            hidden,
            teacher_feats,
            m,
            t,
            teacher_stats=teacher_stats,
            teacher_valid=teacher_valid,
        )
        out["l_repa"] = rep_out["l_repa"]
        out["loss"] = out["loss"] + float(repa_weight) * rep_out["l_repa"]
    return out


def compute_repa_e_flow_losses(
    flow: LatentFlowDiT,
    repa_heads: REPAHeads,
    y_live: Tensor,
    token_mask: Tensor,
    text_tokens: Tensor,
    text_mask: Tensor,
    lang_ids: Tensor,
    teacher_feats: dict[str, Tensor],
    *,
    prediction: str = "velocity",
    source_std: float = 1.0,
    text_drop_prob: float = 0.1,
    repa_layer: int = 3,
    stop_fm_at_encoder: bool = True,
    teacher_stats: Any = None,
    teacher_valid: Tensor | None = None,
    t: Tensor | None = None,
    eps: Tensor | None = None,
    text_drop_mask: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """REPA-E two-forward stop-gradient boundary (05_flow.md §4).

    Forward 1 (FM):
      Uses ``y0 = y_live.detach()`` (when ``stop_fm_at_encoder=True``) in BOTH ``x_t`` and ``target``
      so FM gradients NEVER reach the encoder.
    Forward 2 (REPA-E):
      Uses live ``y_live`` in ``x_t_live = (1 - t)*eps + t*y_live`` through ``flow.forward_prefix``
      so alignment gradients flow into the encoder + first ``repa_layer`` flow blocks + REPA heads.
    """
    bsz = y_live.shape[0]
    m = token_mask.to(torch.bool)
    y_fm = y_live.detach() if stop_fm_at_encoder else y_live

    x_t_fm, eps, t = sample_flow_pair(
        y_fm, m, source_std=source_std, t=t, eps=eps, generator=generator
    )
    if text_drop_mask is None and text_drop_prob > 0.0 and flow.training:
        text_drop_mask = torch.rand(bsz, device=y_live.device, generator=generator) < float(
            text_drop_prob
        )

    # Forward 1: Flow Matching loss (no grad to encoder when stop_fm_at_encoder=True)
    pred = flow(
        x_t_fm.to(dtype=flow.in_proj.weight.dtype),
        t,
        text_tokens,
        text_mask,
        lang_ids,
        m,
        text_drop_mask=text_drop_mask,
    )
    target = (y_fm.float() - eps) if prediction == "velocity" else y_fm.float()
    loss_fm = masked_flow_mse(pred, target, m)

    # Forward 2: Prefix alignment loss with live gradient path through y_live -> x_t_live -> encoder
    t_view = t.view(bsz, 1, 1)
    x_t_live = zero_pad((1.0 - t_view) * eps + t_view * y_live.float(), m)
    h_prefix = flow.forward_prefix(
        x_t_live.to(dtype=flow.in_proj.weight.dtype),
        t,
        text_tokens,
        text_mask,
        lang_ids,
        m,
        depth=repa_layer,
        text_drop_mask=text_drop_mask,
    )
    rep_out = repa_heads(
        h_prefix,
        teacher_feats,
        m,
        t,
        teacher_stats=teacher_stats,
        teacher_valid=teacher_valid,
    )
    return {
        "l_fm": loss_fm,
        "l_repa": rep_out["l_repa"],
        "t": t,
        "eps": eps,
    }


# ---------------------------------------------------------------------------
# Deterministic per-sample noise seeding & FP32 ODE integration (05_flow.md §3)
# ---------------------------------------------------------------------------


def stable_sample_seed(clip_id: str, train_seed: int, sample_idx: int = 0) -> int:
    """Deterministic 63-bit seed from SHA-256 of (clip_id, train_seed, sample_idx)."""
    raw = f"{clip_id}|{int(train_seed)}|{int(sample_idx)}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


@dataclass
class SampleStats:
    nfe: int
    branch_evals: int


@torch.no_grad()
def integrate_ode(
    field_fn: Callable[[Tensor, Tensor], Tensor],
    x0: Tensor,
    *,
    steps: int = 5,
    solver: str = "euler",
    prediction: str = "velocity",
    mask: Tensor | None = None,
) -> tuple[Tensor, int]:
    """Integrate flow ODE from t=0 to t=1 in FP32. Returns (x1, nfe_count).

    - velocity prediction: supports ``euler`` (N), ``heun`` (2N), ``rk4`` (4N).
    - endpoint prediction: supports ``euler`` (N) where final step sets x = y_hat directly
      without dividing by (1 - t) at t = 1 (05_flow.md §3).
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if prediction not in ("velocity", "endpoint"):
        raise ValueError(f"Unknown prediction {prediction!r}")
    if prediction == "endpoint" and solver != "euler":
        raise ValueError(f"Endpoint prediction only supports solver='euler', got {solver!r}")
    if solver not in ("euler", "heun", "rk4"):
        raise ValueError(f"Unknown solver {solver!r}; expected euler, heun, or rk4")

    x = zero_pad(x0.float(), mask)
    bsz = x.shape[0]
    dt = 1.0 / float(steps)
    nfe = 0

    def _eval(state: Tensor, t_scalar: float) -> Tensor:
        nonlocal nfe
        t_vec = torch.full((bsz,), t_scalar, device=state.device, dtype=torch.float32)
        out = field_fn(state, t_vec).float()
        nfe += 1
        return zero_pad(out, mask)

    if prediction == "endpoint":
        for k in range(steps):
            t_k = k * dt
            y_hat = _eval(x, t_k)
            if k == steps - 1:
                x = y_hat
            else:
                v = (y_hat - x) / (1.0 - t_k)
                x = zero_pad(x + dt * v, mask)
        return x, nfe

    # Velocity prediction
    if solver == "euler":
        for k in range(steps):
            v = _eval(x, k * dt)
            x = zero_pad(x + dt * v, mask)
    elif solver == "heun":
        for k in range(steps):
            t_k = k * dt
            t_next = min(1.0, (k + 1) * dt)
            v1 = _eval(x, t_k)
            x_pred = zero_pad(x + dt * v1, mask)
            v2 = _eval(x_pred, t_next)
            x = zero_pad(x + 0.5 * dt * (v1 + v2), mask)
    elif solver == "rk4":
        for k in range(steps):
            t_k = k * dt
            t_mid = min(1.0, t_k + 0.5 * dt)
            t_next = min(1.0, (k + 1) * dt)
            k1 = _eval(x, t_k)
            k2 = _eval(zero_pad(x + 0.5 * dt * k1, mask), t_mid)
            k3 = _eval(zero_pad(x + 0.5 * dt * k2, mask), t_mid)
            k4 = _eval(zero_pad(x + dt * k3, mask), t_next)
            x = zero_pad(x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), mask)
    return x, nfe


@torch.no_grad()
def sample_flow_latents(
    flow: LatentFlowDiT,
    text_tokens: Tensor,
    text_mask: Tensor,
    lang_ids: Tensor,
    token_lengths: Tensor,
    *,
    clip_ids: Sequence[str],
    train_seed: int = 0,
    sample_idx: int = 0,
    steps: int = 5,
    solver: str = "euler",
    prediction: str = "velocity",
    cfg: float = 1.0,
    source_std: float = 1.0,
) -> tuple[Tensor, Tensor, SampleStats]:
    """Generate standardized latents ``y [B, S_max, D]`` using deterministic per-clip noise."""
    bsz = len(clip_ids)
    dev = text_tokens.device
    max_s = int(token_lengths.max().item())
    token_mask = (
        torch.arange(max_s, device=dev).unsqueeze(0) < token_lengths.to(dev).unsqueeze(1)
    )

    x0 = torch.zeros((bsz, max_s, flow.latent_dim), device=dev, dtype=torch.float32)
    for b, cid in enumerate(clip_ids):
        s_b = int(token_lengths[b].item())
        seed = stable_sample_seed(cid, train_seed, sample_idx)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn((s_b, flow.latent_dim), generator=gen, dtype=torch.float32) * float(
            source_std
        )
        x0[b, :s_b] = noise.to(dev)

    use_cfg = float(cfg) != 1.0
    drop_all = torch.ones(bsz, dtype=torch.bool, device=dev)
    branch_evals = 0
    model_dtype = flow.in_proj.weight.dtype

    def _field(state: Tensor, t_vec: Tensor) -> Tensor:
        nonlocal branch_evals
        vc = flow(
            state.to(dtype=model_dtype),
            t_vec,
            text_tokens,
            text_mask,
            lang_ids,
            token_mask,
            text_drop_mask=None,
        ).float()
        branch_evals += 1
        if not use_cfg:
            return vc
        vu = flow(
            state.to(dtype=model_dtype),
            t_vec,
            text_tokens,
            text_mask,
            lang_ids,
            token_mask,
            text_drop_mask=drop_all,
        ).float()
        branch_evals += 1
        return vu + float(cfg) * (vc - vu)

    y_hat, nfe = integrate_ode(
        _field,
        x0,
        steps=steps,
        solver=solver,
        prediction=prediction,
        mask=token_mask,
    )
    return y_hat, token_mask, SampleStats(nfe=nfe, branch_evals=branch_evals)
