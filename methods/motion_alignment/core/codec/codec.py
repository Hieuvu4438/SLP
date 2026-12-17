"""Structured multi-part motion codec (AE / VAE), flat ablation, direct identity, and SSL predictor.

Implements docs/proposal11_motion_alignment/04_codec.md §1–5 and 05_flow.md §1:
  - PartedMotionCodec:
      * 3 input branches (body+face 43, lhand 45, rhand 45), optional delta concat (86/90/90)
      * Shared hand trunk (default) or independent hand trunks (ablations ii/iii)
      * Configurable stride s in {1, 2, 4} and latent z_dims (default [24, 24, 24, 24] = 96D)
      * 4-part fusion (learned coord token + 2 rounds of part-axis attn & shared temporal attn)
      * Decoder takes ONLY z and token_mask (zero encoder skip connections)
      * Supports AE and VAE (logvar clipped to [-12, 4], per-element valid KL mean)
      * Supports optional decoder latent noise injection (EMA per-channel std, stop-grad)
      * Supports masked-view SSL / EMA-JEPA predictor (finger chain / hand span / arm pair)
  - FlatMotionCodec: single flat 133D trunk ablation (i).
  - DirectIdentityCodec: zero-parameter stride-1 133D passthrough for direct flow baseline (D).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..data.pose import (
    BODY_PART_DIM,
    LHAND_PART_DIM,
    POSE_DIM,
    RHAND_PART_DIM,
    append_deltas,
    downsample_mask,
    frame_deltas,
    join_pose_parts,
    split_pose_parts,
)
from .layers import (
    PartSelfAttentionBlock,
    TemporalResBlock,
    TemporalTransformerBlock,
    zero_pad,
)

# SMPL-X 15-joint hand finger chains (each joint = 3 axis-angle dims inside the 45-D hand slice):
#   index: 0..2 (0:9), middle: 3..5 (9:18), pinky: 6..8 (18:27), ring: 9..11 (27:36), thumb: 12..14 (36:45)
FINGER_CHANNEL_SLICES: tuple[tuple[int, int], ...] = (
    (0, 9),
    (9, 18),
    (18, 27),
    (27, 36),
    (36, 45),
)

# SMPL-X upper body 10 joints (0:30):
#   4=L_shoulder (12:15), 5=R_shoulder (15:18), 6=L_elbow (18:21), 7=R_elbow (21:24),
#   8=L_wrist (24:27), 9=R_wrist (27:30)
ARM_PAIR_BODY_CHANNELS: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((12, 15), (18, 21)),  # left shoulder + left elbow
    ((18, 21), (24, 27)),  # left elbow + left wrist
    ((15, 18), (21, 24)),  # right shoulder + right elbow
    ((21, 24), (27, 30)),  # right elbow + right wrist
)


@dataclass
class CodecEncodeOutput:
    """Outputs from codec.encode(x, frame_mask)."""

    z: Tensor                                  # [B, S, D] (sampled if VAE train, else mu)
    mu: Tensor                                 # [B, S, D] clean deterministic latent / posterior mean
    logvar: Tensor | None                      # [B, S, D] or None for AE
    token_mask: Tensor                         # [B, S] bool
    z_parts: dict[str, Tensor] = field(default_factory=dict)  # group -> [B, S, d_g] (clean mu!)
    fusion_tokens: Tensor | None = None        # [B, S, P, W] for SSL view
    kl_loss: Tensor | None = None              # scalar FP32 mean KL (or None for AE)


@dataclass
class CodecOutput:
    """Outputs from codec.forward(x, frame_mask)."""

    recon: Tensor                              # [B, T, 133]
    enc: CodecEncodeOutput
    z_decoded: Tensor                          # [B, S, D] latent actually passed to decoder


def vae_kl_mean(mu: Tensor, logvar: Tensor, token_mask: Tensor) -> Tensor:
    """Mean KL over valid (B, S, D) entries: 0.5 * mean(mu^2 + exp(logvar) - 1 - logvar)."""
    m = token_mask.to(dtype=torch.float32)  # [B, S]
    kl_elem = 0.5 * (mu.float().square() + logvar.float().exp() - 1.0 - logvar.float())  # [B, S, D]
    kl_tok = kl_elem.mean(dim=-1)  # [B, S]
    counts = m.sum(dim=1)
    valid = counts > 0
    if not valid.any():
        return mu.new_zeros((), dtype=torch.float32)
    per_clip = (kl_tok * m).sum(dim=1) / counts.clamp_min(1.0)
    return per_clip[valid].mean()


class _PartEncoderTrunk(nn.Module):
    """Residual temporal blocks -> frame-concat downsample -> temporal Transformer blocks."""

    def __init__(
        self,
        width: int = 192,
        heads: int = 6,
        stride: int = 2,
        dilations: Sequence[int] = (1, 2),
        temporal_blocks: int = 2,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.width = int(width)
        self.stride = int(stride)
        self.res_blocks = nn.ModuleList(
            [TemporalResBlock(width, dilation=int(d), dropout=dropout) for d in dilations]
        )
        self.down = nn.Linear(width * self.stride, width) if self.stride > 1 else nn.Identity()
        self.temporal_blocks = nn.ModuleList(
            [
                TemporalTransformerBlock(
                    width, heads, ffn_ratio=ffn_ratio, dropout=dropout, use_rope=True
                )
                for _ in range(temporal_blocks)
            ]
        )

    def forward(self, h: Tensor, frame_mask: Tensor) -> tuple[Tensor, Tensor]:
        for blk in self.res_blocks:
            h = blk(h, frame_mask)
        bsz, t_len, width = h.shape
        token_mask = downsample_mask(frame_mask, self.stride)
        if self.stride > 1:
            if t_len % self.stride != 0:
                raise ValueError(f"Frame length {t_len} not divisible by stride {self.stride}")
            h = h.reshape(bsz, t_len // self.stride, width * self.stride)
            h = zero_pad(self.down(h), token_mask)
        for blk in self.temporal_blocks:
            h = blk(h, token_mask)
        return h, token_mask


class _LatentHead(nn.Module):
    """LayerNorm + Linear projecting width -> d (AE) or 2*d (VAE) with no output nonlinearity."""

    def __init__(self, in_dim: int, out_dim: int, kind: str = "ae", logvar_clip: tuple[float, float] = (-12.0, 4.0)):
        super().__init__()
        self.out_dim = int(out_dim)
        self.kind = kind
        self.logvar_min = float(logvar_clip[0])
        self.logvar_max = float(logvar_clip[1])
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, self.out_dim * (2 if kind == "vae" else 1))

    def forward(self, h: Tensor, token_mask: Tensor) -> tuple[Tensor, Tensor | None]:
        raw = self.proj(self.norm(h))
        if self.kind == "vae":
            mu, logvar = raw.chunk(2, dim=-1)
            logvar = logvar.clamp(self.logvar_min, self.logvar_max)
            return zero_pad(mu, token_mask), zero_pad(logvar, token_mask)
        return zero_pad(raw, token_mask), None


class PartedMotionCodec(nn.Module):
    """Structured multi-part continuous autoencoder / VAE (04_codec.md §1–5).

    Supports all parted architecture ablations:
      - (ii)  share_hand_trunk=False, use_coord=False, z_dims=(32, 32, 32, 0)
      - (iii) share_hand_trunk=False, use_coord=True,  z_dims=(24, 24, 24, 24)
      - (iv)  share_hand_trunk=True,  use_coord=True,  z_dims=(24, 24, 24, 24)  [default]
      - (v)   share_hand_trunk=True,  use_coord=False, z_dims=(32, 32, 32, 0)
      - (vi)  fusion_cross_part=False control
    """

    def __init__(
        self,
        *,
        kind: str = "ae",
        stride: int = 2,
        z_dims: Sequence[int] = (24, 24, 24, 24),
        share_hand_trunk: bool = True,
        use_coord: bool = True,
        fusion_cross_part: bool = True,
        use_delta_input: bool = True,
        enc_width: int = 192,
        enc_heads: int = 6,
        enc_dilations: Sequence[int] = (1, 2),
        enc_temporal_blocks: int = 2,
        fusion_rounds: int = 2,
        dec_width: int = 384,
        dec_heads: int = 6,
        dec_blocks: int = 4,
        dec_head_width: int = 192,
        dec_dilations: Sequence[int] = (2, 1),
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        logvar_clip: tuple[float, float] = (-12.0, 4.0),
    ):
        super().__init__()
        if kind not in ("ae", "vae"):
            raise ValueError(f"codec kind must be 'ae' or 'vae', got {kind!r}")
        if stride not in (1, 2, 4):
            raise ValueError(f"codec stride must be 1, 2, or 4, got {stride}")
        if len(z_dims) != 4:
            raise ValueError(f"z_dims must have 4 ints (b, l, r, c), got {z_dims}")

        self.arch = "parted"
        self.kind = kind
        self.stride = int(stride)
        self.use_coord = bool(use_coord)
        self.share_hand_trunk = bool(share_hand_trunk)
        self.fusion_cross_part = bool(fusion_cross_part)
        self.use_delta_input = bool(use_delta_input)
        self.enc_width = int(enc_width)
        self.dec_width = int(dec_width)
        self.dec_head_width = int(dec_head_width)

        d_b, d_l, d_r, d_c = (int(v) for v in z_dims)
        if not self.use_coord:
            d_c = 0
        if d_b <= 0 or d_l <= 0 or d_r <= 0:
            raise ValueError(f"Local latent dims must be positive, got {(d_b, d_l, d_r)}")
        if self.use_coord and d_c <= 0:
            raise ValueError("use_coord=True requires positive z_dims[3]")

        self.z_dims_dict: dict[str, int] = {"body": d_b, "lhand": d_l, "rhand": d_r}
        if self.use_coord:
            self.z_dims_dict["coord"] = d_c
        self.latent_dim = d_b + d_l + d_r + d_c
        self.z_slices: dict[str, slice] = {
            "body": slice(0, d_b),
            "lhand": slice(d_b, d_b + d_l),
            "rhand": slice(d_b + d_l, d_b + d_l + d_r),
        }
        if self.use_coord:
            self.z_slices["coord"] = slice(d_b + d_l + d_r, self.latent_dim)

        mult = 2 if self.use_delta_input else 1
        # Separate input stems & learned part/side embeddings
        self.stem_body = nn.Linear(BODY_PART_DIM * mult, enc_width)
        self.stem_lhand = nn.Linear(LHAND_PART_DIM * mult, enc_width)
        self.stem_rhand = nn.Linear(RHAND_PART_DIM * mult, enc_width)
        self.emb_body = nn.Parameter(torch.randn(1, 1, enc_width) * 0.02)
        self.emb_lhand = nn.Parameter(torch.randn(1, 1, enc_width) * 0.02)
        self.emb_rhand = nn.Parameter(torch.randn(1, 1, enc_width) * 0.02)

        # Learned per-channel input mask tokens (used only when SSL masked view is active)
        self.mask_token_body = nn.Parameter(torch.zeros(BODY_PART_DIM * mult))
        self.mask_token_lhand = nn.Parameter(torch.zeros(LHAND_PART_DIM * mult))
        self.mask_token_rhand = nn.Parameter(torch.zeros(RHAND_PART_DIM * mult))

        # Encoder trunks
        self.body_trunk = _PartEncoderTrunk(
            width=enc_width,
            heads=enc_heads,
            stride=stride,
            dilations=enc_dilations,
            temporal_blocks=enc_temporal_blocks,
            ffn_ratio=ffn_ratio,
            dropout=dropout,
        )
        self.lhand_trunk = _PartEncoderTrunk(
            width=enc_width,
            heads=enc_heads,
            stride=stride,
            dilations=enc_dilations,
            temporal_blocks=enc_temporal_blocks,
            ffn_ratio=ffn_ratio,
            dropout=dropout,
        )
        self.rhand_trunk = (
            self.lhand_trunk
            if self.share_hand_trunk
            else _PartEncoderTrunk(
                width=enc_width,
                heads=enc_heads,
                stride=stride,
                dilations=enc_dilations,
                temporal_blocks=enc_temporal_blocks,
                ffn_ratio=ffn_ratio,
                dropout=dropout,
            )
        )

        # Local latent heads (before fusion!)
        self.head_body = _LatentHead(enc_width, d_b, kind=kind, logvar_clip=logvar_clip)
        self.head_lhand = _LatentHead(enc_width, d_l, kind=kind, logvar_clip=logvar_clip)
        self.head_rhand = _LatentHead(enc_width, d_r, kind=kind, logvar_clip=logvar_clip)

        # Cross-part + temporal fusion for coord token
        if self.use_coord:
            self.coord_token = nn.Parameter(torch.randn(1, 1, 1, enc_width) * 0.02)
            self.fusion_part_blocks = nn.ModuleList(
                [
                    PartSelfAttentionBlock(
                        enc_width,
                        enc_heads,
                        ffn_ratio=ffn_ratio,
                        dropout=dropout,
                        cross_part=self.fusion_cross_part,
                    )
                    for _ in range(fusion_rounds)
                ]
            )
            # Shared temporal block across all 4 streams in each fusion round
            self.fusion_temporal_blocks = nn.ModuleList(
                [
                    TemporalTransformerBlock(
                        enc_width, enc_heads, ffn_ratio=ffn_ratio, dropout=dropout, use_rope=True
                    )
                    for _ in range(fusion_rounds)
                ]
            )
            self.head_coord = _LatentHead(enc_width, d_c, kind=kind, logvar_clip=logvar_clip)
        else:
            self.coord_token = None
            self.fusion_part_blocks = nn.ModuleList()
            self.fusion_temporal_blocks = nn.ModuleList()
            self.head_coord = None

        # Decoder: context transformer -> part upsamplers -> residual blocks -> readouts
        self.dec_in = nn.Linear(self.latent_dim, dec_width)
        self.dec_blocks = nn.ModuleList(
            [
                TemporalTransformerBlock(
                    dec_width, dec_heads, ffn_ratio=ffn_ratio, dropout=dropout, use_rope=True
                )
                for _ in range(dec_blocks)
            ]
        )
        self.dec_norm = nn.LayerNorm(dec_width)

        self.dec_up_body = nn.Linear(dec_width + d_b + d_c, dec_head_width * self.stride)
        self.dec_up_lhand = nn.Linear(dec_width + d_l + d_c, dec_head_width * self.stride)
        self.dec_up_rhand = nn.Linear(dec_width + d_r + d_c, dec_head_width * self.stride)
        self.dec_emb_body = nn.Parameter(torch.randn(1, 1, dec_head_width) * 0.02)
        self.dec_emb_lhand = nn.Parameter(torch.randn(1, 1, dec_head_width) * 0.02)
        self.dec_emb_rhand = nn.Parameter(torch.randn(1, 1, dec_head_width) * 0.02)

        self.dec_res_body = nn.ModuleList(
            [TemporalResBlock(dec_head_width, dilation=int(d), dropout=dropout) for d in dec_dilations]
        )
        self.dec_res_lhand = nn.ModuleList(
            [TemporalResBlock(dec_head_width, dilation=int(d), dropout=dropout) for d in dec_dilations]
        )
        self.dec_res_rhand = (
            self.dec_res_lhand
            if self.share_hand_trunk
            else nn.ModuleList(
                [TemporalResBlock(dec_head_width, dilation=int(d), dropout=dropout) for d in dec_dilations]
            )
        )

        self.readout_body = nn.Sequential(nn.LayerNorm(dec_head_width), nn.Linear(dec_head_width, BODY_PART_DIM))
        self.readout_lhand = nn.Sequential(nn.LayerNorm(dec_head_width), nn.Linear(dec_head_width, LHAND_PART_DIM))
        self.readout_rhand = nn.Sequential(nn.LayerNorm(dec_head_width), nn.Linear(dec_head_width, RHAND_PART_DIM))

        # EMA per-channel latent std tracker for optional decoder robustness noise (stop-grad)
        self.register_buffer("ema_latent_var", torch.ones(self.latent_dim), persistent=True)
        self.register_buffer("ema_latent_initialized", torch.tensor(False), persistent=True)

    def _prepare_part_input(
        self,
        x_part: Tensor,
        frame_mask: Tensor,
        pose_drop_mask: Tensor | None,
        mask_token: Tensor,
    ) -> Tensor:
        x_clean = zero_pad(x_part, frame_mask)
        if self.use_delta_input:
            dx = frame_deltas(x_clean, frame_mask)
            feat = torch.cat([x_clean, dx], dim=-1)
        else:
            feat = x_clean

        if pose_drop_mask is not None:
            # Mask BOTH the pose channels and any delta channels depending on masked frames
            pm = pose_drop_mask.to(torch.bool)  # [B, T, C_part]
            if self.use_delta_input:
                dm = pm.clone()
                if pm.shape[1] > 1:
                    dm[:, 1:] = pm[:, 1:] | pm[:, :-1]
                full_drop = torch.cat([pm, dm], dim=-1)
            else:
                full_drop = pm
            tok = mask_token.to(device=feat.device, dtype=feat.dtype).view(1, 1, -1)
            feat = torch.where(full_drop, tok, feat)
        return zero_pad(feat, frame_mask)

    def encode(
        self,
        x: Tensor,
        frame_mask: Tensor,
        *,
        part_drop_masks: dict[str, Tensor] | None = None,
        sample_posterior: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> CodecEncodeOutput:
        m = frame_mask.to(torch.bool)
        xb, xl, xr = split_pose_parts(x)
        drops = part_drop_masks or {}

        fb = self._prepare_part_input(xb, m, drops.get("body"), self.mask_token_body)
        fl = self._prepare_part_input(xl, m, drops.get("lhand"), self.mask_token_lhand)
        fr = self._prepare_part_input(xr, m, drops.get("rhand"), self.mask_token_rhand)

        hb = zero_pad(self.stem_body(fb) + self.emb_body, m)
        hl = zero_pad(self.stem_lhand(fl) + self.emb_lhand, m)
        hr = zero_pad(self.stem_rhand(fr) + self.emb_rhand, m)

        hb, token_mask = self.body_trunk(hb, m)
        hl, _ = self.lhand_trunk(hl, m)
        hr, _ = self.rhand_trunk(hr, m)

        # Local latents BEFORE fusion
        mu_b, lv_b = self.head_body(hb, token_mask)
        mu_l, lv_l = self.head_lhand(hl, token_mask)
        mu_r, lv_r = self.head_rhand(hr, token_mask)

        mus = [mu_b, mu_l, mu_r]
        lvs = [lv_b, lv_l, lv_r]
        fusion_tokens: Tensor | None = None

        if self.use_coord:
            bsz, s_len, width = hb.shape
            coord = self.coord_token.expand(bsz, s_len, 1, width)  # type: ignore[union-attr]
            # [B, S, 4, W] ordered (body, lhand, rhand, coord)
            streams = torch.cat([hb.unsqueeze(2), hl.unsqueeze(2), hr.unsqueeze(2), coord], dim=2)
            streams = zero_pad(streams, token_mask)
            for p_blk, t_blk in zip(self.fusion_part_blocks, self.fusion_temporal_blocks, strict=True):
                streams = p_blk(streams, token_mask)
                # Shared temporal block across all 4 streams: [B*4, S, W]
                st_flat = streams.permute(0, 2, 1, 3).reshape(bsz * 4, s_len, width)
                m_rep = token_mask.unsqueeze(1).expand(bsz, 4, s_len).reshape(bsz * 4, s_len)
                st_flat = t_blk(st_flat, m_rep)
                streams = st_flat.reshape(bsz, 4, s_len, width).permute(0, 2, 1, 3).contiguous()
            fusion_tokens = streams
            hc = streams[:, :, 3, :]  # coord stream
            mu_c, lv_c = self.head_coord(hc, token_mask)  # type: ignore[misc]
            mus.append(mu_c)
            lvs.append(lv_c)

        mu = zero_pad(torch.cat(mus, dim=-1), token_mask)
        # Slice z_parts FROM mu so both L_rec and L_guide share the exact autograd node `mu`
        # (required for AdaptiveGuideWeight gradient-norm ratio wrt `mu`).
        z_parts = self.split_latent_parts(mu)
        if self.kind == "vae":
            logvar = zero_pad(torch.cat([t for t in lvs if t is not None], dim=-1), token_mask)
            do_sample = self.training if sample_posterior is None else bool(sample_posterior)
            if do_sample:
                eps = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
                z = zero_pad(mu + torch.exp(0.5 * logvar) * eps, token_mask)
            else:
                z = mu
            kl = vae_kl_mean(mu, logvar, token_mask)
        else:
            logvar = None
            z = mu
            kl = None

        return CodecEncodeOutput(
            z=z,
            mu=mu,
            logvar=logvar,
            token_mask=token_mask,
            z_parts=z_parts,
            fusion_tokens=fusion_tokens,
            kl_loss=kl,
        )

    def split_latent_parts(self, z: Tensor) -> dict[str, Tensor]:
        return {name: z[..., slc] for name, slc in self.z_slices.items()}

    def decode(self, z: Tensor, token_mask: Tensor) -> Tensor:
        """Decode ONLY from latent ``z [B, S, D]`` and ``token_mask [B, S]`` -> [B, T, 133]."""
        tm = token_mask.to(torch.bool)
        bsz, s_len, _ = z.shape
        t_len = s_len * self.stride
        frame_mask = tm.unsqueeze(-1).expand(bsz, s_len, self.stride).reshape(bsz, t_len)

        z_clean = zero_pad(z, tm)
        ctx = zero_pad(self.dec_in(z_clean), tm)
        for blk in self.dec_blocks:
            ctx = blk(ctx, tm)
        ctx = zero_pad(self.dec_norm(ctx), tm)

        parts = self.split_latent_parts(z_clean)
        zc = parts.get("coord")

        def _decode_part(
            zp: Tensor,
            up: nn.Linear,
            emb: Tensor,
            res_blocks: nn.ModuleList,
            readout: nn.Sequential,
        ) -> Tensor:
            cat_list = [ctx, zp] if zc is None else [ctx, zp, zc]
            h = zero_pad(up(torch.cat(cat_list, dim=-1)), tm)  # [B, S, head_width * stride]
            h = h.reshape(bsz, s_len, self.stride, self.dec_head_width).reshape(
                bsz, t_len, self.dec_head_width
            )
            h = zero_pad(h + emb, frame_mask)
            for rb in res_blocks:
                h = rb(h, frame_mask)
            return zero_pad(readout(h), frame_mask)

        out_b = _decode_part(
            parts["body"], self.dec_up_body, self.dec_emb_body, self.dec_res_body, self.readout_body
        )
        out_l = _decode_part(
            parts["lhand"], self.dec_up_lhand, self.dec_emb_lhand, self.dec_res_lhand, self.readout_lhand
        )
        out_r = _decode_part(
            parts["rhand"], self.dec_up_rhand, self.dec_emb_rhand, self.dec_res_rhand, self.readout_rhand
        )
        return zero_pad(join_pose_parts(out_b, out_l, out_r), frame_mask)

    @torch.no_grad()
    def _update_ema_latent_var(self, mu: Tensor, token_mask: Tensor, momentum: float = 0.99) -> None:
        valid = mu.detach().float()[token_mask.to(torch.bool)]
        if valid.shape[0] < 2:
            return
        batch_var = valid.var(dim=0, unbiased=False).clamp_min(1e-6)
        if not bool(self.ema_latent_initialized.item()):
            self.ema_latent_var.copy_(batch_var)
            self.ema_latent_initialized.fill_(True)
        else:
            self.ema_latent_var.mul_(momentum).add_(batch_var * (1.0 - momentum))

    def forward(
        self,
        x: Tensor,
        frame_mask: Tensor,
        *,
        decode_noise_std: float = 0.0,
        decode_noise_prob: float = 0.25,
        sample_posterior: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> CodecOutput:
        enc = self.encode(x, frame_mask, sample_posterior=sample_posterior, generator=generator)
        z_dec = enc.z
        if self.training:
            self._update_ema_latent_var(enc.mu, enc.token_mask)
            if decode_noise_std > 0.0 and decode_noise_prob > 0.0 and self.kind == "ae":
                bsz = z_dec.shape[0]
                pick = (
                    torch.rand(bsz, device=z_dec.device, generator=generator) < decode_noise_prob
                )
                if pick.any():
                    ch_std = self.ema_latent_var.detach().sqrt().to(device=z_dec.device, dtype=z_dec.dtype)
                    noise = torch.randn(z_dec.shape, device=z_dec.device, dtype=z_dec.dtype, generator=generator)
                    noise = noise * (decode_noise_std * ch_std.view(1, 1, -1))
                    z_dec = torch.where(pick.view(bsz, 1, 1), z_dec + noise, z_dec)
                    z_dec = zero_pad(z_dec, enc.token_mask)
        recon = self.decode(z_dec, enc.token_mask)
        return CodecOutput(recon=recon, enc=enc, z_decoded=z_dec)


class FlatMotionCodec(nn.Module):
    """Flat 133-D single-trunk codec ablation (i) in 04_codec.md §5."""

    def __init__(
        self,
        *,
        kind: str = "ae",
        stride: int = 2,
        latent_dim: int = 96,
        use_delta_input: bool = True,
        enc_width: int = 384,
        enc_heads: int = 6,
        enc_dilations: Sequence[int] = (1, 2),
        enc_temporal_blocks: int = 4,
        dec_width: int = 384,
        dec_heads: int = 6,
        dec_blocks: int = 4,
        dec_dilations: Sequence[int] = (2, 1),
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        logvar_clip: tuple[float, float] = (-12.0, 4.0),
    ):
        super().__init__()
        self.arch = "flat"
        self.kind = kind
        self.stride = int(stride)
        self.latent_dim = int(latent_dim)
        self.use_delta_input = bool(use_delta_input)
        self.z_dims_dict = {"all": self.latent_dim}
        self.z_slices = {"all": slice(0, self.latent_dim)}

        in_dim = POSE_DIM * (2 if self.use_delta_input else 1)
        self.stem = nn.Linear(in_dim, enc_width)
        self.trunk = _PartEncoderTrunk(
            width=enc_width,
            heads=enc_heads,
            stride=stride,
            dilations=enc_dilations,
            temporal_blocks=enc_temporal_blocks,
            ffn_ratio=ffn_ratio,
            dropout=dropout,
        )
        self.head = _LatentHead(enc_width, self.latent_dim, kind=kind, logvar_clip=logvar_clip)

        self.dec_in = nn.Linear(self.latent_dim, dec_width)
        self.dec_blocks = nn.ModuleList(
            [
                TemporalTransformerBlock(
                    dec_width, dec_heads, ffn_ratio=ffn_ratio, dropout=dropout, use_rope=True
                )
                for _ in range(dec_blocks)
            ]
        )
        self.dec_norm = nn.LayerNorm(dec_width)
        self.dec_up = nn.Linear(dec_width, dec_width * self.stride)
        self.dec_res = nn.ModuleList(
            [TemporalResBlock(dec_width, dilation=int(d), dropout=dropout) for d in dec_dilations]
        )
        self.readout = nn.Sequential(nn.LayerNorm(dec_width), nn.Linear(dec_width, POSE_DIM))

    def encode(
        self,
        x: Tensor,
        frame_mask: Tensor,
        *,
        sample_posterior: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> CodecEncodeOutput:
        m = frame_mask.to(torch.bool)
        inp = append_deltas(x, m) if self.use_delta_input else zero_pad(x, m)
        h = zero_pad(self.stem(inp), m)
        h, token_mask = self.trunk(h, m)
        mu, logvar = self.head(h, token_mask)
        if self.kind == "vae":
            assert logvar is not None
            do_sample = self.training if sample_posterior is None else bool(sample_posterior)
            if do_sample:
                eps = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
                z = zero_pad(mu + torch.exp(0.5 * logvar) * eps, token_mask)
            else:
                z = mu
            kl = vae_kl_mean(mu, logvar, token_mask)
        else:
            z = mu
            kl = None
        return CodecEncodeOutput(
            z=z,
            mu=mu,
            logvar=logvar,
            token_mask=token_mask,
            z_parts={"all": mu},
            fusion_tokens=None,
            kl_loss=kl,
        )

    def decode(self, z: Tensor, token_mask: Tensor) -> Tensor:
        tm = token_mask.to(torch.bool)
        bsz, s_len, _ = z.shape
        t_len = s_len * self.stride
        frame_mask = tm.unsqueeze(-1).expand(bsz, s_len, self.stride).reshape(bsz, t_len)
        h = zero_pad(self.dec_in(zero_pad(z, tm)), tm)
        for blk in self.dec_blocks:
            h = blk(h, tm)
        h = zero_pad(self.dec_up(zero_pad(self.dec_norm(h), tm)), tm)
        h = h.reshape(bsz, s_len, self.stride, -1).reshape(bsz, t_len, -1)
        for rb in self.dec_res:
            h = rb(h, frame_mask)
        return zero_pad(self.readout(h), frame_mask)

    def forward(
        self,
        x: Tensor,
        frame_mask: Tensor,
        *,
        sample_posterior: bool | None = None,
        generator: torch.Generator | None = None,
        **_: Any,
    ) -> CodecOutput:
        enc = self.encode(x, frame_mask, sample_posterior=sample_posterior, generator=generator)
        recon = self.decode(enc.z, enc.token_mask)
        return CodecOutput(recon=recon, enc=enc, z_decoded=enc.z)


class DirectIdentityCodec(nn.Module):
    """Zero-parameter stride-1 133-D identity codec for direct flow matching baseline (D)."""

    def __init__(self):
        super().__init__()
        self.arch = "direct"
        self.kind = "direct"
        self.stride = 1
        self.latent_dim = POSE_DIM
        self.z_dims_dict = {"all": POSE_DIM}
        self.z_slices = {"all": slice(0, POSE_DIM)}

    def encode(self, x: Tensor, frame_mask: Tensor, **_: Any) -> CodecEncodeOutput:
        m = frame_mask.to(torch.bool)
        z = zero_pad(x, m)
        return CodecEncodeOutput(z=z, mu=z, logvar=None, token_mask=m, z_parts={"all": z})

    def decode(self, z: Tensor, token_mask: Tensor) -> Tensor:
        return zero_pad(z, token_mask.to(torch.bool))

    def forward(self, x: Tensor, frame_mask: Tensor, **_: Any) -> CodecOutput:
        enc = self.encode(x, frame_mask)
        return CodecOutput(recon=enc.z, enc=enc, z_decoded=enc.z)


# ---------------------------------------------------------------------------
# SSL Masked View & Predictor (04_codec.md §4 variant 2, group J)
# ---------------------------------------------------------------------------


def sample_ssl_pose_mask(
    frame_mask: Tensor,
    *,
    stride: int = 2,
    generator: torch.Generator | None = None,
) -> tuple[dict[str, Tensor], list[str], Tensor]:
    """Generate structured SSL pose masks per clip (04_codec.md §4 variant 2):

      - prob 0.50: mask one SMPL-X finger chain across all frames of one hand
      - prob 0.25: mask an entire hand for a contiguous span of 8..24 frames
      - prob 0.25: mask an arm joint pair across all frames of the body

    Returns:
      - ``part_drop_masks``: dict with boolean tensors for ``body`` [B, T, 43], ``lhand`` [B, T, 45], ``rhand`` [B, T, 45]
      - ``masked_part_names``: list[str] of length B in {"body", "lhand", "rhand"}
      - ``affected_token_mask``: [B, S] bool marking tokens whose frames overlap the masked region
    """
    m = frame_mask.to(torch.bool)
    bsz, t_len = m.shape
    dev = m.device
    drop_body = torch.zeros((bsz, t_len, BODY_PART_DIM), dtype=torch.bool, device=dev)
    drop_lhand = torch.zeros((bsz, t_len, LHAND_PART_DIM), dtype=torch.bool, device=dev)
    drop_rhand = torch.zeros((bsz, t_len, RHAND_PART_DIM), dtype=torch.bool, device=dev)
    affected_frames = torch.zeros((bsz, t_len), dtype=torch.bool, device=dev)
    masked_parts: list[str] = []

    for b in range(bsz):
        valid_len = int(m[b].sum().item())
        if valid_len == 0:
            masked_parts.append("lhand")
            continue
        u = float(torch.rand((), device=dev, generator=generator).item())
        if u < 0.50:
            # Finger chain across all valid frames of one side
            side = int(torch.randint(0, 2, (), device=dev, generator=generator).item())
            f_idx = int(torch.randint(0, len(FINGER_CHANNEL_SLICES), (), device=dev, generator=generator).item())
            c0, c1 = FINGER_CHANNEL_SLICES[f_idx]
            if side == 0:
                drop_lhand[b, :valid_len, c0:c1] = True
                masked_parts.append("lhand")
            else:
                drop_rhand[b, :valid_len, c0:c1] = True
                masked_parts.append("rhand")
            affected_frames[b, :valid_len] = True
        elif u < 0.75:
            # Entire hand for 8..24 contiguous frames
            side = int(torch.randint(0, 2, (), device=dev, generator=generator).item())
            span = min(valid_len, int(torch.randint(8, 25, (), device=dev, generator=generator).item()))
            start = int(torch.randint(0, max(1, valid_len - span + 1), (), device=dev, generator=generator).item())
            if side == 0:
                drop_lhand[b, start : start + span, :] = True
                masked_parts.append("lhand")
            else:
                drop_rhand[b, start : start + span, :] = True
                masked_parts.append("rhand")
            affected_frames[b, start : start + span] = True
        else:
            # Arm joint pair across all valid frames of body
            p_idx = int(torch.randint(0, len(ARM_PAIR_BODY_CHANNELS), (), device=dev, generator=generator).item())
            (a0, a1), (b0, b1) = ARM_PAIR_BODY_CHANNELS[p_idx]
            drop_body[b, :valid_len, a0:a1] = True
            drop_body[b, :valid_len, b0:b1] = True
            masked_parts.append("body")
            affected_frames[b, :valid_len] = True

    if stride > 1:
        aff_tok = affected_frames.reshape(bsz, t_len // stride, stride).any(dim=-1)
    else:
        aff_tok = affected_frames
    aff_tok = aff_tok & downsample_mask(m, stride)
    return (
        {"body": drop_body, "lhand": drop_lhand, "rhand": drop_rhand},
        masked_parts,
        aff_tok,
    )


class SSLMaskedPredictor(nn.Module):
    """2-block temporal predictor (width 192) on masked-view fusion tokens (04_codec.md §4 variant 2).

    Supports:
      - ``target_mode="teacher"``: cosine loss against clean teacher feature of the masked part
      - ``target_mode="ema_jepa"``: LayerNorm + SmoothL1 against EMA student fusion token
    """

    PART_TO_STREAM_IDX = {"body": 0, "lhand": 1, "rhand": 2}

    def __init__(
        self,
        width: int = 192,
        heads: int = 6,
        *,
        target_mode: str = "teacher",
        teacher_dims: dict[str, int] | None = None,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if target_mode not in ("teacher", "ema_jepa"):
            raise ValueError(f"target_mode must be 'teacher' or 'ema_jepa', got {target_mode!r}")
        self.width = int(width)
        self.target_mode = target_mode
        self.blocks = nn.ModuleList(
            [
                TemporalTransformerBlock(width, heads, ffn_ratio=ffn_ratio, dropout=dropout, use_rope=True)
                for _ in range(2)
            ]
        )
        self.norm = nn.LayerNorm(width)
        if target_mode == "teacher":
            td = teacher_dims or {"body": 512, "lhand": 512, "rhand": 512}
            self.heads = nn.ModuleDict({k: nn.Linear(width, int(d)) for k, d in td.items()})
            self.jepa_proj = None
        else:
            self.heads = nn.ModuleDict()
            self.jepa_proj = nn.Linear(width, width)
            self.jepa_norm_pred = nn.LayerNorm(width)
            self.jepa_norm_targ = nn.LayerNorm(width)

    def forward_teacher(
        self,
        masked_fusion_tokens: Tensor,
        token_mask: Tensor,
        affected_token_mask: Tensor,
        masked_part_names: Sequence[str],
        teacher_feats: dict[str, Tensor],
        teacher_stats: Any = None,
    ) -> Tensor:
        """Predict clean teacher feature for each clip's masked part on affected timesteps."""
        bsz = masked_fusion_tokens.shape[0]
        # Select each clip's masked part stream from fusion tokens [B, S, 4, W]
        selected = torch.stack(
            [masked_fusion_tokens[b, :, self.PART_TO_STREAM_IDX[masked_part_names[b]], :] for b in range(bsz)],
            dim=0,
        )
        h = selected
        for blk in self.blocks:
            h = blk(h, token_mask)
        h = zero_pad(self.norm(h), token_mask)

        clip_losses: list[Tensor] = []
        for b in range(bsz):
            part = masked_part_names[b]
            if part not in self.heads or part not in teacher_feats:
                continue
            aff = affected_token_mask[b] & token_mask[b]
            if not aff.any():
                continue
            pred = self.heads[part](h[b, aff].float())
            targ = teacher_feats[part][b, aff].float()
            if teacher_stats is not None and part in teacher_stats.mean:
                targ = teacher_stats.standardize(part, targ)
                act = teacher_stats.active_mask[part].to(device=pred.device)
                if not act.any():
                    continue
                pred = pred[..., act]
                targ = targ[..., act]
            pn = pred / pred.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            tn = targ / targ.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            clip_losses.append((1.0 - (pn * tn).sum(dim=-1)).mean())

        if not clip_losses:
            return masked_fusion_tokens.new_zeros((), dtype=torch.float32)
        return torch.stack(clip_losses).mean()

    def forward_ema_jepa(
        self,
        masked_fusion_tokens: Tensor,
        ema_clean_fusion_tokens: Tensor,
        token_mask: Tensor,
        affected_token_mask: Tensor,
        masked_part_names: Sequence[str],
    ) -> Tensor:
        """Predict EMA clean student fusion tokens via LayerNorm + SmoothL1 on affected timesteps."""
        assert self.jepa_proj is not None
        bsz = masked_fusion_tokens.shape[0]
        selected_m = torch.stack(
            [masked_fusion_tokens[b, :, self.PART_TO_STREAM_IDX[masked_part_names[b]], :] for b in range(bsz)],
            dim=0,
        )
        selected_t = torch.stack(
            [ema_clean_fusion_tokens[b, :, self.PART_TO_STREAM_IDX[masked_part_names[b]], :] for b in range(bsz)],
            dim=0,
        ).detach()

        h = selected_m
        for blk in self.blocks:
            h = blk(h, token_mask)
        pred = self.jepa_norm_pred(self.jepa_proj(self.norm(h)).float())
        targ = self.jepa_norm_targ(selected_t.float())

        clip_losses: list[Tensor] = []
        for b in range(bsz):
            aff = affected_token_mask[b] & token_mask[b]
            if aff.any():
                clip_losses.append(F.smooth_l1_loss(pred[b, aff], targ[b, aff], beta=0.1))
        if not clip_losses:
            return masked_fusion_tokens.new_zeros((), dtype=torch.float32)
        return torch.stack(clip_losses).mean()


def make_ema_codec_copy(codec: nn.Module) -> nn.Module:
    """Create a frozen deepcopy of codec for EMA-JEPA target computation."""
    ema = copy.deepcopy(codec)
    ema.requires_grad_(False)
    ema.eval()
    return ema


@torch.no_grad()
def update_ema_weights(ema_model: nn.Module, online_model: nn.Module, momentum: float) -> None:
    """Exponential moving average parameter update: p_ema = m * p_ema + (1 - m) * p_online."""
    m = float(momentum)
    for p_e, p_o in zip(ema_model.parameters(), online_model.parameters(), strict=True):
        p_e.data.mul_(m).add_(p_o.data, alpha=1.0 - m)


def build_codec(codec_cfg: dict[str, Any]) -> nn.Module:
    """Construct PartedMotionCodec, FlatMotionCodec, or DirectIdentityCodec from config dict."""
    arch = str(codec_cfg.get("arch", "parted"))
    if arch == "direct":
        return DirectIdentityCodec()

    enc_cfg = codec_cfg.get("encoder", {})
    fus_cfg = codec_cfg.get("fusion", {})
    dec_cfg = codec_cfg.get("decoder", {})
    post_cfg = codec_cfg.get("posterior_variant", {})
    lv_clip = tuple(post_cfg.get("logvar_clip", (-12.0, 4.0)))

    if arch == "flat":
        z_dims = codec_cfg.get("z_dims", (24, 24, 24, 24))
        lat_dim = sum(int(v) for v in z_dims) if isinstance(z_dims, (list, tuple)) else int(z_dims)
        return FlatMotionCodec(
            kind=str(codec_cfg.get("kind", "ae")),
            stride=int(codec_cfg.get("stride", 2)),
            latent_dim=lat_dim,
            use_delta_input=bool(codec_cfg.get("use_delta_input", True)),
            enc_width=int(enc_cfg.get("width", 384)),
            enc_heads=int(enc_cfg.get("heads", 6)),
            enc_dilations=tuple(enc_cfg.get("dilations", (1, 2))),
            enc_temporal_blocks=int(enc_cfg.get("temporal_blocks", 4)),
            dec_width=int(dec_cfg.get("width", 384)),
            dec_heads=int(dec_cfg.get("heads", 6)),
            dec_blocks=int(dec_cfg.get("blocks", 4)),
            dec_dilations=tuple(dec_cfg.get("dilations", (2, 1))),
            ffn_ratio=int(codec_cfg.get("ffn_ratio", 4)),
            dropout=float(codec_cfg.get("dropout", 0.1)),
            logvar_clip=(float(lv_clip[0]), float(lv_clip[1])),
        )

    if arch == "parted":
        return PartedMotionCodec(
            kind=str(codec_cfg.get("kind", "ae")),
            stride=int(codec_cfg.get("stride", 2)),
            z_dims=tuple(int(v) for v in codec_cfg.get("z_dims", (24, 24, 24, 24))),
            share_hand_trunk=bool(codec_cfg.get("share_hand_trunk", True)),
            use_coord=bool(codec_cfg.get("use_coord", True)),
            fusion_cross_part=bool(codec_cfg.get("fusion_cross_part", True)),
            use_delta_input=bool(codec_cfg.get("use_delta_input", True)),
            enc_width=int(enc_cfg.get("width", 192)),
            enc_heads=int(enc_cfg.get("heads", 6)),
            enc_dilations=tuple(enc_cfg.get("dilations", (1, 2))),
            enc_temporal_blocks=int(enc_cfg.get("temporal_blocks", 2)),
            fusion_rounds=int(fus_cfg.get("rounds", 2)),
            dec_width=int(dec_cfg.get("width", 384)),
            dec_heads=int(dec_cfg.get("heads", 6)),
            dec_blocks=int(dec_cfg.get("blocks", 4)),
            dec_head_width=int(dec_cfg.get("head_width", 192)),
            dec_dilations=tuple(dec_cfg.get("dilations", (2, 1))),
            ffn_ratio=int(codec_cfg.get("ffn_ratio", 4)),
            dropout=float(codec_cfg.get("dropout", 0.1)),
            logvar_clip=(float(lv_clip[0]), float(lv_clip[1])),
        )
    raise ValueError(f"Unknown codec arch {arch!r}; expected 'parted', 'flat', or 'direct'")
