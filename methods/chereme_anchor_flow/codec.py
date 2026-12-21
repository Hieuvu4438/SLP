"""KinemaCheremeCodec: Stride-4 6D-SO(3) & 3D-Landmark Dropout-Aware Chereme Motion Codec.

100% standalone inside methods/chereme_anchor_flow/.
Factors continuous sign motion cleanly into Stokoe's four articulatory subspaces:
  - z_body  (32-D): Torso, head, face expression, shoulders, elbows
  - z_wrist (32-D): World-frame Wrist SE(3) (body-landmark locations + 6D SO(3) palm frames + activity)
  - z_lhand (32-D): Intrinsic left-hand finger articulation (dropout-aware!)
  - z_rhand (32-D): Intrinsic right-hand finger articulation (dropout-aware!)
Total = 128-D per stride-4 token (exact temporal parity with SEEL/MaDiS, 1.5x tighter than 192-D packed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .geometry import (
    HAND_KEY_6_IDX,
    NUM_ACTIVE_JOINTS,
    KinemaSMPLX,
    extract_chereme_state,
    matrix_to_rot6d,
)


def zero_pad(x: Tensor, mask: Tensor) -> Tensor:
    m = mask.to(dtype=torch.bool)
    while m.ndim < x.ndim:
        m = m.unsqueeze(-1)
    return x * m.to(dtype=x.dtype)


def masked_deltas(x: Tensor, mask: Tensor) -> Tensor:
    """First-order backward difference zeroed at t=0 and wherever t or t-1 is padded."""
    m = mask.to(dtype=torch.bool)
    x_c = zero_pad(x, m)
    dx = torch.zeros_like(x_c)
    if x_c.shape[1] > 1:
        valid = m[:, 1:] & m[:, :-1]
        dx[:, 1:] = zero_pad(x_c[:, 1:] - x_c[:, :-1], valid)
    return dx


def _rope_cos_sin(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: [B, H, S, D], cos/sin: [S, D]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos[None, None, :, :] + rot * sin[None, None, :, :]


class TemporalResBlock(nn.Module):
    """Padding-safe dilated 1D residual conv block (zero padding bleed)."""

    def __init__(self, width: int, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.conv1 = nn.Conv1d(width, width, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = nn.LayerNorm(width)
        self.conv2 = nn.Conv1d(width, width, kernel_size=3, padding=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        h = zero_pad(F.silu(self.norm1(x)), mask)
        h = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h = zero_pad(self.drop(F.silu(self.norm2(h))), mask)
        h = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        return zero_pad(x + self.drop(h), mask)


class RoPETransformerBlock(nn.Module):
    """Padding-invariant bidirectional Transformer block with Rotary Position Embeddings."""

    def __init__(self, width: int, heads: int = 8, ffn_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        assert width % heads == 0
        self.width = int(width)
        self.heads = int(heads)
        self.head_dim = width // heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * ffn_ratio),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * ffn_ratio, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        bsz, sl, _ = x.shape
        m = mask.to(dtype=torch.bool)
        h = zero_pad(self.norm1(x), m)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bsz, sl, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, sl, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, sl, self.heads, self.head_dim).transpose(1, 2)
        cos, sin = _rope_cos_sin(sl, self.head_dim, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # Build safe 4D mask where padded rows attend to col 0 (avoids NaN softmax) and get zeroed out
        key_ok = m[:, None, None, :].expand(bsz, 1, sl, sl).clone()
        empty_row = ~m
        if empty_row.any():
            key_ok[:, :, :, 0] = key_ok[:, :, :, 0] | empty_row[:, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=key_ok, dropout_p=self.drop.p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(bsz, sl, self.width)
        x = zero_pad(x + self.drop(self.proj(out)), m)
        x = zero_pad(x + self.ffn(zero_pad(self.norm2(x), m)), m)
        return x


class CrossCheremeBlock(nn.Module):
    """Cross-stream self-attention over the 4 Stokoe chereme streams [Body, Wrist-SE3, L-Hand, R-Hand]."""

    def __init__(self, width: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * 3),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 3, width),
            nn.Dropout(dropout),
        )

    def forward(self, streams: Tensor, token_mask: Tensor) -> Tensor:
        # streams: [B, M, 4, W]
        bsz, m_len, n_p, w = streams.shape
        x = streams.reshape(bsz * m_len, n_p, w)
        h = self.norm1(x)
        out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(out)
        x = x + self.ffn(self.norm2(x))
        return zero_pad(x.reshape(bsz, m_len, n_p, w), token_mask)


class _CheremeEncoderTrunk(nn.Module):
    """Per-chereme temporal encoder with exact 2x stride-2 downsampling (stride=4 total)."""

    def __init__(self, in_dim: int, width: int = 256, heads: int = 8, stride: int = 4, dropout: float = 0.1):
        super().__init__()
        assert stride in (2, 4)
        self.stride = int(stride)
        self.stem = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, width))
        self.res0 = TemporalResBlock(width, dilation=1, dropout=dropout)
        self.down1 = nn.Linear(width * 2, width)
        self.res1 = TemporalResBlock(width, dilation=2, dropout=dropout)
        if self.stride == 4:
            self.down2 = nn.Linear(width * 2, width)
            self.res2 = TemporalResBlock(width, dilation=1, dropout=dropout)
        else:
            self.down2 = None
            self.res2 = None
        self.tblocks = nn.ModuleList([RoPETransformerBlock(width, heads=heads, dropout=dropout) for _ in range(2)])

    def forward(self, x: Tensor, frame_mask: Tensor) -> tuple[Tensor, Tensor]:
        m = frame_mask.to(torch.bool)
        bsz, t_len, _ = x.shape
        if t_len % self.stride != 0:
            raise ValueError(f"Frame length {t_len} not divisible by stride {self.stride}")
        h = zero_pad(self.stem(x), m)
        h = self.res0(h, m)
        m2 = m.reshape(bsz, t_len // 2, 2).any(dim=-1)
        h = zero_pad(self.down1(h.reshape(bsz, t_len // 2, -1)), m2)
        h = self.res1(h, m2)
        if self.stride == 4:
            m4 = m2.reshape(bsz, t_len // 4, 2).any(dim=-1)
            h = zero_pad(self.down2(h.reshape(bsz, t_len // 4, -1)), m4)  # type: ignore[misc]
            h = self.res2(h, m4)  # type: ignore[misc]
            tm = m4
        else:
            tm = m2
        for blk in self.tblocks:
            h = blk(h, tm)
        return h, tm


@dataclass
class CheremeDecodeOutput:
    pose_133: Tensor      # [B, T, 133] normalized SOKE pose
    rot41: Tensor         # [B, T, 41, 3, 3] exact SO(3) rotation matrices
    rot6d: Tensor         # [B, T, 246] decoded 6D rotations
    expr: Tensor          # [B, T, 10] decoded raw facial expression
    act_logits: Tensor    # [B, T, 2] L/R hand activity logits


class KinemaCheremeCodec(nn.Module):
    """4-stream Kinematics-Explicit 6D-SO(3) Chereme Autoencoder (stride=4, 128-D default)."""

    # Exact input dimensions for each encoder stream (with frame deltas)
    BODY_IN_DIM = (10 * 6 + 6 + 10 + 12 * 3) * 2         # v1: 112 * 2 = 224
    WRIST_IN_DIM = (7 * 3 + 2 * 6 + 2 * 6 + 2 + 2) * 2   # v1: 49 * 2 = 98
    HAND_IN_DIM = (15 * 6 + 6 * 3 + 1) * 2               # v1: 109 * 2 = 218

    # v2 ArmChain-KinemaCodec dimensions (unbroken Shoulder->Elbow->Wrist chain + 13-D phonological finger geo!)
    BODY_V2_IN_DIM = (4 * 6 + 6 + 10 + 8 * 3) * 2                    # 64 * 2 = 128
    ARM_V2_IN_DIM = (8 * 6 + 6 * 3 + 7 * 3 + 2 * 6 + 2 + 2) * 2      # 103 * 2 = 206
    HAND_V2_IN_DIM = (15 * 6 + 6 * 3 + 13 + 1) * 2                   # 122 * 2 = 244

    def __init__(
        self,
        *,
        stride: int = 4,
        latent_dims: Sequence[int] = (32, 32, 32, 32),
        enc_width: int = 256,
        dec_width: int = 512,
        heads: int = 8,
        dec_blocks: int = 4,
        dropout: float = 0.10,
        arm_chain_v2: bool = False,
    ):
        super().__init__()
        assert len(latent_dims) == 4
        self.stride = int(stride)
        self.latent_dims = tuple(int(v) for v in latent_dims)
        self.latent_dim = sum(self.latent_dims)
        self.enc_width = int(enc_width)
        self.dec_width = int(dec_width)
        self.heads = int(heads)
        self.dec_blocks = int(dec_blocks)
        self.dropout = float(dropout)
        self.arm_chain_v2 = bool(arm_chain_v2)

        d_b, d_w, d_l, d_r = self.latent_dims
        self.z_slices = {
            "body": slice(0, d_b),
            "wrist": slice(d_b, d_b + d_w),
            "lhand": slice(d_b + d_w, d_b + d_w + d_l),
            "rhand": slice(d_b + d_w + d_l, self.latent_dim),
        }

        b_in = self.BODY_V2_IN_DIM if self.arm_chain_v2 else self.BODY_IN_DIM
        w_in = self.ARM_V2_IN_DIM if self.arm_chain_v2 else self.WRIST_IN_DIM
        h_in = self.HAND_V2_IN_DIM if self.arm_chain_v2 else self.HAND_IN_DIM

        # Learned zero-dropout replacement tokens for L/R hand encoder inputs
        self.dropout_tok_l = nn.Parameter(torch.zeros(h_in // 2))
        self.dropout_tok_r = nn.Parameter(torch.zeros(h_in // 2))

        # 4 Chereme Encoder Trunks
        self.enc_body = _CheremeEncoderTrunk(b_in, enc_width, heads, stride, dropout)
        self.enc_wrist = _CheremeEncoderTrunk(w_in, enc_width, heads, stride, dropout)
        self.enc_lhand = _CheremeEncoderTrunk(h_in, enc_width, heads, stride, dropout)
        self.enc_rhand = _CheremeEncoderTrunk(h_in, enc_width, heads, stride, dropout)
        self.stream_emb = nn.Parameter(torch.randn(1, 1, 4, enc_width) * 0.02)

        # 2 rounds of Cross-Chereme + Temporal coupling
        self.fuse_part = nn.ModuleList([CrossCheremeBlock(enc_width, heads, dropout) for _ in range(2)])
        self.fuse_temp = nn.ModuleList([RoPETransformerBlock(enc_width, heads, dropout=dropout) for _ in range(2)])

        self.head_body = nn.Sequential(nn.LayerNorm(enc_width), nn.Linear(enc_width, d_b))
        self.head_wrist = nn.Sequential(nn.LayerNorm(enc_width), nn.Linear(enc_width, d_w))
        self.head_lhand = nn.Sequential(nn.LayerNorm(enc_width), nn.Linear(enc_width, d_l))
        self.head_rhand = nn.Sequential(nn.LayerNorm(enc_width), nn.Linear(enc_width, d_r))

        # Decoder (strictly takes ONLY z and token_mask — zero encoder skip connections!)
        self.dec_in = nn.Sequential(nn.LayerNorm(self.latent_dim), nn.Linear(self.latent_dim, dec_width))
        self.dec_transformers = nn.ModuleList(
            [RoPETransformerBlock(dec_width, heads=heads, dropout=dropout) for _ in range(dec_blocks)]
        )
        self.dec_norm = nn.LayerNorm(dec_width)

        hw = max(256, dec_width // 2)
        self.dec_hw = hw
        if self.arm_chain_v2:
            # Biomechanical Hierarchical Decoder: Torso/Head -> Dedicated ArmChain (Sh/Elb/Wri) -> L/R Hands!
            self.up_body = nn.Linear(dec_width + d_b, hw * self.stride)
            self.res_body = nn.ModuleList([TemporalResBlock(hw, dilation=d, dropout=dropout) for d in (2, 1)])
            self.out_body_rot6d = nn.Sequential(nn.LayerNorm(hw), nn.Linear(hw, 5 * 6))  # neck, L/R collar, head, jaw
            self.out_expr = nn.Sequential(nn.LayerNorm(hw), nn.Linear(hw, 10))
            self.out_act = nn.Sequential(nn.LayerNorm(hw), nn.Linear(hw, 2))

            self.up_arm = nn.Linear(dec_width + d_w + d_b, hw * self.stride)
            self.res_arm = nn.ModuleList([TemporalResBlock(hw, dilation=d, dropout=dropout) for d in (2, 1)])
            self.out_arm_rot6d = nn.Sequential(nn.LayerNorm(hw), nn.Linear(hw, 6 * 6))  # L/R sh, L/R elb, L/R wri
        else:
            # v1 Body+Wrist+Face decoder branch receives global ctx + z_body + z_wrist
            self.up_body = nn.Linear(dec_width + d_b + d_w, hw * self.stride)
            self.res_body = nn.ModuleList([TemporalResBlock(hw, dilation=d, dropout=dropout) for d in (2, 1)])
            # Body 10 joints (60) + Jaw 1 joint (6) + Expr (10) + Activity (2) = 78
            self.out_body_rot6d = nn.Sequential(nn.LayerNorm(hw), nn.Linear(hw, 11 * 6))
            self.out_expr = nn.Sequential(nn.LayerNorm(hw), nn.Linear(hw, 10))
            self.out_act = nn.Sequential(nn.LayerNorm(hw), nn.Linear(hw, 2))
            self.up_arm = None
            self.res_arm = None
            self.out_arm_rot6d = None

        # L-Hand decoder branch receives global ctx + z_lhand + z_wrist/arm
        self.up_lhand = nn.Linear(dec_width + d_l + d_w, hw * self.stride)
        self.res_lhand = nn.ModuleList([TemporalResBlock(hw, dilation=d, dropout=dropout) for d in (2, 1)])
        self.out_lhand_rot6d = nn.Sequential(nn.LayerNorm(hw), nn.Linear(hw, 15 * 6))

        # R-Hand decoder branch receives global ctx + z_rhand + z_wrist/arm
        self.up_rhand = nn.Linear(dec_width + d_r + d_w, hw * self.stride)
        self.res_rhand = nn.ModuleList([TemporalResBlock(hw, dilation=d, dropout=dropout) for d in (2, 1)])
        self.out_rhand_rot6d = nn.Sequential(nn.LayerNorm(hw), nn.Linear(hw, 15 * 6))

        # Initialize all 6D rotation output biases to identity rotation [1,0,0, 0,1,0] (prevents zero-vector collapse!)
        id6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        with torch.no_grad():
            n_b_j = 5 if self.arm_chain_v2 else 11
            self.out_body_rot6d[-1].weight.mul_(0.05)
            self.out_body_rot6d[-1].bias.copy_(id6.repeat(n_b_j))
            if self.out_arm_rot6d is not None:
                self.out_arm_rot6d[-1].weight.mul_(0.05)
                self.out_arm_rot6d[-1].bias.copy_(id6.repeat(6))
            self.out_lhand_rot6d[-1].weight.mul_(0.05)
            self.out_lhand_rot6d[-1].bias.copy_(id6.repeat(15))
            self.out_rhand_rot6d[-1].weight.mul_(0.05)
            self.out_rhand_rot6d[-1].bias.copy_(id6.repeat(15))

    def config_dict(self) -> dict:
        return {
            "stride": self.stride,
            "latent_dims": list(self.latent_dims),
            "enc_width": self.enc_width,
            "dec_width": self.dec_width,
            "heads": self.heads,
            "dec_blocks": self.dec_blocks,
            "dropout": self.dropout,
            "arm_chain_v2": self.arm_chain_v2,
        }

    def encoder_parameters(self):
        mods = [
            self.enc_body, self.enc_wrist, self.enc_lhand, self.enc_rhand,
            self.fuse_part, self.fuse_temp,
            self.head_body, self.head_wrist, self.head_lhand, self.head_rhand,
        ]
        params = [self.dropout_tok_l, self.dropout_tok_r, self.stream_emb]
        for m in mods:
            params.extend(m.parameters())
        return params

    def decoder_parameters(self):
        mods = [
            self.dec_in, self.dec_transformers, self.dec_norm,
            self.up_body, self.res_body, self.out_body_rot6d, self.out_expr, self.out_act,
            self.up_lhand, self.res_lhand, self.out_lhand_rot6d,
            self.up_rhand, self.res_rhand, self.out_rhand_rot6d,
        ]
        if self.arm_chain_v2 and self.up_arm is not None:
            mods.extend([self.up_arm, self.res_arm, self.out_arm_rot6d])
        params = []
        for m in mods:
            params.extend(m.parameters())
        return params

    def set_decoder_trainable(self, flag: bool) -> None:
        for p in self.decoder_parameters():
            p.requires_grad_(flag)

    def set_encoder_trainable(self, flag: bool) -> None:
        for p in self.encoder_parameters():
            p.requires_grad_(flag)

    @torch.no_grad()
    def build_encoder_inputs(
        self, x_norm: Tensor, frame_mask: Tensor, fk: KinemaSMPLX
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        """Extract exact 6D-SO(3) + 3D-landmark + canonical-hand + activity encoder inputs."""
        m = frame_mask.to(torch.bool)
        rot41, rot6d, expr, zero_mask = fk.soke_to_rotmats_and_expr(x_norm, normalised=True)
        j76, lh21, rh21 = fk.forward_from_rotmats(rot41, expr, chunk=4096)
        st = extract_chereme_state(
            j76, lh21, rh21, face_norm=x_norm[..., 120:133], zero_mask=zero_mask, frame_mask=m
        )

        # rot6d order: body(10 -> 0:60) | lhand(15 -> 60:150) | rhand(15 -> 150:240) | jaw(1 -> 240:246)
        r_body = rot6d[..., 0:60]
        r_lh = rot6d[..., 60:150]
        r_rh = rot6d[..., 150:240]
        r_jaw = rot6d[..., 240:246]
        palm_6d = matrix_to_rot6d(st["palm_rot"]).flatten(-2)  # [B, T, 12]
        key6 = list(HAND_KEY_6_IDX)

        if self.arm_chain_v2:
            # Stream 1: Torso/Head/Face only (neck, L/R collar, head, jaw, expr, torso/head 3D joints) -> 64-D
            r_torso = r_body[..., 0:24]
            torso_j = st["body"][..., [0, 1, 2, 7, 8, 9, 10, 11], :].flatten(-2)  # 24-D
            f_body = torch.cat([r_torso, r_jaw, expr, torso_j], dim=-1)
            # Stream 2: Unbroken ArmChain-SE(3) (collars+shoulders+elbows+wrists 48-D + arm bone vectors 18-D + landmarks 21-D + palm 12-D + act/zmask 4-D) -> 103-D
            r_arm_full = r_body[..., 6:60]  # L/R collar, L/R sh, L/R elb, L/R wri = 9? Wait: 6..60 = 54! Use 6:18 (collars) + 24:60 (sh/elb/wri) = 48-D!
            r_arm_chain = torch.cat([r_body[..., 6:18], r_body[..., 24:60]], dim=-1)  # 48-D
            f_wrist = torch.cat(
                [
                    r_arm_chain,                        # 48
                    st["arm_chain"].flatten(-2),        # 18
                    st["landmarks"].flatten(-2),        # 21
                    palm_6d,                            # 12
                    st["activity"],                     # 2
                    zero_mask.float(),                  # 2
                ],
                dim=-1,
            )  # 103-D
            # Streams 3 & 4: Local Hands + 13-D Phonological Finger Geometry (extensions, spreads, pinches!) -> 122-D
            f_lh = torch.cat(
                [r_lh, st["lhand_c"][..., key6, :].flatten(-2), st["finger_geo"][..., 0, :], st["activity"][..., 0:1]],
                dim=-1,
            )
            f_rh = torch.cat(
                [r_rh, st["rhand_c"][..., key6, :].flatten(-2), st["finger_geo"][..., 1, :], st["activity"][..., 1:2]],
                dim=-1,
            )
        else:
            r_lwrist = rot6d[..., 48:54]   # joint index 8 in upper_body (SMPL-X 20)
            r_rwrist = rot6d[..., 54:60]   # joint index 9 in upper_body (SMPL-X 21)
            f_body = torch.cat([r_body, r_jaw, expr, st["body"].flatten(-2)], dim=-1)  # 112-D
            f_wrist = torch.cat(
                [
                    st["landmarks"].flatten(-2),  # 21
                    palm_6d,                      # 12
                    r_lwrist,                     # 6
                    r_rwrist,                     # 6
                    st["activity"],               # 2
                    zero_mask.float(),            # 2
                ],
                dim=-1,
            )  # 49-D
            f_lh = torch.cat([r_lh, st["lhand_c"][..., key6, :].flatten(-2), st["activity"][..., 0:1]], dim=-1)  # 109-D
            f_rh = torch.cat([r_rh, st["rhand_c"][..., key6, :].flatten(-2), st["activity"][..., 1:2]], dim=-1)  # 109-D

        meta = {
            "rot41": rot41,
            "rot6d": rot6d,
            "expr": expr,
            "zero_mask": zero_mask,
            "state": st,
        }
        return f_body, f_wrist, f_lh, f_rh, meta

    def encode(
        self,
        x_norm: Tensor,
        frame_mask: Tensor,
        fk: KinemaSMPLX,
        *,
        precomputed: tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]] | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Encode [B, T, 133] -> (z [B, M, 128], token_mask [B, M], meta)."""
        m = frame_mask.to(torch.bool)
        if precomputed is None:
            f_body, f_wrist, f_lh, f_rh, meta = self.build_encoder_inputs(x_norm, m, fk)
        else:
            f_body, f_wrist, f_lh, f_rh, meta = precomputed

        zero_mask = meta["zero_mask"]
        # Replace exact zero-dropout hand frames with learned missing-hand tokens (clean disentanglement!)
        z_l = zero_mask[..., 0:1]
        z_r = zero_mask[..., 1:2]
        f_lh_clean = torch.where(z_l, self.dropout_tok_l.to(f_lh.dtype).view(1, 1, -1), f_lh)
        f_rh_clean = torch.where(z_r, self.dropout_tok_r.to(f_rh.dtype).view(1, 1, -1), f_rh)

        in_body = torch.cat([zero_pad(f_body, m), masked_deltas(f_body, m)], dim=-1)
        in_wrist = torch.cat([zero_pad(f_wrist, m), masked_deltas(f_wrist, m)], dim=-1)
        in_lh = torch.cat([zero_pad(f_lh_clean, m), masked_deltas(f_lh_clean, m)], dim=-1)
        in_rh = torch.cat([zero_pad(f_rh_clean, m), masked_deltas(f_rh_clean, m)], dim=-1)

        hb, tm = self.enc_body(in_body, m)
        hw, _ = self.enc_wrist(in_wrist, m)
        hl, _ = self.enc_lhand(in_lh, m)
        hr, _ = self.enc_rhand(in_rh, m)

        bsz, m_len, w = hb.shape
        streams = torch.stack([hb, hw, hl, hr], dim=2) + self.stream_emb  # [B, M, 4, W]
        streams = zero_pad(streams, tm)
        for p_blk, t_blk in zip(self.fuse_part, self.fuse_temp, strict=True):
            streams = p_blk(streams, tm)
            flat = streams.permute(0, 2, 1, 3).reshape(bsz * 4, m_len, w)
            tm_rep = tm.unsqueeze(1).expand(bsz, 4, m_len).reshape(bsz * 4, m_len)
            flat = t_blk(flat, tm_rep)
            streams = flat.reshape(bsz, 4, m_len, w).permute(0, 2, 1, 3).contiguous()

        zb = zero_pad(self.head_body(streams[:, :, 0, :]), tm)
        zw = zero_pad(self.head_wrist(streams[:, :, 1, :]), tm)
        zl = zero_pad(self.head_lhand(streams[:, :, 2, :]), tm)
        zr = zero_pad(self.head_rhand(streams[:, :, 3, :]), tm)
        z = zero_pad(torch.cat([zb, zw, zl, zr], dim=-1), tm)
        return z, tm, meta

    def decode(self, z: Tensor, token_mask: Tensor, fk: KinemaSMPLX) -> CheremeDecodeOutput:
        """Decode latent z [B, M, 128] -> exact SO(3) matrices, SOKE 133-D pose, expr, and hand activity."""
        tm = token_mask.to(torch.bool)
        bsz, m_len, _ = z.shape
        t_len = m_len * self.stride
        fm = tm.unsqueeze(-1).expand(bsz, m_len, self.stride).reshape(bsz, t_len)

        zc = zero_pad(z, tm)
        ctx = zero_pad(self.dec_in(zc), tm)
        for blk in self.dec_transformers:
            ctx = blk(ctx, tm)
        ctx = zero_pad(self.dec_norm(ctx), tm)

        zb = zc[..., self.z_slices["body"]]
        zw = zc[..., self.z_slices["wrist"]]
        zl = zc[..., self.z_slices["lhand"]]
        zr = zc[..., self.z_slices["rhand"]]

        def _up(cat_feat: Tensor, up_lin: nn.Linear, res_list: nn.ModuleList) -> Tensor:
            h = zero_pad(up_lin(cat_feat), tm).reshape(bsz, m_len, self.stride, self.dec_hw).reshape(bsz, t_len, self.dec_hw)
            for rb in res_list:
                h = rb(h, fm)
            return h

        if self.arm_chain_v2 and self.up_arm is not None and self.res_arm is not None and self.out_arm_rot6d is not None:
            hb = _up(torch.cat([ctx, zb], dim=-1), self.up_body, self.res_body)
            ha = _up(torch.cat([ctx, zw, zb], dim=-1), self.up_arm, self.res_arm)
            hl = _up(torch.cat([ctx, zl, zw], dim=-1), self.up_lhand, self.res_lhand)
            hr = _up(torch.cat([ctx, zr, zw], dim=-1), self.up_rhand, self.res_rhand)

            torso_jaw_6d = self.out_body_rot6d(hb)  # [B, T, 30] = neck,L_col,R_col,head (24) + jaw (6)
            arm_6d = self.out_arm_rot6d(ha)         # [B, T, 36] = L/R sh, L/R elb, L/R wri
            lhand_6d = self.out_lhand_rot6d(hl)     # [B, T, 90]
            rhand_6d = self.out_rhand_rot6d(hr)     # [B, T, 90]
            expr = zero_pad(self.out_expr(hb), fm)
            act_logits = zero_pad(self.out_act(hb), fm)
            rot6d = torch.cat([torso_jaw_6d[..., :24], arm_6d, lhand_6d, rhand_6d, torso_jaw_6d[..., 24:30]], dim=-1)
        else:
            hb = _up(torch.cat([ctx, zb, zw], dim=-1), self.up_body, self.res_body)
            hl = _up(torch.cat([ctx, zl, zw], dim=-1), self.up_lhand, self.res_lhand)
            hr = _up(torch.cat([ctx, zr, zw], dim=-1), self.up_rhand, self.res_rhand)

            body_jaw_6d = self.out_body_rot6d(hb)  # [B, T, 66] = body(60) + jaw(6)
            lhand_6d = self.out_lhand_rot6d(hl)    # [B, T, 90]
            rhand_6d = self.out_rhand_rot6d(hr)    # [B, T, 90]
            expr = zero_pad(self.out_expr(hb), fm)
            act_logits = zero_pad(self.out_act(hb), fm)
            rot6d = torch.cat([body_jaw_6d[..., :60], lhand_6d, rhand_6d, body_jaw_6d[..., 60:66]], dim=-1)
        pose_133, rot41 = fk.rot6d_expr_to_soke(rot6d, expr, normalised=True)
        pose_133 = zero_pad(pose_133, fm)
        return CheremeDecodeOutput(
            pose_133=pose_133,
            rot41=rot41,
            rot6d=rot6d,
            expr=expr,
            act_logits=act_logits,
        )


class LatentStandardizer(nn.Module):
    """Per-channel mean/std standardizer with safe variance floor."""

    def __init__(self, dim: int, std_floor: float = 0.05):
        super().__init__()
        self.dim = int(dim)
        self.std_floor = float(std_floor)
        self.register_buffer("mean", torch.zeros(self.dim))
        self.register_buffer("scale", torch.ones(self.dim))

    @torch.no_grad()
    def fit_from_tensors(self, latents: Sequence[Tensor]) -> None:
        s1 = torch.zeros(self.dim, dtype=torch.float64)
        s2 = torch.zeros(self.dim, dtype=torch.float64)
        n = 0
        for z in latents:
            zf = z.detach().cpu().double().reshape(-1, self.dim)
            s1 += zf.sum(dim=0)
            s2 += zf.square().sum(dim=0)
            n += zf.shape[0]
        mu = s1 / max(n, 1)
        var = (s2 / max(n, 1) - mu.square()).clamp_min(1e-6)
        sd = var.sqrt().float()
        self.mean.copy_(mu.float())
        self.scale.copy_(sd.clamp_min(self.std_floor))

    def forward(self, z: Tensor, mask: Tensor | None = None) -> Tensor:
        y = (z.float() - self.mean) / self.scale
        return zero_pad(y, mask) if mask is not None else y

    def inverse(self, y: Tensor, mask: Tensor | None = None) -> Tensor:
        z = y.float() * self.scale + self.mean
        return zero_pad(z, mask) if mask is not None else z
