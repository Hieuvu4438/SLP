"""Feature providers (R0/R0N/R1 Frame & R2 Joint-Time), Gaussian compressor, and decoders.

Implements:
- FrameFeatureProvider (R0/R0N/R1): frozen Sign-JEPA FrameEncoder -> [B, T, 768].
- JointTimeFeatureProvider (R2, 04 §7.5):
    * Under torch.no_grad(): denormalize SOKE 133 -> manual 120 + hand_mean -> physical rot6d
      -> pretrained teacher Standardizer -> frozen JointTimeEncoder -> H [B, K, 40, 192].
    * Trainable Adapter (gradients flow into adapter + compressor + decoder, NEVER teacher):
        - 'part_attn' (default): learned per-part attention pooling (body/L/R -> 3x192=576)
          -> Linear(576, p * 768) + learned subframe identity -> [B, T, 768].
        - 'mean_repeat' (cheaper control): per-part mean pooling -> repeat p -> Linear(576, 768).
- Compressor: SignRAE 1-layer residual attention (inner=3072, heads=24, RoPE) -> Gaussian [B,T,64].
- MotionDecoder: manual_only=True outputs 120D manual + constant normalized neutral face 13D
  (guaranteed exact raw 0.0 jaw/expression on export!), or manual_only=False for R0 parity.
- FullHDecoder: shallow full-H oracle decoder (05 §7.3) without 64-D bottleneck.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from slp import geometry as so3

from .data import (
    FACE_DIM,
    MANUAL_DIM,
    MANUAL_PART_GROUPS,
    MANUAL_PART_SLICES,
    N_MANUAL_GROUPS,
    PART_SLICES,
    POSE_DIM,
    valid_frames,
    with_velocity,
)
from .jepa import (
    FrameEncoder,
    JointTimeEncoder,
    JointTimeJEPA,
    SignJEPA,
    Standardizer,
    default_manual_graph_distances,
    frame_features,
)
from .layers import Attention, Transformer, init_weights, masked_mean


class Compressor(nn.Module):
    """h = LN(H + MHA(LN(H))); (mean, logvar) = Linear(h). Exact SignRAE/MoRAE compressor."""

    def __init__(self, in_dim: int, latent_dim: int, attn_width: int, heads: int,
                 rope: bool = True):
        super().__init__()
        self.norm_in = nn.LayerNorm(in_dim)
        self.attn = Attention(in_dim, heads, inner=attn_width, rope=rope)
        self.norm_out = nn.LayerNorm(in_dim)
        self.head = nn.Linear(in_dim, 2 * latent_dim)

    def forward(self, features: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        h = self.norm_out(features + self.attn(self.norm_in(features), valid))
        mean, logvar = self.head(h).float().chunk(2, dim=-1)
        return mean, logvar.clamp(-30.0, 20.0)


class MotionDecoder(nn.Module):
    """Transformer decoder outputting normalized 133-D SOKE poses.

    When ``manual_only=True`` (R0N/R1/R2), the linear head predicts only the 120 manual
    channels and appends the registered ``neutral_face`` constant (13-D normalized raw 0.0),
    guaranteeing exact neutral raw face output without wasting decoder capacity on face.
    """

    def __init__(self, latent_dim: int, width: int, depth: int, heads: int,
                 out_dim: int = POSE_DIM, mlp_ratio: float = 4.0, manual_only: bool = True):
        super().__init__()
        self.manual_only = bool(manual_only)
        head_dim = MANUAL_DIM if self.manual_only else out_dim
        self.inp = nn.Linear(latent_dim, width)
        self.transformer = Transformer(width, depth, heads, mlp_ratio, rope=True)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, head_dim)
        self.register_buffer("neutral_face", torch.zeros(FACE_DIM))

    def set_neutral_face(self, neutral_face: Tensor) -> None:
        self.neutral_face.copy_(neutral_face.to(device=self.neutral_face.device, dtype=torch.float32))

    def forward(self, z: Tensor, valid: Tensor) -> Tensor:
        h = self.head(self.norm(self.transformer(self.inp(z), valid)[-1])).float()
        if self.manual_only:
            face = self.neutral_face.view(1, 1, FACE_DIM).expand(h.shape[0], h.shape[1], FACE_DIM)
            h = torch.cat([h, face.to(h.dtype)], dim=-1)
        return h


class JointTimeAdapter(nn.Module):
    """Trainable bridge from frozen R2 teacher H [B, K, 40, D] -> frame features [B, T, out_dim].

    No raw pose skip connection. Gradients flow strictly through this adapter (not teacher).
    """

    def __init__(self, in_dim: int = 192, out_dim: int = 768, patch: int = 2,
                 mode: str = "part_attn"):
        super().__init__()
        if mode not in ("part_attn", "mean_repeat"):
            raise ValueError(f"Unsupported adapter mode {mode!r}; expected 'part_attn' or 'mean_repeat'")
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.patch = int(patch)
        self.mode = mode
        self.norm = nn.LayerNorm(in_dim)
        if mode == "part_attn":
            self.part_queries = nn.Parameter(torch.randn(3, in_dim) * 0.02)
            self.part_k = nn.Linear(in_dim, in_dim)
            self.part_v = nn.Linear(in_dim, in_dim)
            self.proj = nn.Linear(3 * in_dim, self.patch * out_dim)
            self.subframe_emb = nn.Parameter(torch.randn(self.patch, out_dim) * 0.02)
        else:
            self.proj = nn.Linear(3 * in_dim, out_dim)
            self.subframe_emb = nn.Parameter(torch.zeros(self.patch, out_dim))
        self.out_norm = nn.LayerNorm(out_dim)
        init_weights(self)

    def forward(self, h: Tensor, lengths: Tensor, target_len: int) -> Tensor:
        """h: [B, K, 40, D] -> [B, T, out_dim] masked by valid frames."""
        b, k, _, d = h.shape
        x = self.norm(h)
        pooled_parts = []
        if self.mode == "part_attn":
            kv_k = self.part_k(x)
            kv_v = self.part_v(x)
            scale = d ** -0.5
            for p_idx, sl in enumerate(MANUAL_PART_GROUPS):
                q = self.part_queries[p_idx]  # [D]
                scores = (kv_k[:, :, sl, :] * q).sum(dim=-1) * scale  # [B, K, Jp]
                weights = F.softmax(scores.float(), dim=-1).to(x.dtype)
                pooled_parts.append((weights[..., None] * kv_v[:, :, sl, :]).sum(dim=2))
            cat = torch.cat(pooled_parts, dim=-1)  # [B, K, 3*D]
            expanded = self.proj(cat).reshape(b, k, self.patch, self.out_dim)
            expanded = expanded + self.subframe_emb.view(1, 1, self.patch, self.out_dim).to(expanded.dtype)
        else:
            for sl in MANUAL_PART_GROUPS:
                pooled_parts.append(x[:, :, sl, :].mean(dim=2))
            cat = torch.cat(pooled_parts, dim=-1)  # [B, K, 3*D]
            proj = self.proj(cat)  # [B, K, out_dim]
            expanded = proj[:, :, None, :].expand(b, k, self.patch, self.out_dim)
            expanded = expanded + self.subframe_emb.view(1, 1, self.patch, self.out_dim).to(expanded.dtype)

        frames = expanded.reshape(b, k * self.patch, self.out_dim)[:, :target_len, :]
        valid = valid_frames(lengths, target_len)
        return self.out_norm(frames) * valid[..., None]


class JointTimeFeatureProvider(nn.Module):
    """R2 feature provider wrapping a frozen JointTimeEncoder + trainable JointTimeAdapter.

    Teacher stays strictly under torch.no_grad() and uses frozen pretrained rot6d stats.
    """

    def __init__(self, encoder_cfg: dict, adapter_cfg: dict | None = None, out_dim: int = 768):
        super().__init__()
        adapter_cfg = adapter_cfg or {}
        distances = default_manual_graph_distances()
        self.patch = int(encoder_cfg.get("patch", 2))
        self.teacher_width = int(encoder_cfg.get("width", 192))
        self.out_dim = int(out_dim)
        self.encoder = JointTimeEncoder(
            distances=distances,
            patch=self.patch,
            width=self.teacher_width,
            heads=int(encoder_cfg.get("heads", 6)),
            local_blocks=int(encoder_cfg.get("local_blocks", 2)),
            global_blocks=int(encoder_cfg.get("global_blocks", 4)),
            local_window=int(encoder_cfg.get("local_window", 8)),
            relative_limit=int(encoder_cfg.get("relative_limit", 64)),
            mlp_ratio=float(encoder_cfg.get("mlp_ratio", 4.0)),
            dropout=float(encoder_cfg.get("dropout", 0.0)),
        )
        self.encoder.requires_grad_(False)
        self.teacher_stats = Standardizer((N_MANUAL_GROUPS, 6))
        self.register_buffer("soke_mean", torch.zeros(POSE_DIM))
        self.register_buffer("soke_std", torch.ones(POSE_DIM))
        self.register_buffer("hand_mean", torch.zeros(N_MANUAL_GROUPS, 3))
        self.adapter = JointTimeAdapter(
            in_dim=self.teacher_width,
            out_dim=self.out_dim,
            patch=self.patch,
            mode=str(adapter_cfg.get("mode", "part_attn")),
        )

    def set_soke_assets(self, mean: Tensor, std: Tensor, hand_mean: Tensor | None = None) -> None:
        self.soke_mean.copy_(mean.float().to(self.soke_mean.device))
        self.soke_std.copy_(std.float().to(self.soke_std.device))
        if hand_mean is not None:
            self.hand_mean.copy_(hand_mean[:N_MANUAL_GROUPS].float().to(self.hand_mean.device))

    def load_joint_teacher(self, jepa: JointTimeJEPA) -> None:
        self.encoder.load_state_dict(jepa.teacher.state_dict())
        self.teacher_stats.load_state_dict(jepa.standardizer.state_dict())
        self.encoder.requires_grad_(False)

    @torch.no_grad()
    def extract_teacher_h(self, poses_norm: Tensor, lengths: Tensor) -> Tensor:
        """SOKE normalized [B, T, 133] -> physical rot6d -> frozen teacher H [B, K, 40, D]."""
        self.encoder.eval()
        with torch.autocast(poses_norm.device.type, enabled=False):
            raw = poses_norm.float() * self.soke_std + self.soke_mean
            aa = raw[..., :MANUAL_DIM].reshape(raw.shape[0], raw.shape[1], N_MANUAL_GROUPS, 3)
            aa = aa + self.hand_mean.view(1, 1, N_MANUAL_GROUPS, 3)
            rot6d = so3.matrix_to_6d(so3.aa_to_matrix(aa))
            rot6d_norm = self.teacher_stats(rot6d)
        return self.encoder.clean_features(rot6d_norm, lengths)

    def forward(self, poses_norm: Tensor, lengths: Tensor) -> Tensor:
        with torch.no_grad():
            h = self.extract_teacher_h(poses_norm, lengths)
        return self.adapter(h, lengths, target_len=poses_norm.shape[1])


class FullHDecoder(nn.Module):
    """Shallow full-H oracle decoder (05 §7.3) with no 64-D bottleneck.

    Isolates frozen teacher representational capacity from compressor bottleneck loss.
    """

    def __init__(self, in_dim: int, width: int = 512, depth: int = 2, heads: int = 8,
                 manual_only: bool = True):
        super().__init__()
        self.manual_only = bool(manual_only)
        self.decoder = MotionDecoder(
            latent_dim=in_dim,
            width=width,
            depth=depth,
            heads=heads,
            out_dim=POSE_DIM,
            manual_only=manual_only,
        )
        init_weights(self.decoder)

    def set_neutral_face(self, neutral_face: Tensor) -> None:
        self.decoder.set_neutral_face(neutral_face)

    def forward(self, features: Tensor, lengths: Tensor) -> Tensor:
        valid = valid_frames(lengths, features.shape[1])
        return self.decoder(features, valid) * valid[..., None]


class LatentSpace(nn.Module):
    """Unified frozen teacher + compressor + decoder + flow stats for R0/R0N/R1 and R2."""

    def __init__(self, kind: str, latent_dim: int, encoder: dict, compressor: dict,
                 decoder: dict, *, face_policy: str = "neutral",
                 adapter: dict | None = None):
        super().__init__()
        if kind not in ("jepa", "joint_time", "v2_teacher"):
            raise ValueError(f"Unsupported LatentSpace kind {kind!r}; expected 'jepa', 'joint_time'"
                             " or 'v2_teacher'")
        if face_policy not in ("full", "neutral"):
            raise ValueError(f"Unsupported face_policy {face_policy!r}")

        self.kind = kind
        self.latent_dim = int(latent_dim)
        self.face_policy = face_policy
        self.manual_only = face_policy == "neutral"

        if kind == "jepa":
            self.input_velocity = bool(encoder["input_velocity"])
            self.feature_layers = int(encoder["feature_layers"])
            if not self.input_velocity:
                raise ValueError("SignRAE frame encoder requires pose velocities")
            self.feature_dim = int(encoder["width"])
            self.encoder = FrameEncoder(
                2 * POSE_DIM,
                self.feature_dim,
                int(encoder["depth"]),
                int(encoder["heads"]),
                float(encoder["mlp_ratio"]),
            )
            self.provider = None
            init_weights(self.encoder)
            self.encoder.requires_grad_(False)
        else:
            self.input_velocity = False
            self.feature_layers = 1
            self.feature_dim = int((adapter or {}).get("out_dim", 768))
            self.encoder = None
            if kind == "v2_teacher":  # affinity_v3 R2: frozen core EMA teacher (07 §10.4)
                from .v2_teacher import V2TeacherProvider

                self.provider = V2TeacherProvider(encoder, adapter, out_dim=self.feature_dim)
            else:
                self.provider = JointTimeFeatureProvider(
                    encoder_cfg=encoder, adapter_cfg=adapter, out_dim=self.feature_dim
                )

        self.compressor = Compressor(
            self.feature_dim,
            self.latent_dim,
            int(compressor["attn_width"]),
            int(compressor["heads"]),
            bool(compressor.get("rope", True)),
        )
        self.decoder = MotionDecoder(
            self.latent_dim,
            int(decoder["width"]),
            int(decoder["depth"]),
            int(decoder["heads"]),
            out_dim=POSE_DIM,
            mlp_ratio=float(decoder.get("mlp_ratio", 4.0)),
            manual_only=self.manual_only,
        )
        init_weights(self.compressor)
        init_weights(self.decoder)

        self.register_buffer("neutral_face", torch.zeros(FACE_DIM))
        self.register_buffer("latent_mean", torch.zeros(self.latent_dim))
        self.register_buffer("latent_std", torch.ones(self.latent_dim))

    def set_neutral_face(self, neutral_face: Tensor) -> None:
        nf = neutral_face.float().to(self.neutral_face.device)
        self.neutral_face.copy_(nf)
        self.decoder.set_neutral_face(nf)

    def load_teacher(self, jepa: SignJEPA | JointTimeJEPA) -> None:
        if self.kind == "jepa":
            if not isinstance(jepa, SignJEPA):
                raise TypeError("kind='jepa' requires SignJEPA teacher")
            if (jepa.input_velocity != self.input_velocity
                    or jepa.feature_layers != self.feature_layers):
                raise ValueError("Sign-JEPA input_velocity or feature_layers differ from LatentSpace")
            assert self.encoder is not None
            self.encoder.load_state_dict(jepa.teacher.state_dict())
            self.encoder.requires_grad_(False)
        else:
            if self.kind == "v2_teacher":
                raise TypeError("kind='v2_teacher' loads the core teacher via provider.load_v2_teacher")
            if not isinstance(jepa, JointTimeJEPA):
                raise TypeError("kind='joint_time' requires JointTimeJEPA teacher")
            assert self.provider is not None
            self.provider.load_joint_teacher(jepa)

    def trainable_parameters(self) -> list[nn.Parameter]:
        params = [*self.compressor.parameters(), *self.decoder.parameters()]
        if self.provider is not None:
            params.extend(self.provider.adapter.parameters())
        return params

    def _sanitize_input_poses(self, poses: Tensor) -> Tensor:
        if not self.manual_only:
            return poses
        out = poses.clone()
        out[..., MANUAL_DIM:] = self.neutral_face.to(device=poses.device, dtype=poses.dtype)
        return out

    def features(self, poses: Tensor, lengths: Tensor) -> Tensor:
        """Extract [B, T, feature_dim] features.

        For R0/R0N/R1 ('jepa'), teacher runs strictly under torch.no_grad().
        For R2 ('joint_time'), teacher runs under torch.no_grad() while adapter stays differentiable.
        """
        poses = self._sanitize_input_poses(poses)
        if self.kind == "jepa":
            assert self.encoder is not None
            with torch.no_grad():
                valid = valid_frames(lengths, poses.shape[1])
                self.encoder.eval()
                _, hidden = self.encoder(with_velocity(poses, lengths), valid)
                return frame_features(hidden, self.feature_layers)
        assert self.provider is not None
        return self.provider(poses, lengths)

    def posterior(self, poses: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        """(mean, logvar) [B, T, d] in un-normalized latent coordinates."""
        valid = valid_frames(lengths, poses.shape[1])
        return self.compressor(self.features(poses, lengths), valid)

    def decode(self, z: Tensor, lengths: Tensor) -> Tensor:
        valid = valid_frames(lengths, z.shape[1]).unsqueeze(-1)
        return self.decoder(z, valid.squeeze(-1)).float() * valid

    def from_flow(self, q: Tensor) -> Tensor:
        return q.float() * self.latent_std + self.latent_mean

    def decode_flow(self, q: Tensor, lengths: Tensor) -> Tensor:
        return self.decode(self.from_flow(q), lengths)


def part_mse(predicted: Tensor, target: Tensor, valid: Tensor,
             weights: dict[str, float], manual_only: bool = True
             ) -> tuple[Tensor, dict[str, Tensor]]:
    """Part-weighted MSE. Excludes face from denominator when manual_only=True."""
    slices = MANUAL_PART_SLICES if manual_only else PART_SLICES
    parts, sizes = {}, {}
    for name, sl in slices.items():
        parts[name] = masked_mean((predicted[..., sl] - target[..., sl]).square(), valid)
        sizes[name] = sl.stop - sl.start
    norm = sum(float(weights.get(n, 1.0)) * sizes[n] for n in parts)
    if norm <= 0:
        raise ValueError("Part MSE weights must have positive total weight")
    total = sum(float(weights.get(n, 1.0)) * sizes[n] * parts[n] for n in parts) / norm
    return total, parts


def autoencoder_losses(space: LatentSpace, poses: Tensor, lengths: Tensor,
                       cfg: dict) -> dict[str, Tensor]:
    """Pose reconstruction MSE (manual-only in neutral policy) + Gaussian KL penalty."""
    valid = valid_frames(lengths, poses.shape[1])
    mean, logvar = space.posterior(poses, lengths)
    z = mean + torch.randn_like(mean) * (0.5 * logvar).exp() if space.training else mean
    recon = space.decode(z, lengths)
    target = poses.float()

    raw_weights = cfg.get("part_weights", [1, 1, 1, 0] if space.manual_only else [1, 1, 1, 1])
    if len(raw_weights) == 3:
        weights = dict(zip(MANUAL_PART_SLICES, raw_weights, strict=True))
    else:
        weights = dict(zip(PART_SLICES, raw_weights, strict=True))

    rec, parts = part_mse(recon, target, valid, weights, manual_only=space.manual_only)
    if space.manual_only:
        mse = masked_mean((recon[..., :MANUAL_DIM] - target[..., :MANUAL_DIM]).square(), valid)
    else:
        mse = masked_mean((recon - target).square(), valid)

    kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1.0).sum(-1)
    kl = masked_mean(kl, valid)
    return {
        "mse": mse.detach(),
        **{f"mse_{k}": v.detach() for k, v in parts.items()},
        "kl": kl.detach(),
        "loss": rec + float(cfg["kl_weight"]) * kl,
    }


def full_h_losses(decoder: FullHDecoder, features: Tensor, poses: Tensor,
                  lengths: Tensor) -> dict[str, Tensor]:
    """Shallow full-H oracle loss on manual (or full) channels."""
    valid = valid_frames(lengths, poses.shape[1])
    recon = decoder(features, lengths)
    target = poses.float()
    if decoder.manual_only:
        mse = masked_mean((recon[..., :MANUAL_DIM] - target[..., :MANUAL_DIM]).square(), valid)
    else:
        mse = masked_mean((recon - target).square(), valid)
    return {"mse": mse.detach(), "loss": mse}
