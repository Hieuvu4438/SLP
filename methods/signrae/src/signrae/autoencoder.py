"""Framewise Gaussian compressor and pose decoder for the frozen Sign-JEPA teacher."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .data import PART_SLICES, POSE_DIM, valid_frames, with_velocity
from .jepa import FrameEncoder, SignJEPA, frame_features
from .layers import Attention, Transformer, init_weights, masked_mean

class Compressor(nn.Module):
    """h = LN(H + MHA(LN(H))); (mean, logvar) = Linear(h). One attention layer, as in FAE/MoRAE."""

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
    def __init__(self, latent_dim: int, width: int, depth: int, heads: int,
                 out_dim: int = POSE_DIM, mlp_ratio: float = 4.0):
        super().__init__()
        self.inp = nn.Linear(latent_dim, width)
        self.transformer = Transformer(width, depth, heads, mlp_ratio, rope=True)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, out_dim)

    def forward(self, z: Tensor, valid: Tensor) -> Tensor:
        return self.head(self.norm(self.transformer(self.inp(z), valid)[-1]))


class LatentSpace(nn.Module):
    """Frozen teacher, compressor, decoder and flow normalization."""

    def __init__(self, kind: str, latent_dim: int, encoder: dict, compressor: dict,
                 decoder: dict):
        super().__init__()
        if kind != "jepa":
            raise ValueError("SignRAE requires the Sign-JEPA latent space")
        self.latent_dim = latent_dim
        self.kind = kind
        self.input_velocity = encoder["input_velocity"]
        self.feature_layers = encoder["feature_layers"]
        if not self.input_velocity:
            raise ValueError("SignRAE requires pose velocities")
        self.encoder = FrameEncoder(2 * POSE_DIM, encoder["width"], encoder["depth"],
                                    encoder["heads"], encoder["mlp_ratio"])
        self.compressor = Compressor(encoder["width"], latent_dim, compressor["attn_width"],
                                     compressor["heads"], compressor["rope"])
        self.decoder = MotionDecoder(latent_dim, decoder["width"], decoder["depth"],
                                     decoder["heads"])
        for module in (self.encoder, self.compressor, self.decoder):
            init_weights(module)
        self.encoder.requires_grad_(False)
        self.register_buffer("latent_mean", torch.zeros(self.latent_dim))
        self.register_buffer("latent_std", torch.ones(self.latent_dim))

    def load_teacher(self, jepa: SignJEPA) -> None:
        if (jepa.input_velocity != self.input_velocity
                or jepa.feature_layers != self.feature_layers):
            raise ValueError("Sign-JEPA input or feature layers differ from the latent config")
        self.encoder.load_state_dict(jepa.teacher.state_dict())
        self.encoder.requires_grad_(False)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [*self.compressor.parameters(), *self.decoder.parameters()]

    @torch.no_grad()
    def features(self, poses: Tensor, lengths: Tensor) -> Tensor:
        valid = valid_frames(lengths, poses.shape[1])
        self.encoder.eval()
        _, hidden = self.encoder(with_velocity(poses, lengths), valid)
        return frame_features(hidden, self.feature_layers)

    def posterior(self, poses: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        """(mean, logvar) [B, T, d] in un-normalised latent coordinates."""
        valid = valid_frames(lengths, poses.shape[1])
        return self.compressor(self.features(poses, lengths), valid)

    def decode(self, z: Tensor, lengths: Tensor) -> Tensor:
        valid = valid_frames(lengths, z.shape[1]).unsqueeze(-1)
        return self.decoder(z, valid.squeeze(-1)).float() * valid

    # --- flow coordinates: per-channel standardisation with train statistics (paper Sec. 3.3)
    def from_flow(self, q: Tensor) -> Tensor:
        return q.float() * self.latent_std + self.latent_mean

    def decode_flow(self, q: Tensor, lengths: Tensor) -> Tensor:
        return self.decode(self.from_flow(q), lengths)


def part_mse(predicted: Tensor, target: Tensor, valid: Tensor, weights: dict[str, float]
             ) -> tuple[Tensor, dict[str, Tensor]]:
    """Part-weighted MSE. Each part's mean squared error is weighted by w_p * (its channel count),
    so equal weights give exactly the plain MSE over all 133 channels (paper Eq. 2)."""
    parts, sizes = {}, {}
    for name, sl in PART_SLICES.items():
        parts[name] = masked_mean((predicted[..., sl] - target[..., sl]).square(), valid)
        sizes[name] = sl.stop - sl.start
    norm = sum(weights[n] * sizes[n] for n in parts)
    total = sum(weights[n] * sizes[n] * parts[n] for n in parts) / norm
    return total, parts


def autoencoder_losses(space: LatentSpace, poses: Tensor, lengths: Tensor,
                       cfg: dict) -> dict[str, Tensor]:
    """Pose reconstruction MSE with a KL penalty on the Gaussian posterior."""
    valid = valid_frames(lengths, poses.shape[1])
    mean, logvar = space.posterior(poses, lengths)
    z = mean + torch.randn_like(mean) * (0.5 * logvar).exp() if space.training else mean
    recon = space.decode(z, lengths)
    target = poses.float()
    weights = dict(zip(PART_SLICES, cfg["part_weights"], strict=True))
    rec, parts = part_mse(recon, target, valid, weights)
    mse = masked_mean((recon - target).square(), valid)
    kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).sum(-1)
    kl = masked_mean(kl, valid)
    return {"mse": mse.detach(), **{f"mse_{k}": v.detach() for k, v in parts.items()},
            "kl": kl.detach(), "loss": rec + cfg["kl_weight"] * kl}
