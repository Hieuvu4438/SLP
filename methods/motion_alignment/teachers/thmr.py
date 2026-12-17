"""Frozen 14-frame motion retrieval encoder released with HandMDM (arXiv:2508.15902)."""

import math
from pathlib import Path

import torch
from torch import Tensor, nn

from slp.geometry import aa_to_matrix

from .adapters import verify_file_sha256

THMR_HASHES = {
    "last.ckpt": "73a1b6ffd160ccca145eafb1c19b5b2c8666ff90636d6ce6d5917b9b12729859",
    "mean.pt": "68c5f8a7985c342972540db210b33a09958dd015810da4ed624bf487f5929c64",
    "std.pt": "94114fd99eae8f87561367c72b431adec40e69dbbc54ece434c86b69f5582f86",
}


def thmr_input(pose: Tensor, hand_mean: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """SOKE denormalized AA -> THMR normalized 6D. Impute missing spines and the face with the BOBSL mean."""
    if pose.ndim != 2 or pose.shape[-1] != 133 or not len(pose):
        raise ValueError("THMR expects a nonempty physical [T,133] sequence")
    aa = torch.cat((pose[:, :30], pose[:, 30:120] + hand_mean), -1)
    # Inverse of HandMDM prepare/motion_feats_to_smpl.py, with rows, not columns.
    six = aa_to_matrix(-aa.reshape(-1, 40, 3))[..., :2, :].reshape(len(aa), 240)
    out = pose.new_zeros(len(pose), 274)
    out[:, 18:258] = (six - mean[18:258]) / std[18:258].clamp_min(1e-8)
    return out


class THMRTeacher(nn.Module):
    """Use posterior mean, no sampled VAE noise, text input or diffusion timestep."""

    def __init__(self, folder: str | Path, *, random_init=False, random_seed=17):
        super().__init__()
        folder = Path(folder)
        for name, sha in THMR_HASHES.items():
            if not (random_init and name == "last.ckpt"):
                verify_file_sha256(folder / name, sha)
        for key in ("mean", "std"):
            self.register_buffer(
                key, torch.load(folder / f"{key}.pt", weights_only=True, map_location="cpu")
            )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(random_seed)
            self.projection = nn.Linear(274, 256)
            self.tokens = nn.Parameter(torch.randn(2, 256))
            block = nn.TransformerEncoderLayer(256, 4, 1024, 0.1, "gelu", batch_first=True)
            self.seqTransEncoder = nn.TransformerEncoder(
                block, num_layers=6, enable_nested_tensor=False
            )
        if not random_init:
            state = torch.load(
                folder / "last.ckpt", map_location="cpu", weights_only=True, mmap=True
            )["state_dict"]
            prefix = "motion_encoder."
            params = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
            self.load_state_dict({**params, "mean": self.mean, "std": self.std}, strict=True)
        angles = torch.arange(16)[:, None] * torch.exp(
            torch.arange(0, 256, 2) * (-math.log(10000.0) / 256)
        )
        self.register_buffer(
            "pos", torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(1), persistent=False
        )
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def encode_windows(self, windows: Tensor) -> Tensor:
        h = self.projection(windows)
        h = torch.cat([self.tokens.expand(len(h), -1, -1), h], dim=1)
        return self.seqTransEncoder(h + self.pos)[:, 0]

    @torch.no_grad()
    def extract_clip(self, pose_norm: Tensor, fk: nn.Module) -> Tensor:
        """Output one 256D target per pair of frames, centered at 2*i + 0.5."""
        x = thmr_input(
            pose_norm.float() * fk.std + fk.mean,
            torch.cat([fk.left_hand_mean, fk.right_hand_mean]),
            self.mean,
            self.std,
        )
        centres = torch.arange(0, len(x), 2, device=x.device)
        indices = (centres[:, None] + torch.arange(-6, 8, device=x.device)).clamp(0, len(x) - 1)
        return self.encode_windows(x[indices])
