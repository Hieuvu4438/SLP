"""R2 feature provider: the frozen core (Method C) EMA teacher + SignRAE's trainable adapter.

Protocol 07 §10.4: reuse the frozen core EMA when native data, rotation order, normalizer and
cadence are compatible; train a feature adapter from ``[K, 40, 192]`` to the frame
representation; codec/generator fresh.  No weights are loaded by shape: the teacher is the v2
``Encoder`` itself, rebuilt from its own config and loaded strictly from a core SSL snapshot.

SOKE-normalized SignRAE poses ``[B, T, 133]`` are mapped back to physical axis-angle, the SOKE
hand mean is added, and rotations are built exactly as the core loader does (axis-angle ->
quaternion -> matrix -> 6D), then standardized with the core ``pose_stats``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from slp import geometry as so3

from ...encoder import Encoder
from ...pose import Standardizer
from .autoencoder import JointTimeAdapter
from .data import MANUAL_DIM, N_MANUAL_GROUPS, POSE_DIM, valid_frames

ENCODER_KEYS = ("patch", "width", "heads", "local_blocks", "global_blocks", "dropout")


def physical_rot6d(poses_norm: Tensor, mean: Tensor, std: Tensor, hand_mean: Tensor) -> Tensor:
    """SOKE-normalized poses -> core rotations ``[B, T, 40, 6]`` (same route as v2 ``Source``)."""
    raw = poses_norm.float() * std + mean
    aa = raw[..., :MANUAL_DIM].unflatten(-1, (N_MANUAL_GROUPS, 3)) + hand_mean
    return so3.matrix_to_6d(so3.quat_to_matrix(so3.aa_to_quat(aa)))


class V2TeacherProvider(nn.Module):
    """Frozen v2 encoder (never trained here) + trainable ``JointTimeAdapter``."""

    def __init__(self, encoder_cfg: dict, adapter_cfg: dict | None = None, out_dim: int = 768):
        super().__init__()
        cfg = {k: encoder_cfg[k] for k in ENCODER_KEYS}
        self.patch = int(cfg.pop("patch"))
        self.teacher_width = int(cfg["width"])
        # Graph distances are a buffer of the encoder: filled by the strict teacher load.
        placeholder = torch.zeros(N_MANUAL_GROUPS, N_MANUAL_GROUPS, dtype=torch.long)
        self.encoder = Encoder(placeholder, self.patch, cfg.pop("width"), **cfg)
        self.encoder.requires_grad_(False)
        self.teacher_stats = Standardizer((N_MANUAL_GROUPS, 6))
        self.register_buffer("soke_mean", torch.zeros(POSE_DIM))
        self.register_buffer("soke_std", torch.ones(POSE_DIM))
        self.register_buffer("hand_mean", torch.zeros(N_MANUAL_GROUPS, 3))
        self.adapter = JointTimeAdapter(in_dim=self.teacher_width, out_dim=int(out_dim),
                                        patch=self.patch,
                                        mode=str((adapter_cfg or {}).get("mode", "part_attn")))

    def set_soke_assets(self, mean: Tensor, std: Tensor, hand_mean: Tensor) -> None:
        self.soke_mean.copy_(mean.float())
        self.soke_std.copy_(std.float())
        self.hand_mean.copy_(hand_mean[:N_MANUAL_GROUPS].float())

    def load_v2_teacher(self, encoder_state: dict, pose_stats_state: dict) -> None:
        self.encoder.load_state_dict(encoder_state, strict=True)
        self.teacher_stats.load_state_dict(pose_stats_state, strict=True)
        self.encoder.requires_grad_(False)

    @torch.no_grad()
    def extract_teacher_h(self, poses_norm: Tensor, lengths: Tensor) -> Tensor:
        """``[B, T, 133]`` -> frozen core features ``[B, ceil(T/p), 40, D]``."""
        self.encoder.eval()
        b, t = poses_norm.shape[:2]
        pad = -t % self.patch
        with torch.autocast(poses_norm.device.type, enabled=False):
            rot6 = physical_rot6d(poses_norm, self.soke_mean, self.soke_std, self.hand_mean)
            rot6 = torch.cat((rot6, rot6.new_zeros(b, pad, N_MANUAL_GROUPS, 6)), 1)
            valid = valid_frames(lengths, t + pad)
            available = valid[..., None].expand(-1, -1, N_MANUAL_GROUPS)
            x = self.teacher_stats(rot6).masked_fill(~available[..., None], 0)
            return self.encoder(x, available, available, valid).float()

    def forward(self, poses_norm: Tensor, lengths: Tensor) -> Tensor:
        h = self.extract_teacher_h(poses_norm, lengths)
        return self.adapter(h, lengths, target_len=poses_norm.shape[1])
