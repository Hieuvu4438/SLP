"""Convert normalized SOKE-133 poses to physically decoded rotation columns."""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from slp.geometry import aa_to_matrix, matrix_to_6d, matrix_to_aa, rotation_6d_to_matrix

# 41 joints in SOKE feature order, followed by the 10 expression coefficients.
EXPRESSION = slice(246, 256)
WIDTH = 256
PART_JOINTS = (
    (0, 3), (1, 4, 6), (2, 5, 7), (8,), (9,),
    tuple(range(10, 25)), tuple(range(25, 40)), (40,),
)
PART_CHANNELS = tuple(
    tuple(joint * 6 + axis for joint in part for axis in range(6)) for part in PART_JOINTS
) + (tuple(range(EXPRESSION.start, EXPRESSION.stop)),)


def load_hand_offset(model_dir: Path) -> Tensor:
    offset = torch.zeros(41, 3)
    with np.load(model_dir / "smplx" / "SMPLX_NEUTRAL.npz") as rig:
        offset[10:25] = torch.from_numpy(rig["hands_meanl"].reshape(15, 3))
        offset[25:40] = torch.from_numpy(rig["hands_meanr"].reshape(15, 3))
    return offset


class PoseCodec(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray, offset: Tensor):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.register_buffer("offset", offset)
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))

    def physical_columns(self, poses: Tensor) -> Tensor:
        raw = poses.float() * self.std + self.mean
        rotations = aa_to_matrix(raw[..., :123].unflatten(-1, (41, 3)) + self.offset)
        # Preserve the benchmark's expression normalization.
        return torch.cat((matrix_to_6d(rotations).flatten(-2), poses[..., 123:].float()), dim=-1)

    def encode(self, poses: Tensor) -> Tensor:
        return (self.physical_columns(poses) - self.center) / self.scale

    def rotations(self, state: Tensor) -> Tensor:
        x = state.float() * self.scale + self.center
        return rotation_6d_to_matrix(x[..., :EXPRESSION.start].unflatten(-1, (41, 6)))

    def pack_rotations(self, rotations: Tensor, expressions: Tensor) -> Tensor:
        """Return normalized 6D columns and the existing normalized expressions."""
        flat = matrix_to_6d(rotations).flatten(-2)
        columns = (flat - self.center[:EXPRESSION.start]) / self.scale[:EXPRESSION.start]
        return torch.cat((columns, expressions), dim=-1)

    def decode(self, state: Tensor) -> Tensor:
        rotations = matrix_to_aa(self.rotations(state)) - self.offset
        aa = (rotations.flatten(-2) - self.mean[:123]) / self.std[:123]
        expression = state[..., EXPRESSION].float() * self.scale[EXPRESSION] + self.center[EXPRESSION]
        return torch.cat((aa, expression), dim=-1)
