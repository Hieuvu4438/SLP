"""Endpoint paths in rotation space, using ASF's existing 6D network coordinates."""

import torch
from torch import Tensor

from slp.geometry import aa_to_matrix, matrix_to_aa

from .representation import EXPRESSION, PoseCodec


class RotationPath:
    """Use the same projected source for the chord and geodesic controls."""

    MODES = {"linear", "projected_chord", "geodesic"}

    def __init__(self, codec: PoseCodec, mode: str):
        if mode not in self.MODES - {"linear"}:
            raise ValueError("rotation path must be projected_chord or geodesic")
        self.codec = codec
        self.mode = mode

    def project(self, state: Tensor) -> Tensor:
        with torch.autocast(device_type=state.device.type, enabled=False):
            return self.codec.pack_rotations(self.codec.rotations(state), state[..., EXPRESSION])

    def advance(self, source: Tensor, target: Tensor, weight: Tensor | float) -> Tensor:
        """Advance along the chosen rotational path and linearly interpolate expressions."""
        with torch.autocast(device_type=source.device.type, enabled=False):
            source, target = source.float(), target.float()
            expression = source[..., EXPRESSION].lerp(target[..., EXPRESSION], weight)
            r0 = self.codec.rotations(source)
            r1 = self.codec.rotations(target)
            if self.mode == "geodesic":
                axis = matrix_to_aa(r0.transpose(-1, -2) @ r1)
                angle_fraction = weight.unsqueeze(-1) if isinstance(weight, Tensor) else weight
                rotation = r0 @ aa_to_matrix(angle_fraction * axis)
            else:
                start, end = (self.codec.pack_rotations(r, expression) for r in (r0, r1))
                rotation = self.codec.rotations(start.lerp(end, weight))
            return self.codec.pack_rotations(rotation, expression)
