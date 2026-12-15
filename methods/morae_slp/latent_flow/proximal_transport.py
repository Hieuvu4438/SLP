"""Perturb arm conditioning while optionally transporting the wrist label."""

from __future__ import annotations

from torch import Tensor

from slp.geometry import aa_to_matrix as axis_angle_to_matrix
from slp.geometry import matrix_to_aa as matrix_to_axis_angle

PROXIMAL_JOINTS = (1, 2, 4, 5, 6, 7)
WRIST_JOINTS = (8, 9)


def wrist_parents(rotations: Tensor) -> Tensor:
    """Fixed-spine SOKE parent orientations for left and right wrist."""
    return (rotations[..., [1, 2], :, :] @ rotations[..., [4, 5], :, :]
            @ rotations[..., [6, 7], :, :])


def _wrist_labels(old: Tensor, new: Tensor) -> Tensor:
    transferred = wrist_parents(new).transpose(-2, -1) @ wrist_parents(old)
    return matrix_to_axis_angle(transferred @ old[..., WRIST_JOINTS, :, :])


def transport_proximal(
    normalized: Tensor,
    delta: Tensor,
    mean: Tensor,
    std: Tensor,
    preserve_global: bool,
) -> Tensor:
    """Apply SO(3) perturbations to the collars, shoulders and elbows."""
    pose = normalized[..., :30] * std[:30] + mean[:30]
    local = pose.unflatten(-1, (10, 3))
    rotation = axis_angle_to_matrix(local)
    perturbed = rotation.clone()
    changed = axis_angle_to_matrix(delta) @ rotation[..., PROXIMAL_JOINTS, :, :]
    perturbed[..., PROXIMAL_JOINTS, :, :] = changed
    answer = local.clone()
    answer[..., PROXIMAL_JOINTS, :] = matrix_to_axis_angle(changed)
    if preserve_global:
        answer[..., WRIST_JOINTS, :] = _wrist_labels(rotation, perturbed)
    result = normalized.clone()
    result[..., :30] = (answer.flatten(-2) - mean[:30]) / std[:30]
    return result


def replace_proximal(
    pose: Tensor,
    proximal: Tensor,
    mean: Tensor,
    std: Tensor,
    preserve_global: bool,
) -> Tensor:
    """Replace the observed proximal state and optionally transport wrist labels."""
    result = pose.clone()
    result[..., :24] = proximal[..., :24]
    result[..., 120:] = proximal[..., 120:]
    if preserve_global:
        old = axis_angle_to_matrix((pose[..., :30] * std[:30] + mean[:30]).unflatten(-1, (10, 3)))
        new = axis_angle_to_matrix((result[..., :30] * std[:30]
                                    + mean[:30]).unflatten(-1, (10, 3)))
        wrist = _wrist_labels(old, new).flatten(-2)
        result[..., 24:30] = (wrist - mean[24:30]) / std[24:30]
    return result
