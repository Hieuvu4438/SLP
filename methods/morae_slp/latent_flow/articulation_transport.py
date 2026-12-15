"""Calibrate the covariance pilot from PHOENIX training pose/latent pairs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from slp.data import Split
from slp.skeleton_fk import SkeletonFK

from ..core.data import load_pose
from .latent_transport import window_coefficients


def broadcast_key(name: str) -> str:
    return name.rsplit("/", 1)[-1].rsplit("-", 1)[0]


@dataclass
class Windows:
    latent: Tensor   # [window, channel], first non-DC DCT coefficient
    pose: Tensor     # [window, 2, 18], change in wrist xyz and 15 landmark distances
    activity: Tensor # [window, 2, 2], separate magnitudes for wrist and handshape


def _window_pose(poses: Tensor, fk: SkeletonFK, width: int) -> list[tuple[Tensor, Tensor]]:
    windows = poses.unflatten(0, (-1, width))
    frames = torch.linspace(0, width - 1, 4, device=poses.device).round().long()
    select = windows[:, frames]
    idx = torch.triu_indices(6, 6, offset=1, device=poses.device)
    result = []
    for part in select.split(128):
        joints = fk.from_features(part)
        motions, activity = [], []
        for side in ("lhand", "rhand"):
            hand = joints[side]
            wrist = hand[..., 0, :] - joints["pelvis"]
            pts = hand[..., [0, 4, 8, 12, 16, 20], :]
            shape = (pts[..., idx[0], :] - pts[..., idx[1], :]).norm(dim=-1)
            motions.append(torch.cat((wrist[:, -1] - wrist[:, 0],
                                      shape[:, -1] - shape[:, 0]), dim=-1))
            activity.append(torch.stack((wrist.diff(dim=1).norm(dim=-1).sum(1),
                                         shape.diff(dim=1).norm(dim=-1).sum(1)), dim=-1))
        result.append((torch.stack(motions, dim=1).cpu(), torch.stack(activity, dim=1).cpu()))
    return result


@torch.no_grad()
def observe(split: Split, ids: list[int], q: list[Tensor], fk: SkeletonFK,
            device: torch.device, width: int) -> list[Windows]:
    """FK gets only a sparse set of frames per window, on the exact evaluator rig."""
    inputs = []
    lengths = []
    latent = []
    for clip_id, target in zip(ids, q, strict=True):
        count = len(target) // width
        lengths.append(count)
        pose = load_pose(split, clip_id)
        inputs.append(torch.from_numpy(pose[:count * width]))
        latent.append(window_coefficients(target[None], count, width)[0])
    if not sum(lengths):
        raise ValueError("Articulation calibration needs at least one complete pose window")
    motions, activity = [], []
    for poses in torch.cat(inputs).split(384 * width):
        for m, a in _window_pose(poses.to(device), fk, width):
            motions.append(m)
            activity.append(a)
    features = torch.cat(motions).split(lengths)
    amounts = torch.cat(activity).split(lengths)
    return [Windows(*record) for record in zip(latent, features, amounts, strict=True)]


def _stack(rows: list[Windows], attr: str) -> Tensor:
    return torch.cat([getattr(row, attr) for row in rows]).double()


def _readout(latent: Tensor, target: Tensor, keep: Tensor) -> Tensor:
    """Largest standardized ridge readout after projecting out earlier axes."""
    x = (latent - latent.mean(0)) @ keep
    y = (target - target.mean(0)) / target.std(0, unbiased=False).clamp_min(1e-7)
    cov = x.T @ x
    ridge = (.05 * cov.diag().mean()).clamp_min(1e-7)
    weights = torch.linalg.solve(cov + ridge * torch.eye(len(cov), dtype=x.dtype), x.T @ y)
    projected = keep @ weights
    direction = torch.linalg.svd(projected, full_matrices=False).U[:, 0]
    if projected.norm() < 1e-6:
        raise ValueError("Insufficient variation for a physical readout")
    return direction * torch.sign(direction[direction.abs().argmax()])


def readout_basis(rows: list[Windows]) -> Tensor:
    x = _stack(rows, "latent")
    y = _stack(rows, "pose")
    eye = torch.eye(x.shape[1], dtype=x.dtype)
    keep = eye.clone()
    axes = []
    for side in range(2):
        for group in (slice(0, 3), slice(3, 18)):
            direction = _readout(x, y[:, side, group], keep)
            axes.append(direction)
            keep = keep - torch.outer(direction, direction)
    return torch.stack(axes, dim=1).float()


def _phase(row: Windows, threshold: Tensor) -> Tensor:
    return (row.activity >= threshold).all(-1)


def _correlations(rows: list[Windows], axes: Tensor, threshold: Tensor,
                  selected: bool | None) -> tuple[Tensor, Tensor]:
    cross = torch.zeros((2, 3), dtype=torch.float64)
    clips = torch.zeros(2, dtype=torch.float64)
    for row in rows:
        modes = (row.latent.double() @ axes.double()).unflatten(-1, (2, 2))
        active = _phase(row, threshold)
        for side in range(2):
            x = modes[:, side] if selected is None else modes[active[:, side] == selected, side]
            if len(x) < 3:
                continue
            x = x - x.mean(0)
            # Weight clips equally so a long recording does not dominate calibration.
            cross[side] += torch.stack((x[:, 0].square(), x[:, 1].square(),
                                        x[:, 0] * x[:, 1])).mean(1)
            clips[side] += 1
    r = cross[:, 2] / (cross[:, 0] * cross[:, 1]).sqrt().clamp_min(1e-10)
    return r.float().clamp(-1, 1), clips.float()


def shuffled_correlations(rows: list[Windows], values: list[Tensor], threshold: Tensor, seed: int
                          ) -> tuple[list[Tensor], list[float]]:
    """Within activity quantiles, permute across clips while preserving each side's histogram."""
    activity = torch.cat([row.activity / threshold for row in rows]).sum(-1).numpy()
    owner = np.repeat(np.arange(len(rows)), [len(row.activity) for row in rows])
    signed = torch.cat(values).numpy().copy()
    rng = np.random.default_rng(seed)
    cross_clip = []
    for side in range(2):
        order = np.argsort(activity[:, side], kind="stable")
        transferred = 0
        for bucket in np.array_split(order, min(10, len(order))):
            ids = rng.permutation(bucket)
            grouped = ids[np.argsort(owner[ids], kind="stable")]
            _, counts = np.unique(owner[grouped], return_counts=True)
            shift = int(counts.max())
            sources = np.roll(grouped, shift)
            signed[grouped, side] = signed[sources, side]
            transferred += int(np.count_nonzero(owner[grouped] != owner[sources]))
        cross_clip.append(transferred / len(order))
    return list(torch.from_numpy(signed).split([len(row.activity) for row in rows])), cross_clip


@dataclass
class Calibration:
    axes: Tensor
    threshold: Tensor
    by_phase: Tensor
    fixed: Tensor
    diagnostics: dict

    def coefficients(self, rows: list[Windows], mode: str, seed: int,
                     strength: float) -> tuple[list[Tensor], list[float] | None]:
        if mode == "fixed_covariance":
            return [(strength * self.fixed).expand(len(row.activity), -1) for row in rows], None
        low, high = strength * self.by_phase
        values = [torch.where(_phase(row, self.threshold), high, low) for row in rows]
        if mode == "phase_covariance":
            return values, None
        if mode != "shuffled_phase":
            raise ValueError(f"Unknown covariance path {mode!r}")
        return shuffled_correlations(rows, values, self.threshold, seed)


def calibrate(rows: list[Windows], items: list[dict]) -> Calibration:
    groups = [broadcast_key(item["name"]) for item in items]
    folds = [int(hashlib.blake2b(name.encode(), digest_size=2).hexdigest(), 16) % 5
             for name in groups]
    fit = [row for row, fold in zip(rows, folds, strict=True) if fold]
    holdout = [row for row, fold in zip(rows, folds, strict=True) if fold == 0]
    if min(len(fit), len(holdout)) == 0:
        raise ValueError("Broadcast-based calibration requires data in both partitions")
    axes = readout_basis(fit)
    torch.testing.assert_close(axes.T @ axes, torch.eye(4), atol=2e-5, rtol=0)
    threshold = torch.quantile(_stack(fit, "activity"), .6, dim=0).clamp_min(1e-7).float()
    pooled, _ = _correlations(fit, axes, threshold, None)
    phases, details = [], {}
    for active in (False, True):
        r, n = _correlations(fit, axes, threshold, active)
        rho, held_n = _correlations(holdout, axes, threshold, active)
        weight = n / (n + 50)
        phases.append(weight * r + (1 - weight) * pooled)
        details[str(active)] = {"fit": r.tolist(), "fit_clips": n.tolist(),
                                "holdout": rho.tolist(), "holdout_clips": held_n.tolist()}
    by_phase = torch.stack(phases)
    fraction = torch.cat([_phase(row, threshold).float() for row in fit]).mean(0)
    # The constant-covariance control matches the RMS correlation of the phase path.
    fixed = ((1 - fraction) * by_phase[0].square() + fraction * by_phase[1].square()).sqrt()
    fixed *= torch.where(pooled >= 0, 1, -1)
    details.update({"fit_clips": len(fit), "holdout_clips": len(holdout),
                    "fraction_active": fraction.tolist(), "fixed": fixed.tolist(),
                    "phase_r": by_phase.tolist()})
    return Calibration(axes, threshold, by_phase, fixed, details)
