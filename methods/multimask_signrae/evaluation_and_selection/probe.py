"""Frozen teacher diagnostics: Ridge/MLP physical probes, same-position rank & latent spectrum.

Implements 04_SSL_SLP_MultiMask_Integration.md §5 and 05_Fast_Candidate_Selection_Protocol.md §7:
- Streaming FP64 ridge probe with train-only standardization & unpenalized intercept.
- Supports both R0/R0N/R1 frame teachers ([B, T, 768] -> [B, T, 120]) and R2 joint-time
  teachers ([B, K, 40, 192] -> [B, K, 40, p*6]).
- Decodes predicted manual poses via differentiable SMPL-X SkeletonFK to report:
    * fingertip_mm (wrist-local fingertip MPJPE, weight 0.40)
    * wrist_mm     (torso-relative wrist MPJPE, weight 0.25)
    * finger_rad   (finger geodesic rotation error in rad, weight 0.15)
    * velocity_ms  (native physical velocity L1 in m/s, weight 0.10)
    * bimanual_mm  (inter-wrist distance MAE in mm, weight 0.10)
- Same-position FP64 covariance effective rank & variance across clips (without mixing
  positional embeddings!).
- Compact latent spectrum report (effective rank, dead dims, std-floor count, condition
  number, train/dev drift, and decoder noise sensitivity at sigma=0.02 / 0.05).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from slp import geometry as so3
from slp.skeleton_fk import SkeletonFK

from ..architecture.autoencoder import LatentSpace
from ..data_and_masking.data import MANUAL_DIM, N_MANUAL_GROUPS, PoseDataset, load_stats, valid_frames, with_velocity
from ..architecture.jepa import FrameEncoder, JointTimeEncoder, Standardizer, frame_features, pad_to_patch
from ..data_and_masking.training import make_loader

PROBE_WEIGHTS = {
    "fingertip_mm": 0.40,
    "wrist_mm": 0.25,
    "finger_rad": 0.15,
    "velocity_ms": 0.10,
    "bimanual_mm": 0.10,
}

WRISTS_SMPLX = (20, 21)
SPINE3_SMPLX = 9
HAND_TIPS = (4, 8, 12, 16, 20)


def effective_rank(gram: Tensor) -> float:
    eig = torch.linalg.eigvalsh(gram.double()).clamp_min(0.0)
    total = eig.sum().clamp_min(1e-30)
    p = eig / total
    if not torch.any(p > 0):
        return 0.0
    return float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()).item())


class SamePositionStats:
    """FP64 covariance after centering each fixed time position across clips."""

    def __init__(self, width: int, n_times: int, device: torch.device):
        self.n_times = int(n_times)
        self.total = torch.zeros((self.n_times, width), device=device, dtype=torch.float64)
        self.count = torch.zeros((self.n_times, 1), device=device, dtype=torch.float64)
        self.gram = torch.zeros((width, width), device=device, dtype=torch.float64)

    def add(self, h: Tensor, valid: Tensor) -> None:
        """h: [B, T, D], valid: [B, T] bool."""
        t = min(h.shape[1], self.n_times)
        x = h[:, :t].double() * valid[:, :t, None].double()
        self.count[:t] += valid[:, :t].double().sum(dim=0, keepdim=False)[:, None]
        self.total[:t] += x.sum(dim=0)
        flat = x.reshape(-1, x.shape[-1])
        self.gram += flat.T @ flat

    def report(self) -> dict[str, float]:
        cnt = self.count.clamp_min(1.0)
        norm = self.total / cnt.sqrt()
        total_n = self.count.sum().clamp_min(1.0)
        cov = (self.gram - norm.T @ norm) / total_n
        diag = cov.diag().clamp_min(0.0)
        sd = diag.sqrt().clamp_min(1e-12)
        corr = cov / (sd[:, None] * sd[None, :])
        return {
            "effective_rank": effective_rank(cov),
            "standardized_effective_rank": effective_rank(corr),
            "variance": float(diag.mean().item()),
            "frames": int(self.count.sum().item()),
        }


@torch.no_grad()
def _extract_frame_h(encoder: FrameEncoder, poses: Tensor, lengths: Tensor,
                     feature_layers: int, neutral_face: Tensor | None) -> Tensor:
    if neutral_face is not None:
        poses = poses.clone()
        poses[..., MANUAL_DIM:] = neutral_face.to(device=poses.device, dtype=poses.dtype)
    valid = valid_frames(lengths, poses.shape[1])
    encoder.eval()
    _, hidden = encoder(with_velocity(poses, lengths), valid)
    return frame_features(hidden, feature_layers)


@torch.no_grad()
def fit_ridge_frame(
    encoder: FrameEncoder,
    feature_layers: int,
    train_split,
    train_indices: list[int],
    device: torch.device,
    *,
    regularization: float = 1e-3,
    batch_size: int = 32,
    workers: int = 0,
    neutral_face: Tensor | None = None,
) -> Tensor:
    """Streaming FP64 ridge regression H [N, D] -> manual poses [N, 120] with unpenalized intercept."""
    if regularization <= 0:
        raise ValueError("Ridge regularization must be positive")
    width = encoder.width
    gram = torch.zeros((width + 1, width + 1), device=device, dtype=torch.float64)
    xy = torch.zeros((width + 1, MANUAL_DIM), device=device, dtype=torch.float64)

    loader = make_loader(
        PoseDataset(train_split, crop=None, indices=train_indices),
        {"batch_size": batch_size, "microbatch": batch_size},
        workers, device, seed=0, shuffle=False,
    )
    for microbatches in loader:
        for mb in microbatches:
            b = mb.to(device)
            valid = valid_frames(b.lengths, b.values.shape[1])
            h = _extract_frame_h(encoder, b.values, b.lengths, feature_layers, neutral_face)
            h_v = h[valid].double()
            y_v = b.values[..., :MANUAL_DIM][valid].double()
            h1 = torch.cat([h_v, torch.ones((len(h_v), 1), device=device, dtype=torch.float64)], dim=-1)
            gram += h1.T @ h1
            xy += h1.T @ y_v

    count = gram[-1, -1].clamp_min(1.0)
    mean = gram[:-1, -1] / count
    var = (gram[:-1, :-1].diagonal() / count - mean.square()).clamp_min(1e-5)
    gram[:-1, :-1].diagonal().add_(float(regularization) * count * var)
    return torch.linalg.solve(gram, xy).float()  # [D+1, 120]


@torch.no_grad()
def physical_probe_metrics(
    pred_manual_norm: Tensor,
    ref_manual_norm: Tensor,
    lengths: Tensor,
    meta: list[dict[str, Any]] | None,
    skel_fk: SkeletonFK,
    soke_mean: Tensor,
    soke_std: Tensor,
    chunk: int = 256,
) -> dict[str, np.ndarray]:
    """Decode normalized manual [B, T, 120] -> physical fingertip/wrist/finger_rad/vel/bimanual."""
    device = pred_manual_norm.device
    b, t_max, _ = pred_manual_norm.shape
    valid = valid_frames(lengths, t_max)
    m120 = soke_mean[:MANUAL_DIM].to(device)
    s120 = soke_std[:MANUAL_DIM].to(device)
    hm40 = skel_fk.hand_mean[:N_MANUAL_GROUPS].to(device)

    def _to_rotmats(x_norm: Tensor) -> Tensor:
        raw = x_norm.float() * (s120 + 1e-10) + m120
        aa = raw.reshape(b, t_max, N_MANUAL_GROUPS, 3) + hm40.view(1, 1, N_MANUAL_GROUPS, 3)
        return so3.aa_to_matrix(aa)

    rot_p = _to_rotmats(pred_manual_norm)
    rot_q = _to_rotmats(ref_manual_norm)

    # Finger geodesic angle error (rad) on 30 finger joints (10:40).
    dq = rot_p[..., 10:, :, :].transpose(-1, -2) @ rot_q[..., 10:, :, :]
    skew = dq - dq.transpose(-1, -2)
    sine = skew[..., (2, 0, 1), (1, 2, 0)].norm(dim=-1) / 2.0
    cosine = (dq.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0
    finger_rad = torch.atan2(sine, cosine)  # [B, T, 30]

    def _fk_all(rot40: Tensor) -> dict[str, Tensor]:
        jaw = torch.eye(3, device=device).expand(b, t_max, 1, 3, 3)
        rot41 = torch.cat([rot40, jaw], dim=-3).reshape(b * t_max, 41, 3, 3)
        rows = [skel_fk(c, return_transforms=True) for c in rot41.split(chunk)]
        return {
            k: torch.cat([r[k] for r in rows], dim=0).reshape(b, t_max, *rows[0][k].shape[1:])
            for k in ("joint_positions", "joint_rotations", "lhand", "rhand")
        }

    p = _fk_all(rot_p)
    q = _fk_all(rot_q)

    # Wrist-local fingertips (mm).
    def _local_tips(out: dict[str, Tensor]) -> Tensor:
        sides = []
        for hkey, widx in zip(("lhand", "rhand"), WRISTS_SMPLX, strict=True):
            centered = out[hkey][..., HAND_TIPS, :] - out["joint_positions"][..., widx : widx + 1, :]
            sides.append(centered @ out["joint_rotations"][..., widx, :, :])
        return torch.stack(sides, dim=-3)  # [B, T, 2, 5, 3]

    tips_p, tips_q = _local_tips(p), _local_tips(q)
    fingertip_mm = (tips_p - tips_q).norm(dim=-1).flatten(-2) * 1000.0  # [B, T, 10]

    # Torso-relative wrists (mm) and bimanual distance MAE (mm).
    wp = p["joint_positions"][..., WRISTS_SMPLX, :] - p["joint_positions"][..., SPINE3_SMPLX : SPINE3_SMPLX + 1, :]
    wq = q["joint_positions"][..., WRISTS_SMPLX, :] - q["joint_positions"][..., SPINE3_SMPLX : SPINE3_SMPLX + 1, :]
    wrist_mm = (wp - wq).norm(dim=-1) * 1000.0  # [B, T, 2]
    bimanual_mm = (
        (wp[..., 0, :] - wp[..., 1, :]).norm(dim=-1)
        - (wq[..., 0, :] - wq[..., 1, :]).norm(dim=-1)
    ).abs() * 1000.0  # [B, T]

    # Native-timestamp physical joint velocity L1 (m/s).
    pos_p = p["joint_positions"][..., 12:55, :] - p["joint_positions"][..., SPINE3_SMPLX : SPINE3_SMPLX + 1, :]
    pos_q = q["joint_positions"][..., 12:55, :] - q["joint_positions"][..., SPINE3_SMPLX : SPINE3_SMPLX + 1, :]
    dt = torch.full((b, max(1, t_max - 1)), 1.0 / 25.0, device=device, dtype=torch.float32)
    dt_valid = valid[:, 1:] & valid[:, :-1] if t_max > 1 else torch.zeros((b, 1), dtype=torch.bool, device=device)
    if meta is not None and t_max > 1:
        for i in range(b):
            m = meta[i] if i < len(meta) else None
            if m and "source_indices" in m and len(m["source_indices"]) >= int(lengths[i].item()):
                L = int(lengths[i].item())
                if L > 1:
                    src = np.asarray(m["source_indices"][:L], dtype=np.float64)
                    sfps = max(float(m.get("source_fps", 25.0)), 1e-6)
                    step_dt = np.diff(src) / sfps
                    dt[i, : L - 1] = torch.from_numpy(step_dt.astype(np.float32)).to(device)
                    dt_valid[i, : L - 1] &= torch.from_numpy(step_dt > 0).to(device)

    if t_max > 1:
        vel_ms = (pos_p - pos_q).diff(dim=1).abs().mean(dim=-1).mean(dim=-1) / dt.clamp_min(1e-4)  # [B, T-1]
    else:
        vel_ms = torch.zeros((b, 1), device=device)

    out_np: dict[str, np.ndarray] = {}
    for name, err, mask in (
        ("fingertip_mm", fingertip_mm.mean(dim=-1), valid),
        ("wrist_mm", wrist_mm.mean(dim=-1), valid),
        ("finger_rad", finger_rad.mean(dim=-1), valid),
        ("velocity_ms", vel_ms, dt_valid),
        ("bimanual_mm", bimanual_mm, valid),
    ):
        denom = mask.float().sum(dim=1).clamp_min(1.0)
        out_np[name] = ((err * mask.float()).sum(dim=1) / denom).cpu().numpy()
    return out_np


@torch.no_grad()
def evaluate_ridge_probe(
    encoder: FrameEncoder,
    feature_layers: int,
    train_split,
    dev_split,
    train_indices: list[int],
    dev_indices: list[int],
    stats_dir: str | Path,
    smplx_dir: str | Path,
    device: torch.device,
    *,
    ridge_lambda: float = 1e-3,
    lambda_grid: tuple[float, ...] | None = None,
    batch_size: int = 32,
    workers: int = 0,
    neutral_face: Tensor | None = None,
) -> dict[str, Any]:
    """Fit ridge on train_indices and evaluate physical metrics + same-position rank on dev_indices."""
    chosen_lambda = float(ridge_lambda)
    if lambda_grid and len(train_indices) >= 16:
        # Train-only heldout fold selection across lambda_grid (never touches dev!).
        split_at = max(4, int(0.8 * len(train_indices)))
        tr_sub, va_sub = train_indices[:split_at], train_indices[split_at:]
        best_mse, best_lam = float("inf"), chosen_lambda
        va_loader = make_loader(
            PoseDataset(train_split, crop=None, indices=va_sub),
            {"batch_size": batch_size, "microbatch": batch_size},
            workers, device, seed=0, shuffle=False,
        )
        for lam in lambda_grid:
            w = fit_ridge_frame(
                encoder, feature_layers, train_split, tr_sub, device,
                regularization=lam, batch_size=batch_size, workers=workers, neutral_face=neutral_face,
            )
            se, cnt = 0.0, 0
            for mbs in va_loader:
                for mb in mbs:
                    b = mb.to(device)
                    v = valid_frames(b.lengths, b.values.shape[1])
                    h = _extract_frame_h(encoder, b.values, b.lengths, feature_layers, neutral_face)
                    h1 = torch.cat([h, torch.ones_like(h[..., :1])], dim=-1)
                    pred = h1 @ w
                    se += float(((pred[v] - b.values[..., :MANUAL_DIM][v]).square()).sum().item())
                    cnt += int(v.sum().item()) * MANUAL_DIM
            mse = se / max(1, cnt)
            if mse < best_mse:
                best_mse, best_lam = mse, float(lam)
        chosen_lambda = best_lam

    weight = fit_ridge_frame(
        encoder, feature_layers, train_split, train_indices, device,
        regularization=chosen_lambda, batch_size=batch_size, workers=workers, neutral_face=neutral_face,
    )
    mean, std = load_stats(stats_dir)
    soke_mean = torch.from_numpy(mean).to(device)
    soke_std = torch.from_numpy(std).to(device)
    skel_fk = SkeletonFK(smplx_dir, stats_dir).to(device).eval()

    dev_loader = make_loader(
        PoseDataset(dev_split, crop=None, indices=dev_indices),
        {"batch_size": batch_size, "microbatch": batch_size},
        workers, device, seed=0, shuffle=False,
    )
    pos_stats = SamePositionStats(encoder.width, n_times=400, device=device)
    clips: dict[str, dict[str, float]] = {}

    for mbs in dev_loader:
        for mb in mbs:
            b = mb.to(device)
            valid = valid_frames(b.lengths, b.values.shape[1])
            h = _extract_frame_h(encoder, b.values, b.lengths, feature_layers, neutral_face)
            pos_stats.add(h, valid)
            h1 = torch.cat([h, torch.ones_like(h[..., :1])], dim=-1)
            pred = h1 @ weight
            stats = physical_probe_metrics(
                pred, b.values[..., :MANUAL_DIM], b.lengths, b.meta, skel_fk, soke_mean, soke_std
            )
            for i in range(len(b.lengths)):
                key = (b.meta[i]["clip_key"] if b.meta and i < len(b.meta) else f"dev_{len(clips)}")
                clips[key] = {k: float(v[i]) for k, v in stats.items()}

    means = {k: float(np.mean([row[k] for row in clips.values()])) for k in PROBE_WEIGHTS}
    return {
        "lambda": chosen_lambda,
        "metrics": means,
        "positions": pos_stats.report(),
        "clips": clips,
    }


@torch.no_grad()
def evaluate_ridge_probe_joint_time(
    encoder: JointTimeEncoder,
    standardizer: Standardizer,
    train_split,
    dev_split,
    train_indices: list[int],
    dev_indices: list[int],
    stats_dir: str | Path,
    smplx_dir: str | Path,
    device: torch.device,
    *,
    ridge_lambda: float = 1e-3,
    batch_size: int = 16,
    workers: int = 0,
) -> dict[str, Any]:
    """Streaming FP64 per-joint ridge probe for R2 JointTimeEncoder ([B,K,40,D] -> [B,K,40,p*6])."""
    mean, std = load_stats(stats_dir)
    soke_mean = torch.from_numpy(mean).to(device)
    soke_std = torch.from_numpy(std).to(device)
    skel_fk = SkeletonFK(smplx_dir, stats_dir).to(device).eval()
    hand_mean = skel_fk.hand_mean[:N_MANUAL_GROUPS].to(device)
    patch = encoder.patch
    d_in = encoder.width + 1

    def _rot6d_norm(poses: Tensor) -> Tensor:
        raw = poses.float() * (soke_std + 1e-10) + soke_mean
        aa = raw[..., :MANUAL_DIM].reshape(raw.shape[0], raw.shape[1], N_MANUAL_GROUPS, 3)
        aa = aa + hand_mean.view(1, 1, N_MANUAL_GROUPS, 3)
        return standardizer(so3.matrix_to_6d(so3.aa_to_matrix(aa)))

    gram = torch.zeros((N_MANUAL_GROUPS, patch, d_in, d_in), device=device, dtype=torch.float64)
    xy = torch.zeros((N_MANUAL_GROUPS, patch, d_in, 6), device=device, dtype=torch.float64)
    tr_loader = make_loader(
        PoseDataset(train_split, crop=None, indices=train_indices),
        {"batch_size": batch_size, "microbatch": batch_size},
        workers, device, seed=0, shuffle=False,
    )
    encoder.eval()
    for mbs in tr_loader:
        for mb in mbs:
            b = mb.to(device)
            r6 = _rot6d_norm(b.values)
            valid = valid_frames(b.lengths, r6.shape[1])
            h = encoder.clean_features(r6, b.lengths)  # [B, K, 40, D]
            h1 = torch.cat([h, torch.ones_like(h[..., :1])], dim=-1).double()
            r6_p = pad_to_patch(r6, patch, 0.0).unflatten(1, (-1, patch)).transpose(2, 3).double()
            v_p = pad_to_patch(valid, patch, False).unflatten(1, (-1, patch))  # [B, K, p]
            for p_idx in range(patch):
                mask_p = v_p[..., p_idx]  # [B, K]
                hp = h1[mask_p]  # [N, 40, D+1]
                yp = r6_p[:, :, :, p_idx, :][mask_p]  # [N, 40, 6]
                if len(hp) == 0:
                    continue
                hp_j = hp.transpose(0, 1)  # [40, N, D+1]
                yp_j = yp.transpose(0, 1)  # [40, N, 6]
                gram[:, p_idx] += hp_j.transpose(-1, -2) @ hp_j
                xy[:, p_idx] += hp_j.transpose(-1, -2) @ yp_j

    counts = gram[..., -1, -1].clamp_min(1.0)
    mean_g = gram[..., :-1, -1] / counts[..., None]
    var_g = (gram[..., :-1, :-1].diagonal(dim1=-2, dim2=-1) / counts[..., None] - mean_g.square()).clamp_min(1e-5)
    gram[..., :-1, :-1].diagonal(dim1=-2, dim2=-1).add_(float(ridge_lambda) * counts[..., None] * var_g)
    weight = torch.linalg.solve(gram, xy).float()  # [40, p, D+1, 6]

    dev_loader = make_loader(
        PoseDataset(dev_split, crop=None, indices=dev_indices),
        {"batch_size": batch_size, "microbatch": batch_size},
        workers, device, seed=0, shuffle=False,
    )
    pos_stats = SamePositionStats(encoder.width, n_times=200, device=device)
    clips: dict[str, dict[str, float]] = {}
    for mbs in dev_loader:
        for mb in mbs:
            b = mb.to(device)
            r6 = _rot6d_norm(b.values)
            h = encoder.clean_features(r6, b.lengths)
            v_k = pad_to_patch(valid_frames(b.lengths, r6.shape[1]), patch, False).unflatten(1, (-1, patch)).any(-1)
            pos_stats.add(h.mean(dim=2), v_k)
            h1 = torch.cat([h, torch.ones_like(h[..., :1])], dim=-1)
            pred_r6 = torch.einsum("bkjd,jpdf->bkjpf", h1, weight).transpose(2, 3).flatten(1, 2)
            pred_r6 = pred_r6[:, : r6.shape[1]]
            raw_r6 = standardizer.inverse(pred_r6)
            pred_aa = so3.matrix_to_aa(so3.rotation_6d_to_matrix(raw_r6)) - hand_mean.view(1, 1, N_MANUAL_GROUPS, 3)
            pred_manual_norm = (pred_aa.flatten(-2) - soke_mean[:MANUAL_DIM]) / (soke_std[:MANUAL_DIM] + 1e-10)
            stats = physical_probe_metrics(
                pred_manual_norm, b.values[..., :MANUAL_DIM], b.lengths, b.meta, skel_fk, soke_mean, soke_std
            )
            for i in range(len(b.lengths)):
                key = b.meta[i]["clip_key"] if b.meta and i < len(b.meta) else f"dev_{len(clips)}"
                clips[key] = {k: float(v[i]) for k, v in stats.items()}

    means = {k: float(np.mean([row[k] for row in clips.values()])) for k in PROBE_WEIGHTS}
    return {
        "lambda": float(ridge_lambda),
        "metrics": means,
        "positions": pos_stats.report(),
        "clips": clips,
    }


@torch.no_grad()
def latent_spectrum_report(
    space: LatentSpace,
    train_latents: dict[int, Tensor],
    dev_latents: dict[int, Tensor],
    train_indices: list[int],
    dev_indices: list[int],
    device: torch.device,
    *,
    min_std: float = 0.01,
    noise_sigmas: tuple[float, ...] = (0.02, 0.05),
) -> dict[str, Any]:
    """Full latent spectrum, train/dev drift, and decoder noise sensitivity (05 §7.3)."""
    report: dict[str, Any] = {}
    stats_by_split: dict[str, tuple[Tensor, Tensor]] = {}

    for label, pool, idxs in (("train", train_latents, train_indices), ("dev", dev_latents, dev_indices)):
        x = torch.cat([pool[i] for i in idxs], dim=0).double()
        mean = x.mean(dim=0)
        centered = x - mean
        cov = (centered.T @ centered) / max(1, len(x))
        var = cov.diag().clamp_min(0.0)
        sd = var.sqrt()
        sd_safe = sd.clamp_min(1e-12)
        corr = cov / (sd_safe[:, None] * sd_safe[None, :])
        eig = torch.linalg.eigvalsh(cov).clamp_min(0.0)
        nonzero = eig[eig > eig.max() * 1e-9]
        report[label] = {
            "frames": int(len(x)),
            "effective_rank": effective_rank(cov),
            "effective_rank_standardized": effective_rank(corr),
            "std_min": float(sd.min().item()),
            "std_max": float(sd.max().item()),
            "dead_dims": int((sd < 1e-7).sum().item()),
            "std_floor_count": int((sd < min_std).sum().item()),
            "condition_nonzero": float((eig.max() / nonzero.min()).item()) if len(nonzero) else None,
        }
        stats_by_split[label] = (mean, sd)

    tr_m, tr_s = stats_by_split["train"]
    dv_m, dv_s = stats_by_split["dev"]
    report["train_dev_mean_drift_l2"] = float((tr_m - dv_m).norm().item())
    report["train_dev_std_ratio_mean"] = float((dv_s / tr_s.clamp_min(1e-6)).mean().item())

    # Decoder sensitivity to normalized latent noise (sigma = 0.02, 0.05).
    space.eval()
    sample_idxs = dev_indices[: min(32, len(dev_indices))]
    mean_d = space.latent_mean.to(device)
    std_d = space.latent_std.to(device)
    noise_sens: dict[str, float] = {}
    for sigma in noise_sigmas:
        rng = torch.Generator(device=device).manual_seed(17)
        diffs = []
        for idx in sample_idxs:
            z = dev_latents[idx].to(device).unsqueeze(0)  # [1, T, D]
            L = torch.tensor([z.shape[1]], device=device, dtype=torch.long)
            q = (z - mean_d) / std_d
            clean = space.decode_flow(q, L)[..., :MANUAL_DIM]
            noisy = space.decode_flow(q + sigma * torch.randn(q.shape, device=device, generator=rng), L)[..., :MANUAL_DIM]
            diffs.append(float((noisy - clean).square().mean().sqrt().item()))
        noise_sens[f"sigma_{sigma:.2f}_rmse"] = float(np.mean(diffs)) if diffs else 0.0
    report["decoder_noise_sensitivity"] = noise_sens
    return report
