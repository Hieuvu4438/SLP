"""Frozen teacher diagnostics. Targets are measured on the native physical timebase."""

import numpy as np
import torch

from ..encoder import patch_views
from ..pose import PARTS, WRISTS
from .optimize import frame_intervals

PROBE_WEIGHTS = dict(fingertip_mm=.40, wrist_mm=.25, finger_rad=.15,
                     velocity_ms=.10, bimanual_mm=.10)


def effective_rank(gram):
    eigen = torch.linalg.eigvalsh(gram.double()).clamp_min(0)
    p = eigen / eigen.sum().clamp_min(1e-30)
    if not torch.any(p > 0):
        return 0.
    return float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))


@torch.no_grad()
def features(trainer, teacher, batch):
    x = trainer.normalized(batch)
    with trainer.autocast():
        h = teacher(x, batch.available, batch.available, batch.valid)
    return h.float(), x


def patch_targets(x, patch):
    return x.unflatten(1, (-1, patch)).transpose(2, 3).flatten(-2)


@torch.no_grad()
def fit_ridge(trainer, teacher, source, train, regularization):
    """Per-joint normalized ridge projection with separate weight for each observed subframe."""
    if regularization <= 0 or any(c.split != "train" for c in train):
        raise ValueError("Ridge needs positive regularization and train-only features")
    patch = teacher.patch
    n_features = teacher.width + 1
    device = trainer.device
    gram = torch.zeros((40, patch, n_features, n_features), device=device, dtype=torch.float64)
    xy = gram.new_zeros((40, patch, n_features, 6))
    for cpu in source.sequential(train):
        batch = cpu.to(device)
        h, x = features(trainer, teacher, batch)
        h = torch.cat((h, torch.ones_like(h[..., :1])), -1).double()
        y = patch_targets(x, patch).unflatten(-1, (patch, 6)).double()
        w = patch_views(batch.available, patch)
        h = h.flatten(0, 1).transpose(0, 1)
        w = w.flatten(0, 1).permute(1, 2, 0)
        y = y.flatten(0, 1).permute(1, 2, 0, 3)
        weighted = h[:, None] * w[..., None]
        gram += weighted.transpose(-1, -2) @ h[:, None]
        xy += weighted.transpose(-1, -2) @ y
    counts = gram[..., -1, -1].clone()
    if not (counts > 0).all():
        raise ValueError("Ridge support lacks a joint/subframe")
    mean = gram[..., :-1, -1] / counts[..., None]
    var = (gram[..., :-1, :-1].diagonal(dim1=-2, dim2=-1)
           / counts[..., None] - mean.square()).clamp_min(1e-5)
    # Equivalent to standardizing each input feature; the intercept is unpenalized.
    gram[..., :-1, :-1].diagonal(dim1=-2, dim2=-1).add_(
        regularization * counts[..., None] * var)
    return torch.linalg.solve(gram, xy).float()


@torch.no_grad()
def physical_metrics(trainer, cpu, pred, x, available):
    geometry = trainer.geometry
    pred, x = [geometry.matrices(trainer.pose_stats.inverse(p)) for p in (pred, x)]
    def points(r):
        rows = [geometry.points(chunk) for chunk in r.flatten(0, 1).split(128)]
        return {key: torch.cat([row[key] for row in rows]).unflatten(0, r.shape[:2])
                for key in ("joint_positions", "joint_rotations", "lhand", "rhand")}
    p, q = points(pred), points(x)
    wrist = [z["joint_positions"][..., WRISTS, :] - z["joint_positions"][..., 9:10, :]
             for z in (p, q)]
    dq = pred[..., 10:, :, :].transpose(-1, -2) @ x[..., 10:, :, :]
    skew = dq - dq.transpose(-1, -2)
    rad = torch.atan2(skew[..., (2, 0, 1), (1, 2, 0)].norm(dim=-1) / 2,
                      (dq.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2)
    tips = [geometry.local_fingertips(out) for out in (p, q)]
    distance = [torch.linalg.vector_norm(w[..., 0, :] - w[..., 1, :], dim=-1) for w in wrist]
    pos = [out["joint_positions"][..., 12:55, :] - out["joint_positions"][..., 9:10, :]
           for out in (p, q)]
    js = geometry.joint_confidence(available.float())
    dw = (wrist[0] - wrist[1]).norm(dim=-1) * 1000
    tip = (tips[0] - tips[1]).norm(dim=-1).flatten(-2) * 1000
    tip_ids = [39, 27, 30, 36, 33, 54, 42, 45, 51, 48]
    dt = frame_intervals(cpu, pred.device)
    vel = (pos[0] - pos[1]).diff(dim=1).abs().mean(-1) / dt.clamp_min(1e-4)[..., None]
    vw = torch.minimum(js[:, 1:, 12:55], js[:, :-1, 12:55]) * (dt > 0)[..., None]
    values = {}
    for name, error, weights in (
        ("fingertip_mm", tip, js[..., tip_ids]),
        ("wrist_mm", dw, js[..., WRISTS]),
        ("finger_rad", rad, available[..., 10:]),
        ("velocity_ms", vel, vw),
        ("bimanual_mm", (distance[0] - distance[1]).abs() * 1000, js[..., WRISTS].amin(-1)),
    ):
        dims = tuple(range(1, error.ndim))
        denom = weights.sum(dims)
        if (denom == 0).any():
            raise ValueError(f"Missing probe support for {name}")
        values[name] = ((error * weights).sum(dims) / denom).cpu().numpy()
    return values


class PositionStats:
    """FP64 covariance after centering every clip-independent joint/time coordinate."""

    def __init__(self, width, n_times, device):
        self.total = torch.zeros((n_times, 40, width), device=device, dtype=torch.float64)
        self.count = self.total.new_zeros((n_times, 40, 1))
        self.gram = self.total.new_zeros((3, width, width))

    def add(self, h, keep):
        k = min(h.shape[1], len(self.total))
        h = h[:, :k].double().masked_fill(~keep[:, :k, :, None], 0)
        self.count[:k] += keep[:, :k].sum(0)[..., None]
        self.total[:k] += h.sum(0)
        for i, part in enumerate(PARTS):
            x = h[:, :, part].flatten(0, 2)
            self.gram[i] += x.T @ x

    def report(self):
        out = {}
        for name, part, gram in zip(("body", "left", "right"), PARTS, self.gram, strict=True):
            raw_count = self.count[:, part].flatten(0, 1)
            safe_count = raw_count.clamp_min(1)
            norm = self.total[:, part].flatten(0, 1) / safe_count.sqrt()
            gram = (gram - norm.T @ norm) / raw_count.sum().clamp_min(1)
            diag = gram.diag().clamp_min(0)
            sig = diag.sqrt().clamp_min(1e-12)
            out[name] = dict(effective_rank=effective_rank(gram), variance=float(diag.mean()),
                             standardized_effective_rank=effective_rank(gram / sig / sig[:, None]))
        return out


@torch.no_grad()
def ridge_report(trainer, teacher, source, train, dev, *, ridge=.001):
    teacher.eval()
    coefficient = fit_ridge(trainer, teacher, source, train, ridge)
    max_patches = max(24, (trainer.hp["max_frames"] + teacher.patch - 1) // teacher.patch)
    ranks = PositionStats(teacher.width, max_patches, trainer.device)
    rows = {}
    for cpu in source.sequential(dev):
        batch = cpu.to(trainer.device)
        h, x = features(trainer, teacher, batch)
        h1 = torch.cat((h, torch.ones_like(h[..., :1])), -1)
        decoded = torch.einsum("bkjd,jpdf->bkjpf", h1, coefficient).transpose(2, 3).flatten(1, 2)
        stats = physical_metrics(trainer, cpu, decoded, x, batch.available)
        ranks.add(h, patch_views(batch.available, teacher.patch).any(-1))
        for i, item in enumerate(cpu.items):
            rows[item["v2_key"]] = {k: float(value[i]) for k, value in stats.items()}
    means = {k: float(np.mean([r[k] for r in rows.values()])) for k in PROBE_WEIGHTS}
    return {"metrics": means, "positions": ranks.report(), "clips": rows}


@torch.no_grad()
def latent_report(codec, latents, train, dev):
    """Train and dev latent spectra on frozen physical values, before standardization."""
    result = {}
    names = ("body", "left", "right")
    for name, clips in (("train", train), ("dev", dev)):
        rows = [latents[c.key] for c in clips]
        parts = {}
        for i, label in enumerate(names):
            x = torch.cat([z[:, i][m[:, i]] for z, m in rows]).double()
            if not len(x):
                raise ValueError(f"Missing latent support for {name}/{label}")
            centered = x - x.mean(0)
            variance = centered.square().mean(0)
            gram = centered.T @ centered / len(x)
            sd = variance.sqrt()
            normalized = sd.clamp_min(1e-12)
            eig = torch.linalg.eigvalsh(gram).clamp_min(0)
            nonzero = eig[eig > eig.max() * 1e-9]
            parts[label] = {"tokens": len(x), "effective_rank": effective_rank(gram),
                            "effective_rank_standardized": effective_rank(gram / normalized /
                                                                          normalized[:, None]),
                            "mean_coordinates": x.mean(0).tolist(), "std_min": float(sd.min()),
                            "std_max": float(sd.max()), "dead_dims": int((sd < 1e-7).sum()),
                            "std_floor_count": int((sd < .01).sum()), "eigenvalues": eig.tolist(),
                            "condition_nonzero": float(eig.max() / nonzero.min()) if len(nonzero) else None}
        # Report cross-part covariance only where all three part tokens were observed.
        joint = torch.cat([z[m.all(-1)].flatten(1) for z, m in rows]).double()
        centered = joint - joint.mean(0)
        gram = centered.T @ centered / max(len(joint), 1)
        result[name] = {"parts": parts, "joint_effective_rank": effective_rank(gram)}
    result["stats_floor"] = .01
    result["train_calibration_min_sd"] = float(codec.stats.std.min())
    return result
