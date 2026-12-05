"""Frozen rotation probes and covariance diagnostics for model selection on validation."""

import torch

from .encoder import patch_views
from .pose import DISTAL_JOINTS, MANUAL, PARTS


def covariance_rank(gram):
    eig = torch.linalg.eigvalsh(gram.double()).clamp_min(0)
    probability = eig / eig.sum().clamp_min(1e-20)
    entropy = -(probability * probability.clamp_min(1e-20).log()).sum()
    return {"effective_rank": float(entropy.exp()) if eig.sum() else 0.0,
            "rank_at_1e-6": int((eig > eig.max() * 1e-6).sum()),
            "trace": float(eig.sum())}


def clip_subset(clips, count):
    selected = []
    for corpus in sorted({c.corpus for c in clips}):
        members = [c for c in clips if c.corpus == corpus]
        indices = torch.linspace(0, len(members) - 1, min(len(members), count)).long()
        selected.extend(members[i] for i in indices)
    return selected


@torch.no_grad()
def linear_probe(trainer, encoder, source, train, val, limit):
    """Fit one ridge readout per joint/subframe on train and evaluate on val."""
    patch, width = encoder.patch, encoder.width
    gram = torch.zeros(len(MANUAL), patch, width + 1, width + 1,
                       device=trainer.device, dtype=torch.float64)
    cov = gram.new_zeros((len(MANUAL), patch, width + 1, 6))
    crop = min(96, max(trainer.hp["crop_lengths"]))

    def features(cpu):
        batch = cpu.to(trainer.device)
        x = trainer.normalized(batch)
        h = encoder(x, batch.available, batch.available, batch.valid).double()
        augmented = torch.cat((h, torch.ones_like(h[..., :1])), -1)
        observed = patch_views(batch.available, patch)
        y = x.unflatten(1, (-1, patch)).transpose(2, 3).double()
        return augmented, h, y, observed

    for cpu in source.sequential(clip_subset(train, limit), crop):
        h, _, y, a = features(cpu)
        gram += torch.einsum("btjd,btje,btjp->jpde", h, h, a.double())
        cov += torch.einsum("btjd,btjpc,btjp->jpdc", h, y, a.double())
    count = gram[..., -1, -1].clamp_min(1)
    regularizer = torch.eye(width + 1, device=gram.device, dtype=gram.dtype)
    regularizer[-1, -1] = 1e-6
    coef = torch.linalg.solve(gram + .01 * count[..., None, None] * regularizer, cov)
    stats = {}
    for corpus in sorted({c.corpus for c in val}):
        clipped = clip_subset([c for c in val if c.corpus == corpus], limit)
        baseline = (cov[..., -1, :] / count[..., None])
        error = gram.new_zeros(len(PARTS), 2)
        denominator = gram.new_zeros(len(PARTS))
        tip_error = gram.new_zeros(2)
        tip_count = gram.new_zeros(2)
        feature_gram = gram.new_zeros(width, width)
        positions = 0
        short_batches = []
        for cpu in source.sequential(clipped, crop):
            h, raw, y, a = features(cpu)
            pred = torch.einsum("btjd,jpdc->btjpc", h, coef)
            real = a.any(-1)
            short_batches.append((raw.cpu(), real.cpu()))
            for i, s in enumerate(PARTS):
                valid = a[:, :, s, :, None]
                error[i, 0] += ((pred[:, :, s] - y[:, :, s]).square() * valid).sum()
                error[i, 1] += ((baseline[s] - y[:, :, s]).square() * valid).sum()
                denominator[i] += 6 * valid.sum()
            # Use the same wrist-local fingertips as the geometry loss, with Euclidean error.
            available = a.transpose(2, 3).flatten(1, 2).flatten(0, 1)
            index = available.any(-1)
            if not index.any():
                continue
            projected = []
            for value in (pred, y):
                frames = value.transpose(2, 3).flatten(1, 2).flatten(0, 1)[index]
                matrices = trainer.geometry.matrices(trainer.pose_stats.inverse(frames))
                projected.append(torch.cat([trainer.geometry.local_fingertips(
                    trainer.geometry.points(chunk)) for chunk in matrices.split(128)]))
            valid_tips = trainer.geometry.joint_confidence(available[index].float())[
                :, DISTAL_JOINTS]
            tip_error += ((projected[0] - projected[1]).norm(dim=-1) * valid_tips).sum((0, 2))
            tip_count += valid_tips.sum((0, 2))
        # Center each feature at the same joint/time over the full validation subset.
        samples = len(clipped)
        k = max(h.shape[1] for h, _ in short_batches)
        position_total = torch.zeros(k, len(MANUAL), width, dtype=torch.float64)
        position_count = torch.zeros(k, len(MANUAL), 1, dtype=torch.float64)
        for h, visible in short_batches:
            k_batch = h.shape[1]
            position_total[:k_batch] += (h * visible[..., None]).sum(0)
            position_count[:k_batch] += visible.sum(0)[..., None]
        position_mean = position_total / position_count.clamp_min(1)
        for h, visible in short_batches:
            k_batch = h.shape[1]
            keep = visible & (position_count[:k_batch, :, 0] >= 2)
            centered = (h - position_mean[:k_batch])[keep].to(gram.device)
            feature_gram += centered.T @ centered
            positions += len(centered)
        ratios = (error / denominator[:, None].clamp_min(1)).cpu().tolist()
        stats[corpus] = {
            "clips": samples,
            "rotation_mse": {p: r[0] for p, r in zip(("body", "left", "right"), ratios)},
            "mean_baseline_mse": {p: r[1] for p, r in zip(("body", "left", "right"), ratios)},
            "wrist_local_fingertip_mpjpe_m": dict(zip(
                ("left", "right"), (tip_error / tip_count.clamp_min(1)).tolist())),
            "same_position_covariance": covariance_rank(feature_gram / max(1, positions)),
        }
    return stats



@torch.no_grad()
def latent_spectrum(trainer, source, clips, limit):
    """Measure raw and channel-standardized covariance on the same train clips."""
    groups = ("body", "left", "right", "concatenated")
    buffer = {name: [[], []] for name in groups}
    for cpu in source.sequential(clip_subset(clips, limit)):
        batch = cpu.to(trainer.device)
        z, valid = trainer.codec.encode(trainer.normalized(batch), batch.available, batch.valid)
        normalized = trainer.codec.stats(z)
        for kind, value in enumerate((z, normalized)):
            for i, part in enumerate(groups[:-1]):
                buffer[part][kind].append(value[:, :, i][valid[:, :, i]].float().cpu())
            buffer["concatenated"][kind].append(value.flatten(-2)[valid.all(-1)].float().cpu())
    result = {}
    for group, samples in buffer.items():
        rows = {}
        for key, rows_list in zip(("raw", "standardized"), samples):
            points = torch.cat(rows_list).double()
            centered = points - points.mean(0)
            gram = centered.T @ centered / max(1, len(points) - 1)
            rows[key] = {"slots": len(points), **covariance_rank(gram)}
        result[group] = rows
    return result
