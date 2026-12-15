"""Transfer tracks of protocol 07 §10 and the §7.3 interventions, on Method C's own modules.

* Method A (§10.2, file 01 §7): ``MAECodec`` = trainable encoder + part compressor + decoder
  (same modules and widths as the Method C codec, no EMA, no skip), masked input, 20% clean
  examples.  ``mae_loss``: masked rows ``rot6(S) + .25 rot6(O)`` plus the shared geometry terms
  on all valid joints; clean rows the full codec loss.  The trained MAE codec then feeds the
  same latent flow pilot as Method C.  ``mae_group_gradient`` gives ``.2 g_clean + .8 sum p g``.
* Method B (§10.1, file 02 §7.2): ``PoseCodec`` packs normalized rot6d into two-frame part
  tokens (body 120 padded to 180, hands 180) so the v2 latent flow, sampler and evaluator run in
  raw pose space; ``teacher_regularizer`` is the frozen-teacher feature loss on the projected
  clean estimate, gated at ``tau >= .5`` and ramped over the first 5k updates.  Gradients flow
  through the teacher *input*, never into teacher weights.
* §7.3 interventions: ``pcgrad`` (Yu et al. 2020, conflicting pairs projected in random order)
  and per-family loss reweighting, both on the per-family JEPA losses of an update.
* SSL_SLP R1 (§10.3) mask transfer helpers: patch masks to frame masks and the velocity
  dependency closure.  R1/R2 training itself lives in another method package.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from slp import geometry as so3

from ..codec import Compressor, Decoder
from ..encoder import patch_views
from ..pose import PARTS, Standardizer, part_mean
from ..v2_controlled_native25.masks import rng_for

BODY_DIM, HAND_DIM = 10 * 6, 15 * 6


# --------------------------------------------------------------------------- Method A (MAE)
class MAECodec(nn.Module):
    """E -> C -> D trained jointly on masked input; ``encode`` sees the clean clip."""

    def __init__(self, encoder, distances, latent_dim, compressor_heads, decoder):
        super().__init__()
        self.encoder = encoder
        self.compressor = Compressor(encoder.width, latent_dim, compressor_heads)
        self.decoder = Decoder(distances, encoder.patch, latent_dim, **decoder)
        self.stats = Standardizer((len(PARTS), latent_dim))

    def encode(self, x, available, valid, visible=None):
        visible = available if visible is None else visible
        h = self.encoder(x, available, visible, valid)
        observed = patch_views(available, self.encoder.patch).any(-1)
        z = self.compressor(h, observed)
        part_valid = torch.stack([observed[:, :, s].any(-1) for s in PARTS], -1)
        return z, part_valid

    def forward(self, x, available, valid, visible=None):
        z, mask = self.encode(x, available, valid, visible)
        return self.decoder(z, valid, mask)


def rot6_term(pred, ref, mask, confidence, stats):
    """The geometry loss's ``rot6`` term restricted to ``mask`` (same reduction)."""
    raw = F.smooth_l1_loss(pred.float(), ref.float(), reduction="none")
    raw = (raw * stats.varying).sum(-1) / stats.varying.sum(-1).clamp_min(1)
    aq = confidence.float() * mask
    return part_mean([raw[..., p] for p in PARTS], [aq[..., p] for p in PARTS])


def clean_rows(seed, items, probability):
    """Deterministic per-example clean-branch draw, independent of the mask family stream."""
    return torch.tensor([rng_for(seed, item["draw"], item["v2_key"], item["crop_offset"],
                                 "mae-clean").random() < probability for item in items])


def mae_loss(trainer, pose, x, batch, visible, clean, frame_dt):
    """Sample-weighted mix of the masked-row and clean-row reconstruction objectives."""
    geometry, hp = trainer.geometry, trainer.hp

    def full(rows):
        idx = torch.nonzero(rows).flatten()
        return geometry.loss(pose[idx], x[idx], batch.available[idx], batch.confidence[idx],
                             trainer.pose_stats, hp["fps"], hp["loss"],
                             chunk=hp.get("geometry_chunk", 1024), frame_dt=frame_dt[idx]), idx

    total, parts, n = 0., {}, len(clean)
    clean = clean.to(pose.device)
    if clean.any():
        (loss, p), _ = full(clean)
        total = total + loss * clean.sum() / n
        parts["clean_rot6"] = p["rot6"].detach()
    if (~clean).any():
        (loss, p), idx = full(~clean)
        hidden = batch.available[idx] & ~visible[idx]
        seen = batch.available[idx] & visible[idx]
        rot = (rot6_term(pose[idx], x[idx], hidden, batch.confidence[idx], trainer.pose_stats)
               + .25 * rot6_term(pose[idx], x[idx], seen, batch.confidence[idx],
                                 trainer.pose_stats))
        total = total + (loss - p["rot6"] + rot) * (~clean).sum() / n
        parts["masked_rot6_target"] = rot.detach()
    return total, parts


def mae_group_gradient(K, p, clean=.2):
    """Expected-gradient weights with a clean branch: ``q = [clean, (1-clean) p]`` (§10.2).

    ``K`` is the Gram over ``(clean, family_1, ..., family_N)``; returns the full weight vector
    to use with ``affinity.group_gradient``.
    """
    import numpy as np

    p = np.asarray(p, dtype=float)
    return np.r_[clean, (1 - clean) * p / p.sum()]


# --------------------------------------------------------------------------- Method B (pose FM)
def pack(x, patch):
    """``[B, T, 40, 6]`` -> ``[B, ceil(T/patch), 3, 180]`` part tokens (time zero-padded)."""
    x = F.pad(x, (0, 0, 0, 0, 0, -x.shape[1] % patch))
    patches = x.unflatten(1, (x.shape[1] // patch, patch))     # B K p J C
    out = []
    for s in PARTS:
        part = patches[:, :, :, s].permute(0, 1, 3, 2, 4).flatten(2)  # B K (J p C)
        out.append(F.pad(part, (0, HAND_DIM * patch - part.shape[-1])))
    return torch.stack(out, 2)


def unpack(z, patch):
    """Inverse of ``pack`` -> ``[B, K*patch, 40, 6]``."""
    b, k = z.shape[:2]
    parts = []
    for i, s in enumerate(PARTS):
        joints = s.stop - s.start
        part = z[:, :, i, :joints * patch * 6].unflatten(-1, (joints, patch, 6))
        parts.append(part.permute(0, 1, 3, 2, 4))                 # B K p J C
    return torch.cat(parts, 3).flatten(1, 2)


class PoseUnpack(nn.Module):
    def __init__(self, patch):
        super().__init__()
        self.patch = patch

    def forward(self, z, frame_valid, part_valid=None):
        return unpack(z, self.patch)[:, :frame_valid.shape[1]].masked_fill(
            ~frame_valid[..., None, None], 0)


class PoseCodec(nn.Module):
    """Parameter-free 'codec' so the v2 flow/sampler/evaluator operate on raw normalized pose."""

    def __init__(self, patch):
        super().__init__()
        self.patch = patch
        self.decoder = PoseUnpack(patch)
        self.stats = Standardizer((len(PARTS), HAND_DIM * patch))

    def encode(self, x, available, valid):
        z = pack(x.masked_fill(~available[..., None], 0), self.patch)
        observed = patch_views(available, self.patch).any(-1)
        part_valid = torch.stack([observed[:, :, s].any(-1) for s in PARTS], -1)
        return z, part_valid

    def forward(self, x, available, valid):
        z, mask = self.encode(x, available, valid)
        return self.decoder(z, valid, mask)


def project_rot6d(x, pose_stats):
    """Denormalize, map to SO(3) (stable Gram-Schmidt), back to 6D, renormalize (FP32)."""
    with torch.autocast(x.device.type, enabled=False):
        rot = so3.rotation_6d_to_matrix(pose_stats.inverse(x.float()))
        return pose_stats(so3.matrix_to_6d(rot))


def joint_availability(part_valid, frames, patch):
    """Patch part validity ``[B, K, 3]`` and frame validity ``[B, T]`` -> ``[B, T, 40]``."""
    parts = part_valid.repeat_interleave(patch, 1)[:, :frames.shape[1]]
    joints = torch.cat([parts[..., i:i + 1].expand(-1, -1, s.stop - s.start)
                        for i, s in enumerate(PARTS)], -1)
    return joints & frames[..., None]


def teacher_regularizer(teacher, pose_stats, y_hat, y_clean, codec, tau, frames, part_valid, *,
                        gate=.5):
    """``mean SmoothL1(LN(E(project(x_hat))), sg(LN(E(x))))``, zero for samples with tau < gate.

    ``y_clean`` is the physical (unstandardized) packed pose; the teacher sees the same joint
    availability for both branches, and its weights are frozen by the caller.
    """
    patch = codec.patch
    t = frames.shape[1]
    available = joint_availability(part_valid, frames, patch)
    x_hat = project_rot6d(unpack(codec.stats.inverse(y_hat), patch)[:, :t], pose_stats)
    x_hat = x_hat.masked_fill(~available[..., None], 0)
    with torch.no_grad():
        x = unpack(y_clean, patch)[:, :t]
        target = teacher(x, available, available, frames).float()
        target = F.layer_norm(target, (target.shape[-1],), eps=1e-6)
    pred = teacher(x_hat, available, available, frames).float()
    pred = F.layer_norm(pred, (pred.shape[-1],), eps=1e-6)
    error = F.smooth_l1_loss(pred, target, reduction="none").mean(-1)  # B K J
    tokens = patch_views(available, patch).any(-1).float()
    per_part = [(error[..., s] * tokens[..., s]).sum((1, 2)) / tokens[..., s].sum((1, 2)).clamp_min(1)
                for s in PARTS]
    per_sample = torch.stack(per_part, -1).mean(-1)
    eligible = (tau >= gate).float()
    return (per_sample * eligible).mean(), {"teacher_rep": per_sample.detach().mean(),
                                            "teacher_eligible": eligible.mean()}


def ramp(step, updates):
    return min(1.0, step / updates) if updates else 1.0


# --------------------------------------------------------------------------- interventions
def pcgrad(grads, generator):
    """PCGrad (Yu et al. 2020, Alg. 1): sum of projected task gradients.

    As in the reference code, each task's running projection ``g_i`` is compared with the
    *original* gradients ``g_j`` in a fresh random order per task, and projected off ``g_j``
    only when ``g_i . g_j < 0``; ``j == i`` is a no-op.  Projected gradients are summed (paper
    and official TF code), so with no conflict the result is the plain gradient.
    """
    projected = []
    for i, g in enumerate(grads):
        g = g.clone()
        for j in torch.randperm(len(grads), generator=generator).tolist():
            if j == i:
                continue
            other = grads[j]
            dot = torch.dot(g, other)
            if dot < 0:
                g = g - dot / other.dot(other).clamp_min(1e-20) * other
        projected.append(g)
    return torch.stack(projected).sum(0)


def surrogate(loss, params, combined):
    """Scalar whose value is ``loss`` and whose gradient w.r.t. ``params`` is ``combined``."""
    offset, value = 0, loss.detach()
    for p in params:
        n = p.numel()
        g = combined[offset:offset + n].view_as(p).to(p.dtype)
        value = value + (p * g).sum() - (p.detach() * g).sum()
        offset += n
    return value


# --------------------------------------------------------------------------- R1 helpers
def frame_mask(hidden_patches, patch, frames):
    """Patch-level ``[K, J]`` hidden mask -> frame-level ``[T, J]`` (crop to ``frames``)."""
    return hidden_patches.repeat_interleave(patch, 0)[:frames]


def velocity_closure(hidden_frames, valid_frames):
    """Velocity channels to hide when pose+velocity inputs are used (§10.3).

    ``v_t = x_t - x_{t-1}`` is hidden when x_t or x_{t-1} is hidden or invalid; hiding x_t also
    hides ``v_{t+1}``, which this rule covers as the previous-frame condition of t+1.
    """
    bad = hidden_frames | ~valid_frames[..., None]
    out = bad.clone()
    out[1:] |= bad[:-1]
    # v_0 has no previous frame and is constant in the R1 input; it follows x_0 (as in R1).
    return out


def cka(a, b):
    """Linear CKA of two feature matrices ``[N, D]`` (centered across samples)."""
    a = a.double() - a.double().mean(0)
    b = b.double() - b.double().mean(0)
    cross = (a.T @ b).square().sum()
    norm = (a.T @ a).square().sum().sqrt() * (b.T @ b).square().sum().sqrt()
    return float(cross / norm) if norm > 0 else math.nan
