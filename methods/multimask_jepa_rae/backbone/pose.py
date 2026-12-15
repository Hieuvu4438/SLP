"""Manual SO(3) adapter and geometry losses for the installed SOKE release."""

import torch
from torch import nn
from torch.nn import functional as F

from slp import geometry as so3
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, _LHAND, _RHAND
from slp.skeleton_fk import FEAT_TO_SMPLX, SkeletonFK

MANUAL = tuple(FEAT_TO_SMPLX[:-1])
PARTS = (slice(0, 10), slice(10, 25), slice(25, 40))
PART_IDS = [p for p, slots in enumerate(PARTS) for _ in range(slots.start, slots.stop)]
WRISTS = (20, 21)
TIPS = (4, 8, 12, 16, 20)  # SOKE hand regressor order: thumb through pinky
DISTAL_JOINTS = ((39, 27, 30, 36, 33), (54, 42, 45, 51, 48))


def resample_features(raw, hand_mean, source_fps, fps):
    """Resample physical rotations on a uniform time grid without filling missing joints."""
    manual = raw[:, :120].reshape(-1, len(MANUAL), 3)
    available = manual.isfinite().all(-1)
    q = so3.aa_to_quat(torch.where(available[..., None], manual + hand_mean, 0.0))
    times = torch.arange(int((len(q) - 1) * fps / source_fps + 1e-8) + 1,
                         dtype=torch.float64) * (source_fps / fps)
    nearest = times.round()
    exact = (times - nearest).abs() < 1e-8
    lo = torch.where(exact, nearest, times.floor()).long().clamp_max(len(q) - 1)
    hi = torch.where(exact, lo, lo + 1).clamp_max(len(q) - 1)
    alpha = (times - lo).float()[:, None, None]
    a, b = q[lo], so3.align_sign(q[hi], q[lo])
    # Spherical interpolation, falling back to normalized LERP for near-identical endpoints.
    dot = (a * b).sum(-1, keepdim=True).clamp(0, 1)
    angle = dot.clamp_max(1 - 1e-7).acos()
    blended = (torch.sin((1 - alpha) * angle) * a + torch.sin(alpha * angle) * b)
    rotation = torch.where(dot > 0.9995, a.lerp(b, alpha), blended / angle.sin())
    valid = available[lo] & available[hi]
    return so3.matrix_to_6d(so3.quat_to_matrix(rotation)).masked_fill(~valid[..., None], 0), valid


def export_soke(rot6, hand_mean, mean=None, std=None):
    aa = so3.matrix_to_aa(so3.rotation_6d_to_matrix(rot6.float())) - hand_mean
    raw = F.pad(aa.flatten(-2), (0, 13))
    return raw if mean is None else (raw - mean) / (std + 1e-10)


def _hand_landmark_joint_ids():
    """Associate each mesh fingertip with the preceding distal joint in SOKE order."""
    result = []
    for reg in (_LHAND, _RHAND):
        joints = []
        for row in reg:
            joints.extend(row if isinstance(row, list) else [joints[-1]])
        result.append(joints)
    return result


def graph_distances(parents):
    paths = []
    for joint in MANUAL:
        path = {}
        while joint >= 0:
            path[joint] = len(path)
            joint = parents[joint]
        paths.append(path)
    return torch.tensor([[min(a[j] + b[j] for j in a.keys() & b.keys()) for b in paths]
                         for a in paths])


def weight_mean(error, weight, dims):
    denominator = weight.sum(dims)
    numerator = (error * weight).sum(dims)
    return numerator / denominator.clamp_min(1e-8), denominator > 0


def part_per_sample(errors, weights):
    """Each nonempty part has equal weight within its clip."""
    values, present = zip(*(weight_mean(x, w, tuple(range(1, w.ndim)))
                            for x, w in zip(errors, weights, strict=True)))
    return weight_mean(torch.stack(values, -1), torch.stack(present, -1), -1)


def part_mean(errors, weights):
    per_sample, active = part_per_sample(errors, weights)
    return weight_mean(per_sample, active, 0)[0]


class Standardizer(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("std", torch.ones(shape))
        self.register_buffer("varying", torch.ones(shape, dtype=torch.bool))

    def forward(self, value):
        return ((value - self.mean) / self.std).masked_fill(~self.varying, 0)

    def inverse(self, value):
        return value.masked_fill(~self.varying, 0) * self.std + self.mean

    @torch.no_grad()
    def fit(self, observations, floor=1e-3):
        total = torch.zeros_like(self.mean, dtype=torch.float64)
        squares = torch.zeros_like(total)
        count = torch.zeros_like(total[..., :1])
        for x, m in observations:
            x = x.double().masked_fill(~m[..., None], 0)
            axes = tuple(range(x.ndim - self.mean.ndim))
            total += x.sum(axes)
            squares += x.square().sum(axes)
            count += m[..., None].sum(axes)
        if not (count > 0).all():
            raise ValueError("Train statistics need observations in every joint or part")
        mean = total / count
        std = (squares / count - mean.square()).clamp_min(0).sqrt()
        self.mean.copy_(mean)
        self.std.copy_(std.clamp_min(floor))
        self.varying.copy_(std > 1e-7)


class ManualGeometry(nn.Module):
    def __init__(self, model_dir, stats_dir):
        super().__init__()
        self.fk = SkeletonFK(model_dir, stats_dir).requires_grad_(False)
        self.register_buffer("distances", graph_distances(self.fk.parents))
        ancestors = torch.zeros(55, len(MANUAL), dtype=torch.bool)
        for j in range(55):
            parent = j
            while parent >= 0:
                if parent in MANUAL:
                    ancestors[j, MANUAL.index(parent)] = True
                parent = self.fk.parents[parent]
        self.register_buffer("ancestors", ancestors)

    def matrices(self, x):
        return so3.rotation_6d_to_matrix(x.float())

    def points(self, rotations):
        jaw = torch.eye(3, device=rotations.device).expand(*rotations.shape[:-3], 1, 3, 3)
        return self.fk(torch.cat((rotations, jaw), -3), return_transforms=True)

    def joint_confidence(self, weight):
        return torch.where(self.ancestors, weight[..., None, :], 1.0).amin(-1)

    def local_fingertips(self, points):
        offsets = []
        for key, wrist in zip(("lhand", "rhand"), WRISTS):
            centered = points[key][..., TIPS, :] - points["joint_positions"][..., wrist:wrist+1, :]
            offsets.append(centered @ points["joint_rotations"][..., wrist, :, :])
        return torch.stack(offsets, -3)

    def wrist_tracks(self, rotations):
        """Skeleton-only FK for motion-event extraction, without mesh skinning."""
        all_rotations = torch.eye(3, device=rotations.device).expand(*rotations.shape[:-3], 22, 3, 3)
        all_rotations = all_rotations.clone()
        all_rotations[..., 12:22, :, :] = rotations[..., :10, :, :]
        rest = self.fk.J_base
        orient, pos = [all_rotations[..., 0, :, :]], [rest[0].expand(*rotations.shape[:-3], 3)]
        for j in range(1, 22):
            p = self.fk.parents[j]
            orient.append(orient[p] @ all_rotations[..., j, :, :])
            pos.append(pos[p] + (orient[p] @ (rest[j] - rest[p])))
        return torch.stack([pos[j] - pos[9] for j in WRISTS], -2)

    def loss(self, pred, ref, available, confidence, stats, fps, weights, chunk=128,
             *, frame_dt=None):
        with torch.autocast(device_type=pred.device.type, enabled=False):
            return self._loss(pred.float(), ref.float(), available, confidence.float(),
                              stats, fps, weights, chunk, frame_dt)

    def _loss(self, pred, ref, available, confidence, stats, fps, weights, chunk, frame_dt=None):
        aq = confidence * available
        raw = F.smooth_l1_loss(pred, ref, reduction="none")
        raw = (raw * stats.varying).sum(-1) / stats.varying.sum(-1).clamp_min(1)
        rot_pred = self.matrices(stats.inverse(pred))
        rot_ref = self.matrices(stats.inverse(ref))
        rel = rot_pred.transpose(-1, -2) @ rot_ref
        skew = rel - rel.transpose(-1, -2)
        sine = skew[..., (2, 0, 1), (1, 2, 0)].norm(dim=-1) / 2
        cosine = (rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
        losses = {name: part_mean([err[..., p] for p in PARTS], [aq[..., p] for p in PARTS])
                  for name, err in (("rot6", raw), ("geo", torch.atan2(sine, cosine)))}
        if not any(weights[name] for name in ("fk", "hand", "location", "velocity")):
            return losses["rot6"] + weights["geo"] * losses["geo"], losses
        index = torch.where(available.any(-1).flatten())[0]
        if not index.numel():
            raise ValueError("Geometry loss needs at least one observed pose")
        identity = torch.eye(3, device=pred.device)
        rot_pred = torch.where(available[..., None, None], rot_pred, identity)
        rot_ref = torch.where(available[..., None, None], rot_ref, identity)

        def compute_points(rotation):
            rows = []
            for frames in rotation.flatten(0, 1).index_select(0, index).split(chunk):
                rows.append(self.points(frames))
            keys = ("joint_positions", "joint_rotations", "lhand", "rhand", "body")
            result = {}
            for key in keys:
                value = torch.cat([r[key] for r in rows])
                full = value.new_zeros((pred.shape[0] * pred.shape[1], *value.shape[1:]))
                result[key] = full.index_copy(0, index, value).unflatten(0, pred.shape[:2])
            return result

        p, q = compute_points(rot_pred), compute_points(rot_ref)
        js = self.joint_confidence(aq)
        groups = [list(MANUAL[s]) for s in PARTS]
        coord = [d["joint_positions"] - d["joint_positions"][..., 9:10, :] for d in (p, q)]
        diff = coord[0] - coord[1]
        if frame_dt is None:
            losses["fk"] = part_mean([diff[..., g, :].abs().mean(-1) for g in groups],
                                     [js[..., g] for g in groups])
        else:
            body_joints = [i if i < 55 else 15 for i in UPPER_BODY_IDX]
            keys = ("body", "lhand", "rhand")
            # Mesh landmark confidence follows its corresponding distal joint.
            point_joints = [body_joints, *_hand_landmark_joint_ids()]
            errors = [(p[k] - p["joint_positions"][..., 9:10, :]
                       - q[k] + q["joint_positions"][..., 9:10, :]).abs().mean(-1)
                      for k in keys]
            losses["fk"] = part_mean(errors, [js[..., joints] for joints in point_joints])
        local_error = (self.local_fingertips(p) - self.local_fingertips(q)).abs().mean(-1)
        losses["hand"] = part_mean(local_error.unbind(-2), [js[..., tips] for tips in DISTAL_JOINTS])
        wrist = diff[..., WRISTS, :]
        wrist_diff = torch.cat((wrist, wrist[..., :1, :] - wrist[..., 1:, :]), -2)
        wq = js[..., WRISTS]
        loc_q = torch.cat((wq, wq.amin(-1, keepdim=True)), -1)
        losses["location"] = part_mean([wrist_diff.abs().mean(-1)], [loc_q])
        step = diff[:, 1:] - diff[:, :-1]
        consecutive = torch.minimum(js[:, 1:], js[:, :-1])
        if frame_dt is None:
            velocity = step.abs().mean(-1) * fps
        else:
            consecutive = consecutive * (frame_dt > 0)[..., None]
            velocity = step.abs().mean(-1) / frame_dt.clamp_min(1e-4)[..., None]
        losses["velocity"] = part_mean([velocity[..., g] for g in groups],
                                       [consecutive[..., g] for g in groups])
        total = losses["rot6"] + weights["geo"] * losses["geo"]
        total += sum(weights[k] * losses[k] / 0.1 for k in ("fk", "hand", "location"))
        return total + weights["velocity"] * losses["velocity"], losses
