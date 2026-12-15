"""Offline motion metadata for MAM and KIN placement (file 06 §4.1 and §6.1), train calibrated.

Everything is computed on physical rotations at native timestamps (``clip.indices / fps``),
before cropping, and only ever used to *place* masks.

* Saliency: local angular speed per joint (``atan2`` geodesic, FP32), body-relative wrist path
  speed and palm (global wrist) orientation speed.  Finger score
  ``.60 shape + .25 path + .15 orientation`` (renormalized over available terms), body score =
  own angular speed; each term divided by its positive train P95 and clipped to [0, 2].
* KIN anchors: per valid run, endpoints plus greedy maxima of the SLERP interpolation error
  (body local geodesic, finger local geodesic, wrist orientation, body-relative wrist location;
  each over its train P95, equal-weight mean), budget ``round(.2 T_run)``, separation .12 s,
  stop below a train-calibrated floor; static runs fall back to uniform anchors (flagged).
"""

import numpy as np
import torch

from slp import geometry as so3

from ..pose import WRISTS

FINGER_WEIGHTS = (.60, .25, .15)
CLIP = 2.0


def angle(a, b):
    rel = a.transpose(-1, -2) @ b
    skew = rel - rel.transpose(-1, -2)
    sine = skew[..., (2, 0, 1), (1, 2, 0)].norm(dim=-1) / 2
    cosine = (rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.atan2(sine, cosine)


def wrist_orientation(geometry, rot):
    """Global orientation of SMPL-X joints 20/21 from the manual local rotations."""
    eye = torch.eye(3, device=rot.device, dtype=rot.dtype)
    local = eye.expand(*rot.shape[:-3], 22, 3, 3).clone()
    local[..., 12:22, :, :] = rot[..., :10, :, :]
    parents = [int(p) for p in geometry.fk.parents[:22]]
    orient = [local[..., 0, :, :]]
    for j in range(1, 22):
        orient.append(orient[parents[j]] @ local[..., j, :, :])
    return torch.stack([orient[w] for w in WRISTS], -3)


@torch.no_grad()
def tracks(geometry, x, a):
    """Rotation matrices (identity where missing), wrist positions/orientations and validity."""
    rot = geometry.matrices(x.float())
    rot = torch.where(a[..., None, None], rot, torch.eye(3, device=x.device))
    pos = geometry.wrist_tracks(rot)
    ori = wrist_orientation(geometry, rot)
    wrist_ok = geometry.joint_confidence(a.float())[..., list(WRISTS)].bool()
    return rot, pos, ori, wrist_ok


@torch.no_grad()
def motion_features(geometry, x, a, indices, fps):
    """Per-interval physical speeds; NaN where either endpoint is unobserved."""
    rot, pos, ori, ok = tracks(geometry, x, a)
    dt = torch.as_tensor(np.diff(indices) / fps, dtype=torch.float32, device=x.device)
    if len(dt) == 0 or (dt <= 0).any():
        raise ValueError("Motion features need strictly increasing native timestamps")
    both = a[1:] & a[:-1]
    local = (angle(rot[:-1], rot[1:]) / dt[:, None]).masked_fill(~both, float("nan"))
    wrist_both = ok[1:] & ok[:-1]
    path = ((pos[1:] - pos[:-1]).norm(dim=-1) / dt[:, None]).masked_fill(~wrist_both, float("nan"))
    orientation = (angle(ori[:-1], ori[1:]) / dt[:, None]).masked_fill(~wrist_both, float("nan"))
    return {"local": local.cpu().numpy(), "path": path.cpu().numpy(),
            "orientation": orientation.cpu().numpy()}


def p95_positive(values):
    v = np.concatenate([np.asarray(x, dtype=float).ravel() for x in values])
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.quantile(v, .95)) if len(v) else float("nan")


def saliency_scales(feature_list):
    return {"finger": p95_positive([f["local"][:, 10:] for f in feature_list]),
            "body": p95_positive([f["local"][:, :10] for f in feature_list]),
            "path": p95_positive([f["path"] for f in feature_list]),
            "orientation": p95_positive([f["orientation"] for f in feature_list])}


def _term(value, scale):
    if not np.isfinite(scale) or scale <= 1e-8:
        return np.full_like(value, np.nan)  # disabled, not divided by a tiny number
    return np.clip(value / scale, 0, CLIP)


def saliency(features, scales):
    """Per-frame joint scores ``[T, 40]`` (frame t takes interval t-1; frame 0 copies 1)."""
    local, path, orientation = features["local"], features["path"], features["orientation"]
    n = len(local)
    score = np.full((n, 40), np.nan)
    score[:, :10] = _term(local[:, :10], scales["body"])
    shape = _term(local[:, 10:], scales["finger"])
    for side, cols in ((0, slice(0, 15)), (1, slice(15, 30))):
        terms = np.stack([shape[:, cols],
                          np.repeat(_term(path[:, side:side + 1], scales["path"]), 15, 1),
                          np.repeat(_term(orientation[:, side:side + 1], scales["orientation"]),
                                    15, 1)], -1)
        w = np.asarray(FINGER_WEIGHTS) * np.isfinite(terms)
        total = w.sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            value = (np.nan_to_num(terms) * w).sum(-1) / total
        score[:, 10 + cols.start:10 + cols.stop] = np.where(total > 0, value, np.nan)
    return np.concatenate([score[:1], score], 0)


def slerp_rotations(rot, lo, hi, times):
    """Local rotations interpolated on the short arc between frames ``lo`` and ``hi``."""
    qa = so3.aa_to_quat(so3.matrix_to_aa(rot[lo]))
    qb = so3.align_sign(so3.aa_to_quat(so3.matrix_to_aa(rot[hi])), qa)
    alpha = ((times[lo + 1:hi] - times[lo]) / (times[hi] - times[lo]))[:, None, None]
    q = so3.geodesic(qa.expand(len(alpha), -1, -1), qb.expand(len(alpha), -1, -1), alpha)
    return so3.quat_to_matrix(so3.normalize(q))


def interpolation_components(geometry, rot, pos, ori, lo, hi, times):
    """Raw per-frame errors of SLERP between anchors ``lo`` < t < ``hi``."""
    if hi - lo < 2:
        return np.zeros((0, 4))
    interp = slerp_rotations(rot, lo, hi, times)
    truth = rot[lo + 1:hi]
    body = angle(interp[:, :10], truth[:, :10]).mean(-1)
    finger = angle(interp[:, 10:], truth[:, 10:]).mean(-1)
    o = angle(wrist_orientation(geometry, interp), ori[lo + 1:hi]).mean(-1)
    loc = (geometry.wrist_tracks(interp) - pos[lo + 1:hi]).norm(dim=-1).mean(-1)
    return torch.stack((body, finger, o, loc), -1).cpu().numpy()


def valid_runs(a):
    full = a.all(-1).cpu().numpy()
    padded = np.r_[False, full, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return [(int(s), int(e) - 1) for s, e in zip(edges[::2], edges[1::2]) if e - s >= 2]


@torch.no_grad()
def initial_errors(geometry, x, a, indices, fps):
    """Endpoint-only interpolation errors per valid run (for train calibration)."""
    rot, pos, ori, _ = tracks(geometry, x, a)
    times = torch.as_tensor(np.asarray(indices) / fps, dtype=torch.float32, device=x.device)
    rows = [interpolation_components(geometry, rot, pos, ori, s, e, times)
            for s, e in valid_runs(a)]
    return np.concatenate(rows) if rows else np.zeros((0, 4))


def kin_calibration(error_list, floor_quantile=.25):
    """Component P95 scales and the stopping floor from train endpoint-only errors."""
    raw = np.concatenate(error_list) if error_list else np.zeros((0, 4))
    scales = [p95_positive([raw[:, c]]) for c in range(4)]
    norm = normalized_error(raw, scales)
    norm = norm[np.isfinite(norm)]
    floor = float(np.quantile(norm, floor_quantile)) if len(norm) else float("nan")
    return {"scales": scales, "floor": floor, "floor_quantile": floor_quantile,
            "components": ["body_geodesic", "finger_geodesic", "wrist_orientation",
                           "wrist_location_m"], "hand_variant": "finger_geodesic"}


def normalized_error(raw, scales):
    raw = np.asarray(raw, dtype=float)
    if not len(raw):
        return np.zeros(0)
    cols = [raw[:, c] / s for c, s in enumerate(scales) if np.isfinite(s) and s > 0]
    return np.mean(cols, 0) if cols else np.full(len(raw), np.nan)


@torch.no_grad()
def kin_anchors(geometry, x, a, indices, fps, calibration, *, fraction=.20, separation=.12):
    """Greedy interpolation-error anchors (frame positions within the clip) and a mode flag."""
    rot, pos, ori, _ = tracks(geometry, x, a)
    times = torch.as_tensor(np.asarray(indices) / fps, dtype=torch.float32, device=x.device)
    gap = max(1, round(separation * fps))
    scales, floor = calibration["scales"], calibration["floor"]
    anchors, modes = [], []
    for s, e in valid_runs(a):
        run = {s, e}
        budget = max(2, round(fraction * (e - s + 1)))
        errors = np.zeros(e - s + 1)
        errors[1:-1] = normalized_error(
            interpolation_components(geometry, rot, pos, ori, s, e, times), scales)
        added = 0
        while len(run) < budget:
            candidate = np.where(np.isfinite(errors), errors, -np.inf)
            for t in run:
                lo, hi = max(s, t - gap + 1), min(e, t + gap - 1)
                candidate[lo - s:hi - s + 1] = -np.inf
            best = int(np.argmax(candidate))
            if not np.isfinite(candidate[best]) or candidate[best] < floor:
                break
            t = s + best
            ordered = sorted(run)
            left = max(x for x in ordered if x < t)
            right = min(x for x in ordered if x > t)
            run.add(t)
            added += 1
            errors[best] = 0
            for lo, hi in ((left, t), (t, right)):
                errors[lo - s + 1:hi - s] = normalized_error(
                    interpolation_components(geometry, rot, pos, ori, lo, hi, times), scales)
        mode = "greedy"
        if added == 0 and budget > 2:
            run = set(np.round(np.linspace(s, e, budget)).astype(int).tolist())
            mode = "uniform_fallback_static"
        anchors.extend(sorted(run))
        modes.append(mode)
    return sorted(set(anchors)), modes


def crop_sidecar(native, item, patch):
    """Align native metadata to a crop: patch-mean saliency and protected anchor patches."""
    offset = item["crop_offset"]
    n = len(item["indices"])
    out = {}
    if native.get("saliency") is not None:
        s = np.asarray(native["saliency"], dtype=float)[offset:offset + n]
        k = -(-n // patch)
        pad = np.full((k * patch, s.shape[1]), np.nan)
        pad[:len(s)] = s
        grouped = pad.reshape(k, patch, -1)
        count = np.isfinite(grouped).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["saliency"] = np.where(count > 0, np.nansum(grouped, 1) / count, np.nan)
    if native.get("relations") is not None:
        k = -(-n // patch)
        rel = {}
        for name, track in native["relations"].items():
            pad = np.full(k * patch, np.nan)
            v = np.asarray(track, dtype=float)[offset:offset + n]
            pad[:len(v)] = v
            grouped = pad.reshape(k, patch)
            count = np.isfinite(grouped).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                rel[name] = np.where(count > 0, np.nansum(grouped, 1) / count, np.nan)
        out["relations"] = rel
    if native.get("anchors") is not None:
        out["anchors"] = sorted({(f - offset) // patch for f in native["anchors"]
                                 if offset <= f < offset + n})
        out["anchor_modes"] = native.get("modes")
    return out
