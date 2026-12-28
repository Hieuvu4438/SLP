"""DTW-aligned renderer losses (with explicit global wrist/palm orientation loss) and joint transport losses."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .layers import take, velocity
from .renderer import ARM, ARM_6D, LEFT, POSE, POSE_6D, RIGHT, PoseCodec, resting
from .warping import distances, paths

JOINT = ((1, 3, 5), (2, 4, 6))  # shoulder, elbow, wrist among the 12 SOKE upper-body joints


def owner(size: int, groups, device) -> Tensor:
    s = torch.full((size,), -1, device=device)
    for k, g in enumerate(groups):
        s[torch.tensor(g, device=device)] = k
    return s


def render_losses(kinematics, y: Tensor, batch: dict, flat: Tensor, shape: Tensor | None = None,
                  codec: PoseCodec | None = None, kinematics_rot=None, hand_joint_weight: float = 8.0) -> dict[str, Tensor]:
    """DTW-aligned losses for body and both hands, including global wrist/palm rotation loss."""
    ok, mask = batch["ok"].float(), batch["mask"]
    if codec is not None:
        a6, logit = y[..., :POSE_6D].float(), y[..., POSE_6D : POSE_6D + 2].float()
        r6 = a6.clone()
        flat_6d = codec.from_soke_to_6d(flat.to(a6.device))
        r6[..., 60:240] = flat_6d[60:240]
        rest_arm = y[..., POSE_6D + 2 : POSE_6D + 50].float()
        for s in (0, 1):
            r6[..., ARM_6D[s]] = rest_arm[..., 24 * s : 24 * (s + 1)]
        Ra, ea = codec.to_rotmats_and_expr(a6)
        Rr, er = codec.to_rotmats_and_expr(r6)
        (ba, ha, wa), (br, hr, _) = kinematics_rot(Ra, ea), kinematics_rot(Rr, er)
        a_pose, r_pose, x_ref = a6, r6, codec.from_soke_to_6d(batch["x"])
        body_sl, lhand_sl, rhand_sl, face_sl = slice(0, 60), slice(60, 150), slice(150, 240), slice(240, POSE_6D)
        ps = owner(POSE_6D, ARM_6D, y.device)
        pose_scale, beta = 3.0, 0.2
    else:
        a_pose, r_pose, logit = y[..., :POSE].float(), resting(y, flat).float(), y[..., POSE : POSE + 2].float()
        (ba, ha, wa), (br, hr, _) = kinematics(a_pose), kinematics(r_pose)
        x_ref = batch["x"]
        body_sl, lhand_sl, rhand_sl, face_sl = slice(0, 30), LEFT, RIGHT, slice(120, POSE)
        ps = owner(POSE, ARM, y.device)
        pose_scale, beta = 1.0, 0.5

    q = logit.sigmoid()
    total, n = mask.float().sum(1), mask.sum(1).tolist()
    with torch.no_grad():
        c = distances(ba, batch["body"])
        cr = distances(br, batch["body"])
        for s in (0, 1):
            for k in JOINT[s]:
                c[k] = (1 - q[:, :, None, s]) * c[k] + q[:, :, None, s] * cr[k]
        P = [paths(c.mean(0), n, n)]
        for s in (0, 1):
            c1, c0 = (distances(h[:, :, s], batch["hands"][:, :, s]).mean(0) for h in (ha, hr))
            P.append(paths((1 - q[:, :, None, s]) * c1 + q[:, :, None, s] * c0, n, n))

    both = ok * F.pad(ok[:, 1:], (0, 0, 0, 1))
    none = (1 - ok) * F.pad(1 - ok[:, 1:], (0, 0, 0, 1))
    js = owner(12, JOINT, y.device)

    def by(v, side, other):
        return torch.where(side >= 0, v[..., side.clamp_min(0)], other)

    # Body path
    i, j, w = P[0]
    w = w / total[:, None] / len(y)
    wv = w * (j < (total[:, None] - 1))
    o, g = by(take(ok, j), js, 1.0), by(take(q, i), js, 0.0)
    ref = take(batch["body"], j)
    da, dr = (take(ba, i) - ref).norm(dim=-1), (take(br, i) - ref).norm(dim=-1)
    joint = 10 * ((o * da + (1 - o) * dr).mean(-1) * w).sum()
    choice = 10 * (((1 - g) * da.detach() + g * dr.detach()).mean(-1) * w).sum()
    op, xg = by(take(ok, j), ps, 1.0), take(x_ref, j)
    e = op * F.smooth_l1_loss(take(a_pose, i), xg, beta=beta, reduction="none") + (1 - op) * F.smooth_l1_loss(take(r_pose, i), xg, beta=beta, reduction="none")
    pose = pose_scale * ((e[..., body_sl].mean(-1) + 0.3 * e[..., face_sl].mean(-1)) * w).sum()
    vg = take(velocity(batch["body"]), j)
    va, vr = (take(velocity(ba), i) - vg).norm(dim=-1), (take(velocity(br), i) - vg).norm(dim=-1)
    speed = 10 * ((by(take(both, j), js, 1.0) * va + by(take(none, j), js, 0.0) * vr).mean(-1) * wv).sum()
    state = form = palm = torch.zeros((), device=y.device)

    # Left and right hand paths
    for s, u in enumerate((lhand_sl, rhand_sl)):
        i, j, w = P[s + 1]
        w = w / total[:, None] / len(y)
        wv = w * (j < (total[:, None] - 1))
        o, p = take(ok[..., s], j), take(q[..., s], i)
        pose = pose + 0.5 * pose_scale * (F.smooth_l1_loss(take(a_pose[..., u], i), take(x_ref[..., u], j), beta=beta, reduction="none").mean(-1) * o * w).sum()
        ref_h = take(batch["hands"][:, :, s], j)
        d1, d0 = (take(ha[:, :, s], i) - ref_h).norm(dim=-1).mean(-1), (take(hr[:, :, s], i) - ref_h).norm(dim=-1).mean(-1)
        joint = joint + hand_joint_weight * ((o * d1 + (1 - o) * d0) * w).sum()
        choice = choice + hand_joint_weight * (((1 - p) * d1.detach() + p * d0.detach()) * w).sum()
        dv = take(velocity(ha[:, :, s]), i) - take(velocity(batch["hands"][:, :, s]), j)
        speed = speed + hand_joint_weight * (dv.norm(dim=-1).mean(-1) * take(both[..., s], j) * wv).sum()
        # Global wrist / palm orientation Frobenius distance along the hand warping path
        dw = (take(wa[:, :, s], i) - take(batch["wrist_r"][:, :, s], j)).pow(2).sum((-1, -2)).clamp_min(1e-8).sqrt()
        palm = palm + 0.5 * (dw * o * w).sum()
        if shape is not None:
            form = form + 0.5 * (F.cross_entropy(take(shape[:, :, s], i).float().transpose(1, 2), take(batch["shape"][..., s], j), reduction="none") * o * w).sum()
        state = state + 0.5 * (F.binary_cross_entropy_with_logits(take(logit[..., s], i), 1 - o, reduction="none") * w).sum()

    out = dict(pose=pose, joint=joint, choice=choice, speed=speed, state=state, palm=palm)
    return out | (dict(shape=form) if shape is not None else {})


def transport_losses(kinematics, x1: Tensor, y: dict, mask: Tensor, sigma: Tensor) -> dict[str, Tensor]:
    """Squared errors of pose, 3D joints, 3D velocities, and global wrist orientation (unbiased for flow matching)."""
    w, ok, m = mask.float() / mask.sum().clamp_min(1), y["ok"].float(), mask.float()
    e = ((x1 - y["x"]) / sigma) ** 2
    hand = e[..., 30:120].unflatten(-1, (2, 45)).mean(-1)
    pose = ((e[..., :30].mean(-1) + 0.3 * e[..., 120:].mean(-1) + (hand * ok).mean(-1)) * w).sum()
    b_p, h_p, w_p = kinematics(x1)
    db, dh = b_p - y["body"], h_p - y["hands"]
    joint = 100 * ((db.pow(2).sum(-1).mean(-1) + (dh.pow(2).sum(-1).mean(-1) * ok).mean(-1)) * w).sum()
    vb, vh = db[:, 1:] - db[:, :-1], dh[:, 1:] - dh[:, :-1]
    speed = 2500 * ((vb.pow(2).sum(-1).mean(-1) + (vh.pow(2).sum(-1).mean(-1) * ok[:, 1:] * ok[:, :-1]).mean(-1)) * w[:, 1:] * m[:, :-1]).sum()
    palm = (((w_p - y["wrist_r"]).pow(2).sum((-1, -2)) * ok).mean(-1) * w).sum()
    return dict(pose=pose, joint=joint, speed=speed, palm=palm)
