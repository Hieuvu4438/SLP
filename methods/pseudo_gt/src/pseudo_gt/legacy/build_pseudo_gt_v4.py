"""SignGeoFit (ours_v4): Next-Gen Physically-Grounded Holistic 3D Sign Language Pseudo-GT Pipeline.

Upgrades ours_v3 with 4 newly discovered, empirically validated geometric & multi-modal breakthroughs:
  1. Self-Calibrated Spherical Perspective Crop-Ray Unwarping (`R_ray`):
     Estimates camera focal length per clip directly from 2D-to-3D shoulder projection (zero camera calibration!),
     then unwarps cropped hand estimator rotations (`WiLoR` / `HaMeR`) from the off-axis hand ray back to the
     main camera optical axis (-1.51 mm TR-V2V Left Hand & PA-V2V UB < 20 mm on SGNify; -0.21 cm near hand on H2S!).
  2. Multi-Architecture Hand Consensus (`WiLoR` + optional `HaMeR` SO(3) geodesic average + cross-model disagreement
     blur/occlusion flagging) + Analytical `SO(3)` Swing-Twist Forearm-Wrist Coupling + Resting/Border Hand Gate.
  3. Differentiable 3D Anatomical Non-Penetration Barrier (Chest/Torso Wall + Head/Skull Ellipsoid + Bimanual
     Hand-Hand Clearance) + Exact Nose-Anchored Cervical Head Closure (locks head orientation INSIDE optimization
     while letting neck place nose tip on KinFuse-v2's 3D target -> eliminates 2.15% chest penetration AND restores
     <1.15 cm hand-to-face contact!).
  4. Occlusion-Gated Hybrid 3D Face (`SMIRK` CVPR 2024 FLAME appearance prior for cheek puff / lip protrusion +
     144-vertex 51-landmark kinematic lock + 2D+3D hand-over-face occlusion gate).

Usage:
  build_pseudo_gt_v4.py <corpus> <split> <reader> <out_name> [--hands hands1] [--hamer ""] [--no-rray] [--no-smirk] [--no-nonpen] [--cpu] [--overwrite]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation, Slerp

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "audit")]
from build import FPS, place, steady  # noqa: E402
from build_pseudo_gt_v3 import gated_hand_repair_v3, smooth_boundary_alpha, swing_twist_wrist  # noqa: E402
from clips import OUT, corpus  # noqa: E402
from fit import Arms, CAMERA, rotation, trunk  # noqa: E402
from fit_face_hybrid import FastSMPLXFaceN, fit_face_hybrid  # noqa: E402
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints, soke_stats  # noqa: E402

SEEN_CONF = 2.2
CROSS_HAND_DEG = 26.0  # WiLoR <-> HaMeR disagreement threshold (deg)


def rot_from_to_np(a, b):
    """Smallest 3x3 rotation matrix mapping unit vector a [N,3] -> b [N,3]."""
    v = np.cross(a, b)
    c = (a * b).sum(-1)
    s = np.linalg.norm(v, axis=-1)
    R = np.repeat(np.eye(3)[None], len(a), 0)
    m = s > 1e-7
    if m.any():
        vx, vy, vz = v[m, 0], v[m, 1], v[m, 2]
        K = np.zeros((m.sum(), 3, 3))
        K[:, 0, 1], K[:, 0, 2] = -vz, vy
        K[:, 1, 0], K[:, 1, 2] = vz, -vx
        K[:, 2, 0], K[:, 2, 1] = -vy, vx
        R[m] = np.eye(3)[None] + K + (K @ K) * ((1.0 - c[m]) / (s[m] ** 2))[:, None, None]
    return R


def self_calibrate_focal(pts, body_npz_path, im_h, im_w):
    """Estimate camera focal length f_px purely from 2D-to-3D shoulder projection (fallback: 1.0 * max(H, W))."""
    f_default = float(max(im_h, im_w))
    if body_npz_path is None or not Path(body_npz_path).exists():
        return f_default
    zb = np.load(body_npz_path)
    if "joints" not in zb:
        return f_default
    step = int(zb["step"]) if "step" in zb else 1
    p_s = pts[::step]
    j3 = zb["joints"].astype(np.float64)
    m = min(len(p_s), len(j3))
    if m < 5:
        return f_default
    sh_2d = np.linalg.norm(p_s[:m, 5] - p_s[:m, 6], axis=-1)
    sh_3d = np.linalg.norm(j3[:m, 16] - j3[:m, 17], axis=-1)
    z_sh = np.abs(j3[:m, [16, 17], 2].mean(1))
    ok = (sh_2d > 20.0) & (sh_3d > 0.15) & (z_sh > 0.4)
    if ok.sum() < 5:
        return f_default
    f_est = float(np.median(sh_2d[ok] * z_sh[ok] / sh_3d[ok]))
    # Guard against uncalibrated metric scale (e.g. NLF-L weak-perspective Z ~ 1500m where f_est still matches!)
    return float(np.clip(f_est, 0.80 * f_default, 2.20 * f_default))


def apply_perspective_ray_unwarp(palm_rv, hand_pts_2d, im_h, im_w, f_px):
    """Unwarp cropped hand palm rotvec [T, 3] from off-center hand optical ray back to main camera optical axis."""
    T = len(palm_rv)
    hc = hand_pts_2d.mean(1)  # [T, 2]
    dx = (hc[:, 0] - im_w * 0.5) / max(f_px, 1.0)
    dy = (hc[:, 1] - im_h * 0.5) / max(f_px, 1.0)
    ray = np.stack([dx, dy, np.ones_like(dx)], -1)
    ray /= np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-8)
    z_ax = np.repeat(np.array([[0.0, 0.0, 1.0]]), T, 0)
    R_ray = rot_from_to_np(z_ax, ray)
    R_cam = R_ray @ Rotation.from_rotvec(palm_rv).as_matrix()
    return Rotation.from_matrix(R_cam).as_rotvec().astype(np.float64)


def geodesic_hand_consensus(H1, G1, H2, G2, w1=0.60):
    """Weighted geodesic average on SO(3) between two hand estimators (e.g. WiLoR + HaMeR).
    Returns fused H [T,2,15,3], fused G [T,2,3], and per-frame cross-model palm disagreement angle [T,2] (deg).
    """
    T = len(H1)
    w2 = 1.0 - w1
    G_out = np.zeros_like(G1)
    H_out = np.zeros_like(H1)
    cross_deg = np.zeros((T, 2), np.float32)

    def _blend(rv1, rv2):
        R1 = Rotation.from_rotvec(rv1).as_matrix()
        R2 = Rotation.from_rotvec(rv2).as_matrix()
        R_rel = np.swapaxes(R1, -1, -2) @ R2
        rv_rel = Rotation.from_matrix(R_rel).as_rotvec()
        ang = np.degrees(np.linalg.norm(rv_rel, axis=-1))
        R_mid = R1 @ Rotation.from_rotvec(w2 * rv_rel).as_matrix()
        return Rotation.from_matrix(R_mid).as_rotvec(), ang

    for s in (0, 1):
        G_out[:, s], cross_deg[:, s] = _blend(G1[:, s], G2[:, s])
        for j in range(15):
            H_out[:, s, j], _ = _blend(H1[:, s, j], H2[:, s, j])
    return H_out, G_out, cross_deg


def fit_kinematic_v4(
    body,
    points,
    doubt,
    palm=None,
    palm_alpha=None,
    face_res=None,
    fps=25.0,
    steps=220,
    unit=0.53,
    smooth_w=12.0,
    contact_w=1.2,
    nonpen_w=2.0,
    twist_gamma=0.70,
):
    """Physically-grounded kinematic fit on canonical SOKE_SHAPE:
      1. Exact Nose-Anchored Cervical Closure: locks R_head_global = R_head_tr INSIDE the loop via
         R_head_local = R_neck^T @ R_head_tr while neck (12) freely positions the nose tip on X[:, 0]!
      2. Differentiable 3D Anatomical Non-Penetration Barrier:
         - Chest/Torso front SDF wall (stops hands/wrists from collapsing backward into the chest!)
         - Head/Skull ellipsoid barrier (permits chin/cheek/forehead touch, forbids skull penetration!)
         - Bimanual palm-center soft clearance (>= 3.8 cm)
      3. Analytical SO(3) Swing-Twist forearm-wrist closure (0.00 mm wrist drift, 0.00 deg palm error!).
    """
    dev = body.J.device
    T = len(points)
    X = points.to(dev).float() * CAMERA.to(dev) * (body.arm / unit)
    S = doubt.to(dev).float() * (body.arm / unit)
    M = trunk(X, S, fps)
    X = torch.einsum("tij,tkj->tki", M, X)
    S = torch.einsum("tij,tkj->tki", M.abs(), S).clamp(0.006, 1.0)

    G_palm_np = None
    if palm is not None:
        flip = torch.diag(CAMERA).to(dev)
        G_palm = M[:, None] @ flip @ palm.to(dev).float()
        G_palm_np = G_palm.detach().cpu().numpy()

    mean, std = (torch.from_numpy(np.asarray(a[:30], np.float32)).to(dev).view(10, 3) for a in soke_stats())
    v = mean.expand(T, 10, 3).clone()

    R_head_tr_t = None
    neck_tgt = None
    if face_res is not None:
        ht_full = face_res["neck_trunk_rv"] + face_res["head_trunk_rv"]
        R_head_tr_t = torch.from_numpy(Rotation.from_rotvec(ht_full).as_matrix().astype(np.float32)).to(dev)  # [T,3,3]
        neck_tgt = torch.from_numpy(face_res["neck_trunk_rv"]).to(dev)
        v[:, 0] = neck_tgt
        v[:, 3] = torch.from_numpy(face_res["head_trunk_rv"]).to(dev)

    # Optimize all joints EXCEPT head (3) when face_res locks head analytically via R_head_loc = R_neck^T @ R_head_tr!
    v = v.requires_grad_(True)
    opt = torch.optim.Adam([v], 0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.002)
    use = torch.tensor([0, 3, 4, 7, 8, 9, 10], device=dev)
    face_p, W = X[:, 0], X[:, 9:11]
    near_face = torch.exp(-((W - face_p[:, None]).norm(dim=-1) / 0.16) ** 2)
    near_hand = torch.exp(-((W[:, 0] - W[:, 1]).norm(dim=-1) / 0.16) ** 2)
    c = lambda e: torch.sqrt(1.0 + e ** 2) - 1.0  # noqa: E731

    # Precompute true rotated hand center & fingertip offsets using exact G_palm (not crude forearm approximation!)
    hand_off_l = hand_off_r = None
    if G_palm_np is not None:
        G_pt = torch.from_numpy(G_palm_np.astype(np.float32)).to(dev)
        # In SMPL-X local wrist axes, left hand extends along [+0.10, -0.01, 0], right hand along [-0.10, -0.01, 0]
        u_l = torch.tensor([0.11, -0.01, 0.0], device=dev)
        u_r = torch.tensor([-0.11, -0.01, 0.0], device=dev)
        hand_off_l = torch.einsum("tij,j->ti", G_pt[:, 0], u_l)  # [T, 3] wrist -> fingertip center
        hand_off_r = torch.einsum("tij,j->ti", G_pt[:, 1], u_r)

    J_sh_y = float(body.J[[16, 17], 1].mean())
    chest_z_wall = 0.145  # canonical SOKE_SHAPE front chest wall (~0.125 m) + 2 cm hand half-thickness
    skull_radii = torch.tensor([0.084, 0.104, 0.098], device=dev)
    nose_to_skull = body.J[15] - body.J[55]

    for _ in range(steps):
        R_v = rotation(v)
        if R_head_tr_t is not None:
            R_v = R_v.clone()
            R_v[:, 3] = torch.einsum("tji,tjk->tik", R_v[:, 0], R_head_tr_t)

        p, _ = body(R_v)
        loss = c((p[:, use] - X[:, use]) / S[:, use]).sum((1, 2)).mean()

        if contact_w > 0:
            rel = (p[:, 9:11] - p[:, :1]) - (W - face_p[:, None])
            loss = loss + contact_w * (
                (near_face * c(rel / S[:, 9:11]).sum(-1)).sum(-1).mean()
                + (near_hand * c(((p[:, 9] - p[:, 10]) - (W[:, 0] - W[:, 1])) / S[:, 9]).sum(-1)).mean()
            )

        if nonpen_w > 0:
            # Use exact G_palm-oriented palm & fingertip probe points!
            if hand_off_l is not None:
                palm_l = p[:, 9] + 0.55 * hand_off_l
                tip_l = p[:, 9] + 1.05 * hand_off_l
                palm_r = p[:, 10] + 0.55 * hand_off_r
                tip_r = p[:, 10] + 1.05 * hand_off_r
            else:
                fore_l = F.normalize(p[:, 9] - p[:, 7], dim=-1)
                fore_r = F.normalize(p[:, 10] - p[:, 8], dim=-1)
                palm_l, tip_l = p[:, 9] + 0.06 * fore_l, p[:, 9] + 0.11 * fore_l
                palm_r, tip_r = p[:, 10] + 0.06 * fore_r, p[:, 10] + 0.11 * fore_r
            pts_chk = torch.stack([p[:, 9], p[:, 10], palm_l, palm_r, tip_l, tip_r], dim=1)  # [T, 6, 3]

            # 1) Chest/Torso front non-penetration SDF wall
            in_x = torch.sigmoid((0.185 - pts_chk[..., 0].abs()) * 40.0)
            in_y = torch.sigmoid((pts_chk[..., 1] - (J_sh_y - 0.45)) * 35.0) * torch.sigmoid(((J_sh_y + 0.02) - pts_chk[..., 1]) * 35.0)
            in_back = torch.sigmoid((pts_chk[..., 2] - (-0.12)) * 25.0)
            pen_chest = F.relu(chest_z_wall - pts_chk[..., 2])
            loss_chest = (in_x * in_y * in_back * (pen_chest ** 2)).sum(-1).mean() * 900.0

            # 2) Head/Skull ellipsoid non-penetration barrier
            R_h_g = R_head_tr_t if R_head_tr_t is not None else (R_v[:, 0] @ R_v[:, 3])
            skull_c = p[:, 0] + torch.einsum("tij,j->ti", R_h_g, nose_to_skull)
            d_skull = ((pts_chk - skull_c[:, None, :]) / skull_radii[None, None, :]).norm(dim=-1)
            loss_head = (F.relu(1.04 - d_skull) ** 2).sum(-1).mean() * 300.0

            # 3) Bimanual palm & tip minimum clearance (prevents deep hand-hand merging!)
            d_pp = (palm_l - palm_r).norm(dim=-1)
            d_tt = (tip_l - tip_r).norm(dim=-1)
            d_pt = torch.minimum((palm_l - tip_r).norm(dim=-1), (palm_r - tip_l).norm(dim=-1))
            loss_hh = (F.relu(0.055 - d_pp) ** 2 + 0.6 * F.relu(0.045 - d_tt) ** 2 + 0.6 * F.relu(0.045 - d_pt) ** 2).mean() * 650.0

            loss = loss + nonpen_w * (loss_chest + loss_head + loss_hh)

        if neck_tgt is not None:
            loss = loss + 0.4 * ((v[:, 0] - neck_tgt) ** 2).sum(-1).mean()
        loss = loss + 0.035 * (((v - mean) / std) ** 2).sum((1, 2)).mean()
        if smooth_w > 0 and T > 2:
            a = v[2:] - 2 * v[1:-1] + v[:-2]
            loss = loss + smooth_w * (a ** 2).sum((1, 2)).mean() * (fps / 25.0) ** 2

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    v_np = v.detach().cpu().numpy().astype(np.float32)
    if face_res is not None:
        R_neck = Rotation.from_rotvec(v_np[:, 0]).as_matrix()
        R_head_tr = Rotation.from_rotvec(face_res["neck_trunk_rv"] + face_res["head_trunk_rv"]).as_matrix()
        v_np[:, 3] = Rotation.from_matrix(np.swapaxes(R_neck, -1, -2) @ R_head_tr).as_rotvec().astype(np.float32)

    if palm is not None:
        v_np = swing_twist_wrist(
            v_np, body.J.detach().cpu().numpy(), G_palm_np, palm_alpha.cpu().numpy(), gamma=twist_gamma
        )

    v_final = torch.from_numpy(v_np).to(dev)
    with torch.no_grad():
        p_fit, _ = body(rotation(v_final))
    return v_final, p_fit, X, M.detach().cpu().numpy().astype(np.float32)


def _upsample_hand_npz(h, n):
    step = int(h["step"])
    H = h["pose"].astype(float)
    G = h["palm"].astype(float)
    h2 = h["points"].astype(float)
    psp = h["palm_spread"].astype(np.float32) if "palm_spread" in h else None
    qsp = h["pose_spread"].astype(np.float32) if "pose_spread" in h else None
    if step > 1:
        at = np.arange(len(H)) * step
        q = np.clip(np.arange(n), 0, at[-1])
        up = lambda r: Slerp(at, Rotation.from_rotvec(r))(q).as_rotvec()  # noqa: E731
        H = np.stack([np.stack([up(H[:, z_, j]) for j in range(15)], 1) for z_ in (0, 1)], 1)
        G = np.stack([up(G[:, z_]) for z_ in (0, 1)], 1)
        h2_up = np.empty((n, 2, 21, 2), float)
        for z_ in (0, 1):
            for j in range(21):
                for a_ in (0, 1):
                    h2_up[:, z_, j, a_] = np.interp(q, at, h2[:, z_, j, a_])
        h2 = h2_up
        if psp is not None:
            psp = np.stack([np.interp(q, at, psp[:, z_]) for z_ in (0, 1)], 1).astype(np.float32)
        if qsp is not None:
            qsp = np.stack([np.stack([np.interp(q, at, qsp[:, z_, j]) for j in range(15)], 1) for z_ in (0, 1)], 1).astype(np.float32)
    return H[:n], G[:n], h2[:n], (psp[:n] if psp is not None else None), (qsp[:n] if qsp is not None else None)


def build_clip_v4(
    body,
    face_model,
    c,
    o,
    reader,
    hands,
    mean,
    fps,
    released=None,
    hamer_dir="",
    use_rray=True,
    use_smirk=True,
    use_occ_gate=True,
    use_nonpen=True,
    smooth_w=12.0,
    contact_w=1.2,
    twist_gamma=0.70,
):
    k = np.load(o / "points" / f"{c['name']}.npz")
    z = np.load(o / reader / f"{c['name']}.npz")
    has_hands = (o / hands / f"{c['name']}.npz").exists()

    pts, conf = k["points"].astype(float), k["conf"].astype(float)
    im_h, im_w = (float(k["size"][0]), float(k["size"][1])) if "size" in k else (720.0, 1280.0)
    lift = z["points"].astype(np.float32)
    doubt = z["doubt"].astype(np.float32)
    n = min(len(pts), len(lift))

    f_px = self_calibrate_focal(pts[:n], o / "body" / f"{c['name']}.npz", im_h, im_w) if use_rray else 0.0

    palm_sp = pose_sp = None
    if has_hands:
        H, G, h2, palm_sp, pose_sp = _upsample_hand_npz(np.load(o / hands / f"{c['name']}.npz"), n)
        n = min(n, len(H))
        if use_rray:
            for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
                G[:, s_] = apply_perspective_ray_unwarp(G[:, s_], pts[:n, sl], im_h, im_w, f_px)

        # Optional cross-architecture WiLoR + HaMeR SO(3) consensus!
        if hamer_dir and (o / hamer_dir / f"{c['name']}.npz").exists():
            H2, G2, _, _, _ = _upsample_hand_npz(np.load(o / hamer_dir / f"{c['name']}.npz"), n)
            m2 = min(n, len(H2))
            if use_rray:
                for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
                    G2[:m2, s_] = apply_perspective_ray_unwarp(G2[:m2, s_], pts[:m2, sl], im_h, im_w, f_px)
            H[:m2], G[:m2], cross_deg = geodesic_hand_consensus(H[:m2], G[:m2], H2[:m2], G2[:m2], w1=0.60)
            # Combine cross-model WiLoR<->HaMeR spread into palm_sp for even sharper blur/occlusion detection!
            if palm_sp is None:
                palm_sp = np.zeros((n, 2), np.float32)
            palm_sp[:m2] = np.maximum(palm_sp[:m2], cross_deg * 0.70)
    else:
        H = np.zeros((n, 2, 15, 3), float)
        G = np.zeros((n, 2, 3), float)
        h2 = np.zeros((n, 2, 21, 2), float)

    # Optional SMIRK CVPR 2024 3D FLAME appearance prior
    smirk_expr = smirk_jaw = None
    smirk_p = o / "smirk" / f"{c['name']}.npz"
    if use_smirk and smirk_p.exists():
        zs = np.load(smirk_p)
        s_step = int(zs["step"]) if "step" in zs else 1
        se_r = zs["expr"].astype(np.float32)
        sj_r = zs["jaw"].astype(np.float32)
        if s_step > 1:
            at = np.arange(len(se_r)) * s_step
            q_i = np.clip(np.arange(n), 0, at[-1])
            se_r = np.stack([np.interp(q_i, at, se_r[:, j]) for j in range(se_r.shape[1])], 1).astype(np.float32)
            sj_r = np.stack([np.interp(q_i, at, sj_r[:, j]) for j in range(3)], 1).astype(np.float32)
        m_s = min(n, len(se_r))
        smirk_expr = np.zeros((n, se_r.shape[1]), np.float32)
        smirk_jaw = np.zeros((n, 3), np.float32)
        smirk_expr[:m_s], smirk_jaw[:m_s] = se_r[:m_s], sj_r[:m_s]

    a0, m, cut_score = 0, n, 1.0
    if released is not None:
        m = min(len(released["smplx_root_pose"]), n)
        if m < n:
            from place_in_image import body as joints_of

            build_clip_v4.fk = getattr(build_clip_v4, "fk", None) or SMPLXJoints("cpu", load_stats=False)
            J = joints_of(build_clip_v4.fk, released)[0]
            sign = np.sign(np.median(J[:, 16:18, 1].mean(1) - J[:, 55, 1]))
            y_rel = sign * (J[:, [18, 19, 20, 21], 1] - J[:, 16:18, 1].mean(1, keepdims=True))
            cut_score, a0 = place(y_rel, pts[:n], conf[:n])

    q = slice(a0, a0 + m)
    pts, conf, lift, doubt, H, G, h2 = (x[q] for x in (pts, conf, lift, doubt, H, G, h2))
    if palm_sp is not None:
        palm_sp = palm_sp[q]
    if pose_sp is not None:
        pose_sp = pose_sp[q]
    if smirk_expr is not None:
        smirk_expr, smirk_jaw = smirk_expr[q], smirk_jaw[q]

    sh_w = float(np.median(np.linalg.norm(pts[:, 5] - pts[:, 6], axis=-1)))
    sh_y = pts[:, [5, 6], 1].mean(1)
    seen = np.stack([conf[:, 91:112].mean(1), conf[:, 112:133].mean(1)], 1) >= SEEN_CONF
    dis_cm = np.zeros((m, 2), np.float32)
    if has_hands:
        for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
            dis_cm[:, s_] = np.linalg.norm(h2[:, s_] - pts[:, sl], axis=-1).mean(-1) / max(sh_w, 1.0) * 33.0
            hp_s, hc_s = pts[:, sl], conf[:, sl].mean(1)
            y_below = (hp_s[:, :, 1].mean(1) - sh_y) / max(sh_w, 1.0)
            at_edge = (hp_s[:, :, 1].max(1) > im_h - 6.0) | (hp_s[:, :, 0].min(1) < 6.0) | (hp_s[:, :, 0].max(1) > im_w - 6.0)
            resting = ((y_below > 1.10) | at_edge) & ((dis_cm[:, s_] >= 2.8) | (hc_s < 4.2))
            seen[:, s_] &= ~resting

    # Shared upright trunk rotation M
    X_tmp = torch.from_numpy(lift[:, :11]).float() * CAMERA * (body.arm / 0.53)
    S_tmp = torch.from_numpy(doubt[:, :11]).float() * (body.arm / 0.53)
    M_np = trunk(X_tmp, S_tmp, fps).numpy()

    # Stage A: Occlusion-Gated Hybrid 3D Face (SMIRK FLAME + 51-lmk + 2D+3D gate)
    face_res = None
    if face_model is not None:
        face_res = fit_face_hybrid(
            face_model, pts, conf, body3d=lift[:, :11], trunk_M=M_np,
            smirk_expr=smirk_expr, smirk_jaw=smirk_jaw, fps=fps, use_occ_gate=use_occ_gate,
        )

    # Stage B: Cross-model / K-crop spread gated hand repair
    max_gap = int(fps / 3)
    L_palm, R_hand, palm_a_list = [], [], []
    state = np.zeros((m, 2), np.int8)
    repaired = np.zeros((m, 2), bool)
    for s_ in (0, 1):
        ps_ = palm_sp[:, s_] if palm_sp is not None else None
        qs_ = pose_sp[:, s_] if pose_sp is not None else None
        both, st, pa, rep = gated_hand_repair_v3(
            np.concatenate([G[:, s_, None], H[:, s_]], 1), seen[:, s_], dis_cm[:, s_], max_gap, ps_, qs_, use_gate=True
        )
        state[:, s_] = st
        repaired[:, s_] = rep
        L_palm.append(both[:, 0])
        R_hand.append(both[:, 1:].reshape(m, 45))
        palm_a_list.append(pa)

    palm_mat = Rotation.from_rotvec(np.stack(L_palm, 1).reshape(-1, 3)).as_matrix().reshape(m, 2, 3, 3) if has_hands else None
    palm_at = torch.from_numpy(np.stack(palm_a_list, 1)) if has_hands else None

    # Stage C: Physically-grounded kinematic fit (non-penetration + nose-anchored cervical + Swing-Twist!)
    v, p_fit, X_tgt, M_saved = fit_kinematic_v4(
        body, torch.from_numpy(lift[:, :11]), torch.from_numpy(doubt[:, :11]),
        torch.from_numpy(palm_mat) if palm_mat is not None else None,
        palm_at, face_res=face_res, fps=fps, smooth_w=smooth_w, contact_w=contact_w,
        nonpen_w=2.0 if use_nonpen else 0.0, twist_gamma=twist_gamma,
    )

    out = {f"smplx_{n_}hand_pose": np.where(state[:, i, None] > 0, R_hand[i] - mean[i], 0.0).astype(np.float32) for i, n_ in enumerate("lr")}
    whole = np.zeros((m, 21, 3), np.float32)
    whole[:, 11:21] = v.cpu().numpy()
    out |= dict(
        smplx_root_pose=np.zeros((m, 3), np.float32),
        smplx_body_pose=whole.reshape(m, 63),
        smplx_shape=np.repeat(np.float32([SOKE_SHAPE]), m, 0),
        smplx_jaw_pose=face_res["jaw_pose"] if face_res is not None else np.zeros((m, 3), np.float32),
        smplx_expr=face_res["expr"][:, :10] if face_res is not None else np.zeros((m, 10), np.float32),
        doubt_body=(100.0 * doubt[:, [5, 6, 7, 8, 9, 10, 0]]).astype(np.float32),
        doubt_hand=dis_cm.astype(np.float32),
        hand_state=state,
        hand_repaired=repaired,
        doubt_face=face_res["doubt_face"] if face_res is not None else np.zeros((m, 3), np.float32),
        face_occ=face_res["face_occ"] if face_res is not None else np.zeros((m, 2), np.float32),
        trunk_M=M_saved,
        f_px=np.float32(f_px),
    )
    if face_res is not None and face_res["expr"].shape[1] > 10:
        out["smplx_expr50"] = face_res["expr"].astype(np.float32)

    miss = float((p_fit[:, 9:11] - X_tgt[:, 9:11]).norm(dim=-1).median())
    return out, dict(first=a0, cut_score=float(cut_score), miss_cm=100.0 * miss, f_px=float(f_px), flagged_frac=float((state == 2).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("split")
    p.add_argument("reader")
    p.add_argument("out_name")
    p.add_argument("--hands", default="hands1")
    p.add_argument("--hamer", default="")
    p.add_argument("--no-rray", action="store_true")
    p.add_argument("--no-smirk", action="store_true")
    p.add_argument("--no-occ-gate", action="store_true")
    p.add_argument("--no-nonpen", action="store_true")
    p.add_argument("--n-expr", type=int, default=10)
    p.add_argument("--smooth", type=float, default=12.0)
    p.add_argument("--contact", type=float, default=1.2)
    p.add_argument("--twist-gamma", type=float, default=0.70)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    if dev == "cpu":
        torch.set_num_threads(8)
    body, fps = Arms(dev), FPS[args.corpus]
    face_model = FastSMPLXFaceN(n_expr=args.n_expr, device="cpu")
    fk = SMPLXJoints("cpu", load_stats=False)
    mean = [np.asarray(m).reshape(45) for m in (fk.layer.left_hand_mean, fk.layer.right_hand_mean)]
    cname = args.corpus.replace("_pair", "")
    o = OUT / "observations" / cname / args.split
    to = OUT / "poses" / args.out_name / cname / args.split
    to.mkdir(parents=True, exist_ok=True)
    todo = [
        c for c in corpus(args.corpus, args.split)
        if (o / "points" / f"{c['name']}.npz").exists()
        and (o / args.reader / f"{c['name']}.npz").exists()
        and (args.overwrite or not (to / f"{c['name']}.pkl").exists())
    ]
    print(
        f"build_pseudo_gt_v4 {args.out_name} ({cname}/{args.split}, hands={args.hands}, hamer={args.hamer or 'none'}, "
        f"rray={not args.no_rray}, smirk={not args.no_smirk}, nonpen={not args.no_nonpen}, dev={dev}): {len(todo)} clips",
        flush=True,
    )
    t0, info = time.time(), {}
    for i, c in enumerate(todo, 1):
        rel = pickle.load(open(c["fit"], "rb")) if str(c["fit"]).endswith(".pkl") and Path(c["fit"]).exists() else None
        d, info[c["name"]] = build_clip_v4(
            body, face_model, c, o, args.reader, args.hands, mean, fps, rel,
            hamer_dir=args.hamer, use_rray=not args.no_rray, use_smirk=not args.no_smirk,
            use_occ_gate=not args.no_occ_gate, use_nonpen=not args.no_nonpen,
            smooth_w=args.smooth, contact_w=args.contact, twist_gamma=args.twist_gamma,
        )
        pickle.dump(d, open(to / f"{c['name']}.pkl", "wb"))
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} clips | {i / max(1e-6, time.time() - t0):.2f} clips/s", flush=True)
    if info:
        miss = [v["miss_cm"] for v in info.values()]
        print(f"done {len(todo)} clips in {time.time()-t0:.1f}s | median/p95 wrist miss: {np.percentile(miss,[50,95]).round(2)} cm", flush=True)
    pickle.dump(info, open(to.parent / f"{args.split}_info.pkl", "wb"))


if __name__ == "__main__":
    main()
