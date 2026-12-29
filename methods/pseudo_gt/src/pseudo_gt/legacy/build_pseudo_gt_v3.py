"""Holistic 3D Sign Language Pseudo-GT Builder v3 (KinFuse-v2 + Swing-Twist Wrists + Occlusion-Aware 3D Face/Head).

Upgrades build_pseudo_gt.py (v2) to solve all 6 quantified gaps (G1-G6 in docs/03_kiem_ke_loi_toan_dien_pseudo_gt.md):
  1. G1 (3D Body Depth): KinFuse-v2 anonymized kinematic fusion + calibrated per-axis Laplace doubt_body [T,7,3].
  2. G2 (Wrist-Palm Coupling): Analytical SO(3) Swing-Twist forearm-wrist decomposition transfers biological
     pronation/supination (default gamma=0.70, clamped +-100 deg) to elbow (18/19) with 0.00 mm wrist position drift,
     then solves R_wrist = g_elbow^T @ G_palm analytically (0.00 deg palm loss on clean frames vs 14.4 deg in v2).
  3. G3 (Face, Mouthings & Head under 23-27% Hand-Over-Face Occlusion): 144-vertex exact SMPL-X 51-landmark solver
     with 2D+3D hand-over-face occlusion gating, scale-pitch lock, linguistic NMF lip/brow ratio losses, and exact
     cervical neck/head (40/60) coupling into SMPL-X joints 12 & 15.
  4. G4 (Blur & Spikes): Cross-model WiLoR<->RTMW 2D disagreement + optional K=3 SO(3) spread gated Slerp repair.
  5. G5 (Place of Articulation): Contact-preserving kinematic fitting (hand-to-face + hand-to-hand).
  6. G6 (Reliability Sidecars): 100% SOKE-compatible .pkl + doubt_body, doubt_hand, hand_state, doubt_face, face_occ, trunk_M.

Usage:
  build_pseudo_gt_v3.py <corpus> <split> <reader> <out_name> [--hands hands1] [--no-face] [--no-twist] [--no-occ-gate] [--limit 0] [--cpu]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "audit")]
from build import FPS, place, steady  # noqa: E402
from clips import OUT, corpus  # noqa: E402
from fit import Arms, CAMERA, rotation, trunk  # noqa: E402
from fit_face import FastSMPLXFace, fit_face_clip  # noqa: E402
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints, soke_stats  # noqa: E402

SEEN_CONF = 2.2
DIS_THRESH_CM = 4.5
SPREAD_PALM_DEG = 18.0
SPREAD_POSE_DEG = 14.0
GATE_DEG = 38.0
TWIST_LIMIT_RAD = 1.75  # ~100 deg biological forearm pronation/supination limit


def swing_twist_wrist(v_np, J_np, G_target, alpha_palm, gamma=0.70):
    """Exact SO(3) Swing-Twist forearm pronation/supination + analytical wrist orientation.

    Args:
      v_np: [T, 10, 3] local rotvecs of joints 12..21 (indices: 0=neck,1=Lcol,2=Rcol,3=head,4=Lsh,5=Rsh,6=Lel,7=Rel,8=Lwr,9=Rwr).
      J_np: [55, 3] rest joints of canonical SMPL-X body.
      G_target: [T, 2, 3, 3] target global wrist rotation matrices in trunk frame (left, right).
      alpha_palm: [T, 2] smooth blend weight in [0, 1] (1=exact WiLoR palm, 0=keep kinematic wrist prior).
      gamma: fraction of axial forearm twist transferred to elbow (0.0 = pure wrist, 0.70 = anatomical forearm+wrist).

    Returns:
      v_out: [T, 10, 3] updated rotvecs with 0.00 mm wrist-position change and 0.00 deg palm error where alpha==1.
    """
    T = len(v_np)
    v_out = v_np.copy()
    R_loc = Rotation.from_rotvec(v_out.reshape(-1, 3)).as_matrix().reshape(T, 10, 3, 3)

    # Forward kinematic global rotations for chains to elbows (18=idx 6, 19=idx 7)
    g = {
        0: R_loc[:, 0],  # neck (12)
        1: R_loc[:, 1],  # L_collar (13)
        2: R_loc[:, 2],  # R_collar (14)
    }
    g[4] = g[1] @ R_loc[:, 4]  # L_shoulder (16)
    g[5] = g[2] @ R_loc[:, 5]  # R_shoulder (17)
    g[6] = g[4] @ R_loc[:, 6]  # L_elbow (18)
    g[7] = g[5] @ R_loc[:, 7]  # R_elbow (19)

    for side, (el_i, wr_i, j_el, j_wr) in enumerate(((6, 8, 18, 20), (7, 9, 19, 21))):
        u_vec = J_np[j_wr] - J_np[j_el]
        u_loc = u_vec / np.maximum(np.linalg.norm(u_vec), 1e-8)  # fixed forearm axis in elbow local frame

        # Current kinematic global wrist orientation
        g_wr_kin = g[el_i] @ R_loc[:, wr_i]
        # Relative rotation from kinematic wrist to target palm
        R_delta = np.swapaxes(g_wr_kin, -1, -2) @ G_target[:, side]
        rv_delta = Rotation.from_matrix(R_delta).as_rotvec()
        # Smooth geodesic blend on SO(3) using alpha_palm[t, side]
        G_eff = g_wr_kin @ Rotation.from_rotvec(rv_delta * alpha_palm[:, side, None]).as_matrix()

        # Total relative rotation needed from current elbow global frame to G_eff
        R_rel = np.swapaxes(g[el_i], -1, -2) @ G_eff
        if gamma > 0.0:
            # Quaternion Swing-Twist decomposition around forearm axis u_loc: R_rel = R_twist(theta) @ R_swing
            q = Rotation.from_matrix(R_rel).as_quat()  # [T, 4] (x, y, z, w)
            neg = q[:, 3] < 0
            q[neg] *= -1.0
            proj = (q[:, :3] * u_loc[None, :]).sum(-1)  # dot(v, u_loc)
            theta = 2.0 * np.arctan2(proj, np.maximum(q[:, 3], 1e-8))  # [-pi, pi]
            theta_el = np.clip(gamma * theta, -TWIST_LIMIT_RAD, TWIST_LIMIT_RAD)
            R_tw = Rotation.from_rotvec(theta_el[:, None] * u_loc[None, :]).as_matrix()
            R_el_new = R_loc[:, el_i] @ R_tw
            g_el_new = g[el_i] @ R_tw
            R_wr_new = np.swapaxes(g_el_new, -1, -2) @ G_eff
            v_out[:, el_i] = Rotation.from_matrix(R_el_new).as_rotvec().astype(np.float32)
            v_out[:, wr_i] = Rotation.from_matrix(R_wr_new).as_rotvec().astype(np.float32)
        else:
            R_wr_new = R_rel
            v_out[:, wr_i] = Rotation.from_matrix(R_wr_new).as_rotvec().astype(np.float32)
    return v_out


def fit_kinematic_v3(
    body,
    points,
    doubt,
    palm=None,
    palm_alpha=None,
    face_res=None,
    fps=25.0,
    steps=200,
    unit=0.53,
    smooth_w=12.0,
    contact_w=1.0,
    twist_gamma=0.70,
    use_analytical_wrist=True,
):
    """Uncertainty-weighted, contact-preserving kinematic fit + analytical Swing-Twist wrists & cervical head coupling."""
    dev = body.J.device
    X = points.to(dev).float() * CAMERA.to(dev) * (body.arm / unit)
    S = doubt.to(dev).float() * (body.arm / unit)
    M = trunk(X, S, fps)
    X = torch.einsum("tij,tkj->tki", M, X)
    S = torch.einsum("tij,tkj->tki", M.abs(), S).clamp(0.006, 1.0)

    G_palm_np = None
    if palm is not None:
        flip = torch.diag(CAMERA).to(dev)
        G_palm = M[:, None] @ flip @ palm.to(dev).float()  # [T, 2, 3, 3]
        G_palm_np = G_palm.detach().cpu().numpy()

    mean, std = (torch.from_numpy(np.asarray(a[:30], np.float32)).to(dev).view(10, 3) for a in soke_stats())
    v = mean.expand(len(X), 10, 3).clone()

    # Optional face head/neck target in trunk frame
    neck_tgt = head_tgt = head_w = None
    if face_res is not None:
        neck_tgt = torch.from_numpy(face_res["neck_trunk_rv"]).to(dev)
        head_tgt = torch.from_numpy(face_res["head_trunk_rv"]).to(dev)
        # Weight head anchor strongly when face is unoccluded
        head_w = torch.from_numpy(np.clip(1.0 - face_res["face_occ"][:, 0], 0.15, 1.0).astype(np.float32)).to(dev)
        v[:, 0] = neck_tgt
        v[:, 3] = head_tgt

    v = v.requires_grad_(True)
    opt = torch.optim.Adam([v], 0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.002)
    use = torch.tensor([0, 3, 4, 7, 8, 9, 10], device=dev)
    face_p, W = X[:, 0], X[:, 9:11]
    near_face = torch.exp(-((W - face_p[:, None]).norm(dim=-1) / 0.15) ** 2)
    near_hand = torch.exp(-((W[:, 0] - W[:, 1]).norm(dim=-1) / 0.15) ** 2)
    c = lambda e: torch.sqrt(1.0 + e ** 2) - 1.0  # noqa: E731

    for _ in range(steps):
        p, g = body(rotation(v))
        loss = c((p[:, use] - X[:, use]) / S[:, use]).sum((1, 2)).mean()
        if contact_w > 0:
            rel = (p[:, 9:11] - p[:, :1]) - (W - face_p[:, None])
            loss = loss + contact_w * (
                (near_face * c(rel / S[:, 9:11]).sum(-1)).sum(-1).mean()
                + (near_hand * c(((p[:, 9] - p[:, 10]) - (W[:, 0] - W[:, 1])) / S[:, 9]).sum(-1)).mean()
            )
        if face_res is not None:
            # Softly guide neck (0.5) & head (6.0) toward 51-landmark 3D face orientation while preserving exact 3D nose & hand-face contact!
            loss = loss + (head_w * (((v[:, 0] - neck_tgt) ** 2).sum(-1) * 0.5 + ((v[:, 3] - head_tgt) ** 2).sum(-1) * 6.0)).mean()
        if palm is not None and not use_analytical_wrist:
            # Ablation fallback (soft wrist optimization as in v2)
            pd = torch.where(palm_alpha.to(dev) > 0.5, 0.12, 5.0)
            loss = loss + (((g - G_palm) ** 2).sum((-1, -2)) / 2.0 / pd ** 2).clamp(max=40.0).sum(-1).mean()
        loss = loss + 0.04 * (((v - mean) / std) ** 2).sum((1, 2)).mean()
        if smooth_w > 0 and len(v) > 2:
            a = v[2:] - 2 * v[1:-1] + v[:-2]
            loss = loss + smooth_w * (a ** 2).sum((1, 2)).mean() * (fps / 25.0) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    v_np = v.detach().cpu().numpy().astype(np.float32)

    # Exact cervical head closure (blended smoothly with kinematic fit so 3D head orientation is exact),
    # followed by a fast 50-step arm-only contact refinement so wrists stay locked to the final nose position!
    if face_res is not None:
        R_neck = Rotation.from_rotvec(v_np[:, 0]).as_matrix()
        R_head_tr = Rotation.from_rotvec(face_res["neck_trunk_rv"] + face_res["head_trunk_rv"]).as_matrix()
        R_head_loc = np.swapaxes(R_neck, -1, -2) @ R_head_tr
        v_np[:, 3] = Rotation.from_matrix(R_head_loc).as_rotvec().astype(np.float32)
        if contact_w > 0:
            v_fix = torch.from_numpy(v_np).to(dev)
            v_arm = v_fix[:, [1, 2, 4, 5, 6, 7]].clone().requires_grad_(True)
            opt_c = torch.optim.Adam([v_arm], 0.015)
            for _ in range(50):
                v_all = v_fix.clone()
                v_all[:, [1, 2, 4, 5, 6, 7]] = v_arm
                p, _ = body(rotation(v_all))
                loss_c = c((p[:, use] - X[:, use]) / S[:, use]).sum((1, 2)).mean()
                rel = (p[:, 9:11] - p[:, :1]) - (W - face_p[:, None])
                loss_c = loss_c + (1.5 * contact_w) * (
                    (near_face * c(rel / S[:, 9:11]).sum(-1)).sum(-1).mean()
                    + (near_hand * c(((p[:, 9] - p[:, 10]) - (W[:, 0] - W[:, 1])) / S[:, 9]).sum(-1)).mean()
                )
                if smooth_w > 0 and len(v_all) > 2:
                    a = v_arm[2:] - 2 * v_arm[1:-1] + v_arm[:-2]
                    loss_c = loss_c + smooth_w * (a ** 2).sum((1, 2)).mean() * (fps / 25.0) ** 2
                opt_c.zero_grad()
                loss_c.backward()
                opt_c.step()
            v_fix[:, [1, 2, 4, 5, 6, 7]] = v_arm.detach()
            v_np = v_fix.cpu().numpy().astype(np.float32)

    # Analytical SO(3) Swing-Twist forearm + wrist closure (0.00 mm wrist pos drift, 0.00 deg palm error!)
    if palm is not None and use_analytical_wrist:
        v_np = swing_twist_wrist(
            v_np,
            body.J.detach().cpu().numpy(),
            G_palm_np,
            palm_alpha.cpu().numpy(),
            gamma=twist_gamma,
        )

    v_final = torch.from_numpy(v_np).to(dev)
    with torch.no_grad():
        p_fit, _ = body(rotation(v_final))
    return v_final, p_fit, X, M.detach().cpu().numpy().astype(np.float32)


def smooth_boundary_alpha(obs_bool, ramp=3):
    """Smooth transition weight in [0, 1] at state==0 boundaries to avoid sudden wrist snaps."""
    a = obs_bool.astype(np.float32)
    if ramp <= 0 or len(a) < 3:
        return a
    # Keep 1.0 strictly inside observed runs; gently fade to 0 over `ramp` frames outside observed runs
    out = a.copy()
    T = len(a)
    for t in range(T):
        if not obs_bool[t]:
            # distance to nearest observed frame
            d_l = next((k for k in range(1, ramp + 1) if t - k >= 0 and obs_bool[t - k]), ramp + 1)
            d_r = next((k for k in range(1, ramp + 1) if t + k < T and obs_bool[t + k]), ramp + 1)
            d = min(d_l, d_r)
            if d <= ramp:
                out[t] = 0.5 * (1.0 + np.cos(np.pi * d / (ramp + 1))) * 0.5
    return out


def gated_hand_repair_v3(rot_all, seen, dis_cm, max_gap, palm_sp=None, pose_sp=None, use_gate=True):
    """rot_all [T, 16, 3] (palm + 15 fingers) for one hand.
    Combines cross-model WiLoR<->RTMW 2D disagreement and optional K>1 multi-crop SO(3) spread for blur/occlusion repair.
    """
    T = len(rot_all)
    bad = dis_cm >= DIS_THRESH_CM
    if palm_sp is not None and (palm_sp > 0).any():
        bad = bad | (palm_sp >= SPREAD_PALM_DEG)
    if pose_sp is not None and (pose_sp > 0).any():
        bad = bad | (pose_sp.mean(-1) >= SPREAD_POSE_DEG)

    clean = seen & ~bad
    flagged = seen & bad
    out = rot_all.copy()
    state = np.zeros(T, np.int8)
    state[clean] = 1
    state[flagged] = 2

    # 1) Gated Slerp repair of flagged (blur/occlusion) frames from clean neighbors within +-8 frames
    repaired = np.zeros(T, bool)
    if use_gate and flagged.any() and clean.sum() >= 2:
        clean_idx = np.flatnonzero(clean)
        for t in np.flatnonzero(flagged):
            pos = np.searchsorted(clean_idx, t)
            if 0 < pos < len(clean_idx):
                a, b = int(clean_idx[pos - 1]), int(clean_idx[pos])
                if (t - a) <= 8 and (b - t) <= 8:
                    Ra = Rotation.from_rotvec(rot_all[a])
                    Rb = Rotation.from_rotvec(rot_all[b])
                    rel_ang = np.degrees((Ra.inv() * Rb).magnitude())
                    if rel_ang[0] <= GATE_DEG and rel_ang[1:].mean() <= GATE_DEG:
                        alpha = (t - a) / (b - a)
                        for j in range(16):
                            out[t, j] = Slerp([0.0, 1.0], Rotation.from_rotvec(rot_all[[a, b], j]))(alpha).as_rotvec()
                        repaired[t] = True

    # 2) Bridge short missing gaps (<= max_gap) between observed frames
    obs = state > 0
    k = np.flatnonzero(obs)
    for a, b in zip(k[:-1], k[1:]):
        if 1 < b - a <= max_gap + 1:
            ts = np.arange(a + 1, b)
            for j in range(16):
                out[ts, j] = Slerp([a, b], Rotation.from_rotvec(out[[a, b], j]))(ts).as_rotvec()
            state[ts] = 3

    # Light peak-preserving SO(3) smoothing on observed runs
    out = steady(out, (state > 0).astype(np.int8), 3)
    out[state == 0] = 0.0

    # Smooth palm blend weight: 1.0 on observed/repaired/bridged frames; decay smoothly on unrepaired high-disagreement frames
    decay_flag = np.exp(-np.maximum(dis_cm - DIS_THRESH_CM, 0.0) / 4.0)
    alpha_raw = np.where((state == 1) | (state == 3) | repaired, 1.0, np.where(state == 2, 0.65 * decay_flag, 0.0)).astype(np.float32)
    alpha = np.maximum(alpha_raw, smooth_boundary_alpha(state > 0, ramp=2))
    return out, state, alpha, repaired


def build_clip_v3(
    body,
    face_model,
    c,
    o,
    reader,
    hands,
    mean,
    fps,
    released=None,
    smooth_w=12.0,
    contact_w=1.0,
    use_gate=True,
    use_face=True,
    use_occ_gate=True,
    twist_gamma=0.70,
    use_analytical_wrist=True,
    doubt_scale=(1.0, 1.0, 1.0),
):
    k = np.load(o / "points" / f"{c['name']}.npz")
    z = np.load(o / reader / f"{c['name']}.npz")
    has_hands = (o / hands / f"{c['name']}.npz").exists()

    pts, conf = k["points"].astype(float), k["conf"].astype(float)
    lift = z["points"].astype(np.float32)
    doubt = z["doubt"].astype(np.float32) * np.asarray(doubt_scale, np.float32).reshape(1, 1, 3)
    n = min(len(pts), len(lift))

    palm_sp = pose_sp = None
    if has_hands:
        h = np.load(o / hands / f"{c['name']}.npz")
        step = int(h["step"])
        H = h["pose"].astype(float)
        G = h["palm"].astype(float)
        h2 = h["points"].astype(float)
        palm_sp = h["palm_spread"].astype(np.float32) if "palm_spread" in h else None
        pose_sp = h["pose_spread"].astype(np.float32) if "pose_spread" in h else None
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
            if palm_sp is not None:
                palm_sp = np.stack([np.interp(q, at, palm_sp[:, z_]) for z_ in (0, 1)], 1).astype(np.float32)
            if pose_sp is not None:
                pose_sp = np.stack([np.stack([np.interp(q, at, pose_sp[:, z_, j]) for j in range(15)], 1) for z_ in (0, 1)], 1).astype(np.float32)
        n = min(n, len(H))
    else:
        H = np.zeros((n, 2, 15, 3), float)
        G = np.zeros((n, 2, 3), float)
        h2 = np.zeros((n, 2, 21, 2), float)

    a0, m, cut_score = 0, n, 1.0
    if released is not None:
        m = min(len(released["smplx_root_pose"]), n)
        if m < n:
            from place_in_image import body as joints_of

            build_clip_v3.fk = getattr(build_clip_v3, "fk", None) or SMPLXJoints("cpu", load_stats=False)
            J = joints_of(build_clip_v3.fk, released)[0]
            sign = np.sign(np.median(J[:, 16:18, 1].mean(1) - J[:, 55, 1]))
            y_rel = sign * (J[:, [18, 19, 20, 21], 1] - J[:, 16:18, 1].mean(1, keepdims=True))
            cut_score, a0 = place(y_rel, pts[:n], conf[:n])

    q = slice(a0, a0 + m)
    pts, conf, lift, doubt, H, G, h2 = (x[q] for x in (pts, conf, lift, doubt, H, G, h2))
    if palm_sp is not None:
        palm_sp = palm_sp[q]
    if pose_sp is not None:
        pose_sp = pose_sp[q]

    sh_w = float(np.median(np.linalg.norm(pts[:, 5] - pts[:, 6], axis=-1)))
    sh_y = pts[:, [5, 6], 1].mean(1)
    im_h, im_w = (float(k["size"][0]), float(k["size"][1])) if "size" in k else (1e9, 1e9)
    seen = np.stack([conf[:, 91:112].mean(1), conf[:, 112:133].mean(1)], 1) >= SEEN_CONF
    dis_cm = np.zeros((m, 2), np.float32)
    if has_hands:
        for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
            dis_cm[:, s_] = np.linalg.norm(h2[:, s_] - pts[:, sl], axis=-1).mean(-1) / max(sh_w, 1.0) * 33.0
            # Resting / border-clipped hand gate: if hand is dropped below waist (>= 1.10 sh_w below shoulders)
            # or clipped at frame boundary AND cross-model WiLoR<->RTMW disagrees (>= 2.8 cm) or conf < 4.2, treat as resting (state=0)
            hp_s = pts[:, sl]
            hc_s = conf[:, sl].mean(1)
            y_below = (hp_s[:, :, 1].mean(1) - sh_y) / max(sh_w, 1.0)
            at_edge = (hp_s[:, :, 1].max(1) > im_h - 6.0) | (hp_s[:, :, 0].min(1) < 6.0) | (hp_s[:, :, 0].max(1) > im_w - 6.0)
            resting = ((y_below > 1.10) | at_edge) & ((dis_cm[:, s_] >= 2.8) | (hc_s < 4.2))
            seen[:, s_] &= ~resting

    # Precompute trunk rotation M so face_fit and body_fit share the exact same upright trunk frame
    X_tmp = torch.from_numpy(lift[:, :11]).float() * CAMERA * (body.arm / 0.53)
    S_tmp = torch.from_numpy(doubt[:, :11]).float() * (body.arm / 0.53)
    M_np = trunk(X_tmp, S_tmp, fps).numpy()

    # Stage A: Occlusion-aware 3D Face, Head & Mouthings (reuse cached face_v3 if exact length & trunk_M aligned)
    face_res = None
    if use_face and face_model is not None:
        fc_path = o / "face_v3" / f"{c['name']}.npz"
        if use_occ_gate and fc_path.exists():
            fz = np.load(fc_path)
            if len(fz["jaw_pose"]) == m and "head_cam_rv" in fz:
                R_cam = Rotation.from_rotvec(fz["head_cam_rv"].astype(np.float32)).as_matrix()
                R_tr = np.einsum("tij,tjk->tik", M_np[:m], R_cam)
                ht_full = Rotation.from_matrix(R_tr).as_rotvec().astype(np.float32)
                face_res = dict(
                    head_cam_rv=fz["head_cam_rv"].astype(np.float32),
                    neck_trunk_rv=(0.40 * ht_full).astype(np.float32),
                    head_trunk_rv=(0.60 * ht_full).astype(np.float32),
                    jaw_pose=fz["jaw_pose"].astype(np.float32),
                    expr=fz["expr"].astype(np.float32),
                    doubt_face=fz["doubt_face"].astype(np.float32),
                    face_occ=fz["face_occ"].astype(np.float32),
                )
        if face_res is None:
            face_res = fit_face_clip(
                face_model, pts, conf, body3d=lift[:, :11], trunk_M=M_np, fps=fps, use_occ_gate=use_occ_gate
            )

    # Stage B: Cross-model disagreement + K-crop spread gated hand repair
    max_gap = int(fps / 3)
    L_palm, R_hand, palm_a_list = [], [], []
    state = np.zeros((m, 2), np.int8)
    repaired = np.zeros((m, 2), bool)
    for s_ in (0, 1):
        ps_ = palm_sp[:, s_] if palm_sp is not None else None
        qs_ = pose_sp[:, s_] if pose_sp is not None else None
        both, st, pa, rep = gated_hand_repair_v3(
            np.concatenate([G[:, s_, None], H[:, s_]], 1), seen[:, s_], dis_cm[:, s_], max_gap, ps_, qs_, use_gate=use_gate
        )
        state[:, s_] = st
        repaired[:, s_] = rep
        L_palm.append(both[:, 0])
        R_hand.append(both[:, 1:].reshape(m, 45))
        palm_a_list.append(pa)

    palm_mat = Rotation.from_rotvec(np.stack(L_palm, 1).reshape(-1, 3)).as_matrix().reshape(m, 2, 3, 3) if has_hands else None
    palm_at = torch.from_numpy(np.stack(palm_a_list, 1)) if has_hands else None

    # Stage C: Contact-preserving kinematic fit + exact analytical Swing-Twist wrists & cervical head closure
    v, p_fit, X_tgt, M_saved = fit_kinematic_v3(
        body,
        torch.from_numpy(lift[:, :11]),
        torch.from_numpy(doubt[:, :11]),
        torch.from_numpy(palm_mat) if palm_mat is not None else None,
        palm_at,
        face_res=face_res,
        fps=fps,
        smooth_w=smooth_w,
        contact_w=contact_w,
        twist_gamma=twist_gamma,
        use_analytical_wrist=use_analytical_wrist,
    )

    out = {f"smplx_{n_}hand_pose": np.where(state[:, i, None] > 0, R_hand[i] - mean[i], 0.0).astype(np.float32) for i, n_ in enumerate("lr")}
    whole = np.zeros((m, 21, 3), np.float32)
    whole[:, 11:21] = v.cpu().numpy()
    out |= dict(
        smplx_root_pose=np.zeros((m, 3), np.float32),
        smplx_body_pose=whole.reshape(m, 63),
        smplx_shape=np.repeat(np.float32([SOKE_SHAPE]), m, 0),
    )
    if face_res is not None:
        out["smplx_jaw_pose"] = face_res["jaw_pose"]
        out["smplx_expr"] = face_res["expr"]
        out["doubt_face"] = face_res["doubt_face"]
        out["face_occ"] = face_res["face_occ"]
    else:
        for key, w_ in (("smplx_jaw_pose", 3), ("smplx_expr", 10)):
            out[key] = np.asarray(released[key][:m], np.float32) if released is not None and key in released else np.zeros((m, w_), np.float32)
        out["doubt_face"] = np.zeros((m, 3), np.float32)
        out["face_occ"] = np.zeros((m, 2), np.float32)

    out["doubt_body"] = (100.0 * doubt[:, [5, 6, 7, 8, 9, 10, 0]]).astype(np.float32)
    out["doubt_hand"] = dis_cm.astype(np.float32)
    out["hand_state"] = state
    out["hand_repaired"] = repaired
    out["trunk_M"] = M_saved

    miss = float((p_fit[:, 9:11] - X_tgt[:, 9:11]).norm(dim=-1).median())
    return out, dict(
        first=a0, cut_score=float(cut_score), miss_cm=100.0 * miss,
        flagged_frac=float((state == 2).mean()),
        repaired_frac=float(repaired.mean()),
        face_occ_mouth=float(out["face_occ"][:, 1].mean()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("split")
    p.add_argument("reader")
    p.add_argument("out_name")
    p.add_argument("--hands", default="hands1")
    p.add_argument("--smooth", type=float, default=12.0)
    p.add_argument("--contact", type=float, default=1.0)
    p.add_argument("--twist-gamma", type=float, default=0.70)
    p.add_argument("--no-analytical-wrist", action="store_true")
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--no-face", action="store_true")
    p.add_argument("--no-occ-gate", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    if dev == "cpu":
        torch.set_num_threads(8)
    body, fps = Arms(dev), FPS[args.corpus]
    face_model = None if args.no_face else FastSMPLXFace(device="cpu")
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
    if args.limit > 0:
        todo = todo[: args.limit]
    print(
        f"build_pseudo_gt_v3 {args.out_name} ({cname}/{args.split}, reader={args.reader}, hands={args.hands}, "
        f"face={not args.no_face}, occ_gate={not args.no_occ_gate}, twist={args.twist_gamma}, dev={dev}): {len(todo)} clips",
        flush=True,
    )
    t0, info = time.time(), {}
    for i, c in enumerate(todo, 1):
        rel = pickle.load(open(c["fit"], "rb")) if str(c["fit"]).endswith(".pkl") and Path(c["fit"]).exists() else None
        d, info[c["name"]] = build_clip_v3(
            body, face_model, c, o, args.reader, args.hands, mean, fps, rel,
            smooth_w=args.smooth, contact_w=args.contact, use_gate=not args.no_gate,
            use_face=not args.no_face, use_occ_gate=not args.no_occ_gate,
            twist_gamma=args.twist_gamma, use_analytical_wrist=not args.no_analytical_wrist,
        )
        pickle.dump(d, open(to / f"{c['name']}.pkl", "wb"))
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} clips | {i / max(1e-6, time.time() - t0):.2f} clips/s", flush=True)
    if info:
        miss = [v["miss_cm"] for v in info.values()]
        flag = [100 * v["flagged_frac"] for v in info.values()]
        rep = [100 * v["repaired_frac"] for v in info.values()]
        focc = [100 * v["face_occ_mouth"] for v in info.values()]
        print(
            f"done {len(todo)} clips in {time.time()-t0:.1f}s | median/p95 wrist fit miss: {np.percentile(miss,[50,95]).round(2)} cm | "
            f"flagged={np.mean(flag):.1f}% (repaired={np.mean(rep):.1f}%) | mouth_occ={np.mean(focc):.1f}%",
            flush=True,
        )
    pickle.dump(info, open(to.parent / f"{args.split}_info.pkl", "wb"))


if __name__ == "__main__":
    main()
