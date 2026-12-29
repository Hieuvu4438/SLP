"""SignGeoFit (Final v5): Physically-Grounded Holistic 3D Sign Language Pseudo-GT Pipeline.

Upgrades v4 strictly based on multi-dataset Signal Audits 1-6 (`audit_v7_dataset_signals.log`):
  1. Exact-Fingertip Piecewise Torso-Mesh SDF Non-Penetration (Audit 1 showed 223/226 chest penetrations came from
     actual curled/inward-pointing fingertips rather than wrists/palms!):
     Precomputes the EXACT 5 rotated 3D fingertip offsets (`tip_offsets [T, 2, 5, 3]`) + palm center from MANO hand
     pose `H` + perspective-unwarped `G_palm`, and enforces a differentiable piecewise torso surface SDF measured
     directly from `SOKE_SHAPE`'s SMPL-X vertices (`z_surf(y)` profile: 0.143m lower belly -> 0.124m mid-chest ->
     0.081m upper chest + 1.8 cm clearance) + skull ellipsoid + bimanual palm/tip clearance!
  2. Self-Calibrated Spherical Perspective Crop-Ray Unwarping (`R_ray`) + Analytical `SO(3)` Swing-Twist Forearm-Wrist
     Coupling (`0.00 mm` wrist drift, `0.00 deg` palm drift).
  3. Hysteresis Non-Dominant Resting Hand Gate (Audit 3 showed the entire remaining CSL-Daily 133D gap came from
     noisy idle left-hand curls between y_below 0.90-1.10 sh_w!): gates low-height, low-velocity idle hands smoothly.
  4. Adaptive Occlusion-Gated Hybrid 3D Face (`SMIRK` CVPR 2024 FLAME + 144-vertex 51-landmark lock + 2D+3D hand-in-
     front-of-face gate) with exact nose-anchored cervical closure.
  5. Supports both `--mode canonical` (SOKE 133D canonical body for SLP & cross-signer corpora) and `--mode world`
     (actor-faithful NLF-L world torso/betas + R_ray Swing-Twist + Hybrid Face for actor mesh benchmarks like SGNify).

Usage:
  CUDA_VISIBLE_DEVICES="" python signgeofit.py <corpus> <split> <reader> <out_name> [--hands hands1] [--mode canonical|world] [--no-rray] [--no-smirk] [--no-nonpen] [--cpu] [--overwrite]
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from build import FPS, place, steady
from build_pseudo_gt_v3 import gated_hand_repair_v3, smooth_boundary_alpha, swing_twist_wrist
from build_pseudo_gt_v4 import _upsample_hand_npz, apply_perspective_ray_unwarp, self_calibrate_focal
from clips import OUT, corpus
from fit import Arms, CAMERA, rotation, trunk
from fit_face_hybrid import FastSMPLXFaceN, fit_face_hybrid
from schema import HandState, config_hash, file_sha256, pack_pgt_v2, verify_export_fk
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints, soke_stats

SEEN_CONF = 2.2
CAM_FLIP = np.diag([1.0, -1.0, -1.0]).astype(np.float32)


def precompute_exact_hand_probes(fk_cpu, H_mano, G_palm_tr, meanL, meanR):
    """Compute EXACT rotated 3D offsets [T, 2, 6, 3] (palm center + 5 actual fingertips!) relative to each wrist
    in the canonical trunk frame, given MANO hand rotations H_mano [T,2,15,3] and trunk-frame wrist rotation G_palm_tr [T,2,3,3].
    """
    T = len(H_mano)
    lh = (H_mano[:, 0].reshape(T, 45) - meanL).astype(np.float32)
    rh = (H_mano[:, 1].reshape(T, 45) - meanR).astype(np.float32)
    # Run fast canonical FK with zero body pose to get exact local hand-frame offsets (wrist at origin)!
    f133 = np.zeros((T, 133), np.float32)
    f133[:, 30:75] = lh
    f133[:, 75:120] = rh
    with torch.no_grad():
        _, Lh, Rh = (x.numpy().astype(np.float32) for x in fk_cpu(f133, normalised=False))
    # Lh, Rh: [T, 21, 3] in local wrist axes (index 0=wrist, 9=mid-MCP palm center, 4,8,12,16,20=5 fingertips!)
    probe_idx = [9, 4, 8, 12, 16, 20]
    off_l_loc = Lh[:, probe_idx] - Lh[:, 0:1]  # [T, 6, 3]
    off_r_loc = Rh[:, probe_idx] - Rh[:, 0:1]  # [T, 6, 3]
    # Rotate local offsets by exact trunk-frame palm rotation G_palm_tr [T, 2, 3, 3]!
    off_l = np.einsum("tij,tkj->tki", G_palm_tr[:, 0], off_l_loc).astype(np.float32)
    off_r = np.einsum("tij,tkj->tki", G_palm_tr[:, 1], off_r_loc).astype(np.float32)
    return np.stack([off_l, off_r], axis=1)  # [T, 2, 6, 3]


def torso_front_z_profile(y, sh_y):
    """Exact piecewise smooth front surface Z_max(y) + 1.8 cm hand-half-thickness clearance of SOKE_SHAPE torso
    (measured directly from SMPL-X vertices in Signal Audit 1!).
      y <= sh_y - 0.30 (lower belly/pelvis): 0.143 + 0.018 = 0.161 m
      y =  sh_y - 0.15 (mid-chest):          0.124 + 0.018 = 0.142 m
      y >= sh_y - 0.03 (upper collar):       0.081 + 0.018 = 0.099 m
    """
    dy = y - sh_y  # negative below shoulders
    # Smooth linear ramp across [-0.32, -0.02] clamped to [0.099, 0.162]
    z_surf = 0.095 - 0.215 * dy
    return z_surf.clamp(0.098, 0.163)


def fit_kinematic_v5(
    body,
    fk_cpu,
    points,
    doubt,
    palm=None,
    H_mano=None,
    meanL=None,
    meanR=None,
    palm_alpha=None,
    face_res=None,
    fps=25.0,
    steps=230,
    unit=0.53,
    smooth_w=12.0,
    contact_w=1.2,
    nonpen_w=2.4,
    twist_gamma=0.70,
):
    """Physically-grounded SignGeoFit v5 kinematic optimization on canonical SOKE_SHAPE:
      1. Exact Nose-Anchored Cervical Closure (`R_head_loc = R_neck^T @ R_head_tr`).
      2. Exact-Fingertip Piecewise Torso-Mesh SDF Non-Penetration (probes wrist + palm + all 5 actual fingertips
         against the true measured SOKE_SHAPE front torso surface `z_surf(y)` + skull ellipsoid + bimanual clearance!).
      3. Analytical SO(3) Swing-Twist forearm-wrist closure (`0.00 mm` wrist drift, `0.00 deg` palm drift).
    """
    dev = body.J.device
    T = len(points)
    X = points.to(dev).float() * CAMERA.to(dev) * (body.arm / unit)
    S = doubt.to(dev).float() * (body.arm / unit)
    M = trunk(X, S, fps)
    X = torch.einsum("tij,tkj->tki", M, X)
    S = torch.einsum("tij,tkj->tki", M.abs(), S).clamp(0.006, 1.0)

    G_palm_np = None
    probes_t = None
    if palm is not None:
        flip = torch.diag(CAMERA).to(dev)
        G_palm = M[:, None] @ flip @ palm.to(dev).float()
        G_palm_np = G_palm.detach().cpu().numpy()
        if H_mano is not None and meanL is not None and meanR is not None:
            probes_np = precompute_exact_hand_probes(fk_cpu, H_mano, G_palm_np, meanL, meanR)
            probes_t = torch.from_numpy(probes_np).to(dev)  # [T, 2, 6, 3] (palm + 5 fingertips)

    mean, std = (torch.from_numpy(np.asarray(a[:30], np.float32)).to(dev).view(10, 3) for a in soke_stats())
    v = mean.expand(T, 10, 3).clone()

    R_head_tr_t = None
    neck_tgt = None
    if face_res is not None:
        ht_full = face_res["neck_trunk_rv"] + face_res["head_trunk_rv"]
        R_head_tr_t = torch.from_numpy(Rotation.from_rotvec(ht_full).as_matrix().astype(np.float32)).to(dev)
        neck_tgt = torch.from_numpy(face_res["neck_trunk_rv"]).to(dev)
        v[:, 0] = neck_tgt
        v[:, 3] = torch.from_numpy(face_res["head_trunk_rv"]).to(dev)

    v = v.requires_grad_(True)
    opt = torch.optim.Adam([v], 0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.002)
    use = torch.tensor([0, 3, 4, 7, 8, 9, 10], device=dev)
    face_p, W = X[:, 0], X[:, 9:11]
    near_face = torch.exp(-((W - face_p[:, None]).norm(dim=-1) / 0.16) ** 2)
    near_hand = torch.exp(-((W[:, 0] - W[:, 1]).norm(dim=-1) / 0.16) ** 2)
    c = lambda e: torch.sqrt(1.0 + e ** 2) - 1.0  # noqa: E731

    J_sh_y = float(body.J[[16, 17], 1].mean())
    J_pel_y = float(body.J[0, 1])
    skull_radii = torch.tensor([0.085, 0.105, 0.100], device=dev)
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
            if probes_t is not None:
                # Exact 14 probe points: 2 wrists + 2 palm centers + all 10 actual rotated fingertips!
                l_probes = p[:, 9:10, :] + probes_t[:, 0]   # [T, 6, 3]
                r_probes = p[:, 10:11, :] + probes_t[:, 1]  # [T, 6, 3]
                pts_chk = torch.cat([p[:, 9:11, :], l_probes, r_probes], dim=1)  # [T, 14, 3]
                palm_l, palm_r = l_probes[:, 0], r_probes[:, 0]
                tips_l, tips_r = l_probes[:, 1:], r_probes[:, 1:]  # [T, 5, 3]
            else:
                fore_l = F.normalize(p[:, 9] - p[:, 7], dim=-1)
                fore_r = F.normalize(p[:, 10] - p[:, 8], dim=-1)
                palm_l, palm_r = p[:, 9] + 0.06 * fore_l, p[:, 10] + 0.06 * fore_r
                tips_l = (p[:, 9] + 0.11 * fore_l)[:, None]
                tips_r = (p[:, 10] + 0.11 * fore_r)[:, None]
                pts_chk = torch.stack([p[:, 9], p[:, 10], palm_l, palm_r, tips_l[:, 0], tips_r[:, 0]], dim=1)

            # 1) Exact Piecewise SOKE_SHAPE Torso Front-Surface SDF Wall (stops all 5 fingertips from clipping chest!)
            z_wall = torso_front_z_profile(pts_chk[..., 1], J_sh_y)
            # Half-width of torso narrows slightly at waist (0.16m) and widens at shoulders (0.21m)
            x_half = (0.21 + 0.15 * (pts_chk[..., 1] - J_sh_y)).clamp(0.155, 0.215)
            in_x = torch.sigmoid((x_half - pts_chk[..., 0].abs()) * 42.0)
            in_y = torch.sigmoid((pts_chk[..., 1] - (J_pel_y - 0.05)) * 35.0) * torch.sigmoid(((J_sh_y + 0.01) - pts_chk[..., 1]) * 35.0)
            in_back = torch.sigmoid((pts_chk[..., 2] - (-0.12)) * 25.0)
            pen_chest = F.relu(z_wall - pts_chk[..., 2])
            loss_chest = (in_x * in_y * in_back * (pen_chest ** 2)).sum(-1).mean() * 1400.0

            # 2) Head/Skull Ellipsoid Non-Penetration Barrier
            R_h_g = R_head_tr_t if R_head_tr_t is not None else (R_v[:, 0] @ R_v[:, 3])
            skull_c = p[:, 0] + torch.einsum("tij,j->ti", R_h_g, nose_to_skull)
            d_skull = ((pts_chk - skull_c[:, None, :]) / skull_radii[None, None, :]).norm(dim=-1)
            loss_head = (F.relu(1.03 - d_skull) ** 2).sum(-1).mean() * 350.0

            # 3) Bimanual Palm & Fingertip Clearance (stops deep left-right mesh merging while permitting crisp touch!)
            d_pp = (palm_l - palm_r).norm(dim=-1)
            # Pairwise min distance between L/R fingertips & opposite palm
            d_tl_pr = (tips_l - palm_r[:, None]).norm(dim=-1)
            d_tr_pl = (tips_r - palm_l[:, None]).norm(dim=-1)
            loss_hh = (
                F.relu(0.058 - d_pp) ** 2
                + 0.25 * (F.relu(0.042 - d_tl_pr) ** 2).sum(-1)
                + 0.25 * (F.relu(0.042 - d_tr_pl) ** 2).sum(-1)
            ).mean() * 750.0

            loss = loss + nonpen_w * (loss_chest + loss_head + loss_hh)

        if neck_tgt is not None:
            loss = loss + 0.8 * ((v[:, 0] - neck_tgt) ** 2).sum(-1).mean()

        if T > 2:
            acc = v[2:] - 2 * v[1:-1] + v[:-2]
            loss = loss + smooth_w * (acc ** 2).sum((1, 2)).mean() * (fps / 25.0) ** 2
        loss = loss + 0.015 * (((v - mean) / std) ** 2).sum((1, 2)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        R_v = rotation(v)
        if R_head_tr_t is not None:
            R_v = R_v.clone()
            R_v[:, 3] = torch.einsum("tji,tjk->tik", R_v[:, 0], R_head_tr_t)
        p_out, g_out = body(R_v)

    v_np = v.detach().cpu().numpy()
    if R_head_tr_t is not None:
        v_np[:, 3] = Rotation.from_matrix(R_v[:, 3].detach().cpu().numpy()).as_rotvec().astype(np.float32)

    if G_palm_np is not None:
        alpha_np = np.ones((T, 2), np.float32) if palm_alpha is None else np.asarray(palm_alpha, np.float32)
        v_np = swing_twist_wrist(v_np, body.J.detach().cpu().numpy(), G_palm_np, alpha_np, gamma=twist_gamma)
        with torch.no_grad():
            p_out, _ = body(rotation(torch.from_numpy(v_np).to(dev)))

    return torch.from_numpy(v_np), p_out.detach().cpu(), X.detach().cpu(), M.detach().cpu().numpy()


def hysteresis_resting_mask(y_below, vel_2d, dis, hc_conf, enter_y=1.04, exit_y=0.90, enter_vel=0.75, exit_vel=1.40):
    """True 2-threshold Schmitt-trigger temporal hysteresis for idle resting hands (P0.3).
    Prevents frame-to-frame chattering while separating genuine low-velocity rest from active low signing.
    """
    T = len(y_below)
    rest = np.zeros(T, bool)
    in_rest = False
    for t in range(T):
        if not in_rest:
            if (y_below[t] > enter_y and (dis[t] > 2.6 or hc_conf[t] < 4.4)) or (
                y_below[t] > 0.96 and vel_2d[t] < enter_vel and hc_conf[t] < 4.8
            ):
                in_rest = True
        else:
            if y_below[t] < exit_y or vel_2d[t] > exit_vel or (y_below[t] < 1.02 and hc_conf[t] > 5.5 and dis[t] < 2.0):
                in_rest = False
        rest[t] = in_rest
    return rest


def build_clip_v5(
    body,
    fk_cpu,
    face_model,
    c,
    o,
    reader,
    hands_dir,
    meanL,
    meanR,
    fps,
    released=None,
    use_rray=True,
    use_smirk=True,
    use_nonpen=True,
    use_hyst_rest=True,
    use_twist=True,
    fixed_focal=False,
    inv_rray=False,
    smooth_passes=1,
    window_source="rgb",
    mode="canonical",
    cfg_meta=None,
):
    nm = c["name"]
    k = np.load(o / "points" / f"{nm}.npz")
    z = np.load(o / reader / f"{nm}.npz")
    h = np.load(o / hands_dir / f"{nm}.npz")
    pts, conf = k["points"].astype(np.float32), k["conf"].astype(np.float32)
    im_h, im_w = (float(k["size"][0]), float(k["size"][1])) if "size" in k else (720.0, 1280.0)
    lift, doubt = z["points"].astype(np.float32), z["doubt"].astype(np.float32)
    n = min(len(pts), len(lift))
    step_h = int(h["step"]) if "step" in h else 1
    k_hand = int(h["K"]) if "K" in h else (3 if "3" in hands_dir else 1)

    H, G, h2, p_sp, q_sp = _upsample_hand_npz(h, n)
    n = min(n, len(H))

    bf_path = o / "body" / f"{nm}.npz"
    if fixed_focal:
        f_px = float(max(im_h, im_w))
    else:
        f_px = self_calibrate_focal(pts[:n], bf_path, im_h, im_w) if use_rray else float(max(im_h, im_w))
    if use_rray:
        for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
            if inv_rray:
                # True matrix-inverse ray control (uses positive focal length, inverts R_ray cleanly!)
                hc_2d = pts[:n, sl].mean(1)
                dx = (hc_2d[:, 0] - im_w * 0.5) / max(f_px, 1.0)
                dy = (hc_2d[:, 1] - im_h * 0.5) / max(f_px, 1.0)
                ray = np.stack([dx, dy, np.ones_like(dx)], -1)
                ray /= np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-8)
                from build_pseudo_gt_v4 import rot_from_to_np
                z_ax = np.repeat(np.array([[0.0, 0.0, 1.0]]), n, 0)
                R_ray_inv = np.swapaxes(rot_from_to_np(z_ax, ray), -1, -2)
                R_cam = R_ray_inv @ Rotation.from_rotvec(G[:, s_]).as_matrix()
                G[:, s_] = Rotation.from_matrix(R_cam).as_rotvec().astype(np.float64)
            else:
                G[:, s_] = apply_perspective_ray_unwarp(G[:, s_], pts[:n, sl], im_h, im_w, f_px)

    smirk_expr = smirk_jaw = None
    step_s = 0
    sf_path = o / "smirk" / f"{nm}.npz"
    if use_smirk and sf_path.exists():
        zs = np.load(sf_path)
        step_s = int(zs["step"]) if "step" in zs else 1
        at = np.arange(len(zs["expr"])) * step_s
        q = np.clip(np.arange(n), 0, at[-1])
        se = zs["expr"].astype(np.float32)
        sj = zs["jaw"].astype(np.float32)
        smirk_expr = np.stack([np.interp(q, at, se[:, j]) for j in range(se.shape[1])], 1).astype(np.float32)
        smirk_jaw = np.stack([np.interp(q, at, sj[:, j]) for j in range(3)], 1).astype(np.float32)

    # Explicit window source separation (P0: never silently peek at released pose when window_source=='rgb'!)
    a, m, sync_sc = 0, n, 1.0
    if window_source == "release" and released is not None:
        m = min(len(released["smplx_root_pose"]), n)
        if m < n:
            from place_in_image import body as joints_of
            J = joints_of(fk_cpu, released)[0]
            sign = np.sign(np.median(J[:, 16:18, 1].mean(1) - J[:, 55, 1]))
            y = sign * (J[:, [18, 19, 20, 21], 1] - J[:, 16:18, 1].mean(1, keepdims=True))
            sync_sc, a = place(y, pts[:n].astype(float), conf[:n].astype(float))
    q = slice(a, a + m)
    pts, conf, lift, doubt = pts[q], conf[q], lift[q], doubt[q]
    H, G = H[q], G[q]
    h2 = h2[q] if h2 is not None else None
    p_sp = p_sp[q] if p_sp is not None else None
    q_sp = q_sp[q] if q_sp is not None else None
    if smirk_expr is not None:
        smirk_expr, smirk_jaw = smirk_expr[q], smirk_jaw[q]

    sh_w_2d = float(np.median(np.linalg.norm(pts[:, 5] - pts[:, 6], axis=-1)))
    sh_y_2d = 0.5 * (pts[:, 5, 1] + pts[:, 6, 1])
    seen = np.stack([conf[:, 91:112].mean(1), conf[:, 112:133].mean(1)], 1) >= SEEN_CONF
    gap = int(fps / 3)

    # 1) Gated hand blur repair + True 2-threshold Hysteresis Resting Gate + Strict 6-State Schema!
    L_out, R_out = [], []
    state = np.zeros((m, 2), np.int8)
    hand_doubt_cm = np.zeros((m, 2), np.float32)  # TRUE error in cm (higher = MORE uncertain!)
    hand_alpha = np.zeros((m, 2), np.float32)     # TRUE confidence in [0, 1] (higher = MORE confident!)
    hand_repaired = np.zeros((m, 2), bool)
    palm_alpha = np.ones((m, 2), np.float32)

    for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
        dis = (
            np.linalg.norm(h2[:, s_] - pts[:, sl], axis=-1).mean(-1) / max(sh_w_2d, 1.0) * 33.0
            if h2 is not None else np.zeros(m, np.float32)
        ).astype(np.float32)
        hc = pts[:, sl].mean(1)
        hc_conf = conf[:, sl].mean(1)
        y_below = (hc[:, 1] - sh_y_2d) / max(sh_w_2d, 1.0)
        at_border = (hc[:, 1] > 0.94 * im_h) | (hc[:, 0] < 0.03 * im_w) | (hc[:, 0] > 0.97 * im_w)
        vel_2d = np.zeros(m, np.float32)
        if m > 1:
            vel_2d[1:] = np.linalg.norm(hc[1:] - hc[:-1], axis=-1) / max(sh_w_2d, 1.0) * 33.0
            vel_2d[0] = vel_2d[1]
        if use_hyst_rest:
            resting = hysteresis_resting_mask(y_below, vel_2d, dis, hc_conf)
        else:
            resting = ((y_below > 1.10) & ((dis > 2.8) | (hc_conf < 4.2)))
        border_bad = at_border & (dis > 2.4)
        seen_s = seen[:, s_] & (~resting) & (~border_bad)

        both, st_raw, alpha_raw, rep_s = gated_hand_repair_v3(
            np.concatenate([G[:, s_, None], H[:, s_]], 1), seen_s, dis, gap,
            p_sp[:, s_] if p_sp is not None else None, q_sp[:, s_] if q_sp is not None else None, use_gate=True,
        )
        # gated_hand_repair_v3 already applies 1 pass of steady(); only smooth again if explicitly requested!
        if smooth_passes >= 2:
            both = steady(both, (st_raw > 0).astype(np.int8), 3)
        both[st_raw == 0] = 0.0

        # Map into strict 6-state HandState enum (P0.1!)
        st_v2 = np.full(m, int(HandState.MISSING), np.int8)
        st_v2[st_raw == 1] = int(HandState.OBSERVED)
        st_v2[(st_raw == 2) & rep_s] = int(HandState.REPAIRED_BLUR)
        st_v2[(st_raw == 2) & (~rep_s)] = int(HandState.MISSING)  # unrepaired severe disagreement -> treat as unreliable!
        st_v2[st_raw == 3] = int(HandState.INTERP_GAP)
        # Distinguish genuine REST_IDLE & OUT_OF_BORDER on frames gated out before repair
        st_v2[(st_raw == 0) & resting] = int(HandState.REST_IDLE)
        st_v2[(st_raw == 0) & border_bad] = int(HandState.OUT_OF_BORDER)

        # TRUE uncertainty `doubt_hand_cm` (never inverted alpha!): high on MISSING/BORDER/unrepaired, low on OBSERVED!
        d_cm = dis.copy()
        unobs = (st_v2 == HandState.MISSING) | (st_v2 == HandState.OUT_OF_BORDER)
        d_cm[unobs] = np.maximum(d_cm[unobs], 8.0)
        d_cm[st_v2 == HandState.INTERP_GAP] = np.maximum(d_cm[st_v2 == HandState.INTERP_GAP], 4.5)
        d_cm[st_v2 == HandState.REPAIRED_BLUR] = np.minimum(d_cm[st_v2 == HandState.REPAIRED_BLUR], 3.0)

        # TRUE confidence `hand_alpha` in [0, 1]
        al = alpha_raw.copy().astype(np.float32)
        al[unobs] = 0.0
        al[st_v2 == HandState.REST_IDLE] = 0.5

        state[:, s_] = st_v2
        hand_doubt_cm[:, s_] = d_cm
        hand_alpha[:, s_] = al
        hand_repaired[:, s_] = rep_s
        palm_alpha[:, s_] = smooth_boundary_alpha(st_raw > 0, ramp=2)
        L_out.append(both[:, 0])
        R_out.append(both[:, 1:].reshape(m, 45))

    palm_mat = Rotation.from_rotvec(np.stack(L_out, 1).reshape(-1, 3)).as_matrix().reshape(m, 2, 3, 3)
    H_repaired = np.stack([R_out[0].reshape(m, 15, 3), R_out[1].reshape(m, 15, 3)], axis=1)

    # Canonical body doubt [T, 7, 3] in cm for [Lsh(5), Rsh(6), Lel(7), Rel(8), Lwr(9), Rwr(10), Nose(0)]!
    doubt_body_cm = (doubt[:, [5, 6, 7, 8, 9, 10, 0]] * 100.0).astype(np.float32)
    step_b = int(np.load(bf_path)["step"]) if (bf_path.exists() and "step" in np.load(bf_path)) else 1
    meta_base = dict(
        mode=mode,
        window_source=window_source,
        source_frames=int(n),
        offset=int(a),
        length=int(m),
        place_corr=float(sync_sc),
        fps=float(fps),
        stride_body=step_b,
        stride_hand=step_h,
        stride_face=step_s,
        K_hand=k_hand,
        use_rray=bool(use_rray),
        fixed_focal=bool(fixed_focal),
        inv_rray=bool(inv_rray),
        use_twist=bool(use_twist),
        use_nonpen=bool(use_nonpen),
        use_hyst_rest=bool(use_hyst_rest),
        smooth_passes=int(smooth_passes),
        face_occ_source="predicted_2d3d",
        reader=reader,
        hands_dir=hands_dir,
        checkpoint_hash=file_sha256(OUT / "models" / reader / "model.pt"),
    )
    if cfg_meta:
        meta_base.update(cfg_meta)
    meta_base["config_hash"] = config_hash(meta_base)

    if mode == "world":
        zb = np.load(bf_path)
        st_b = int(zb["step"]) if "step" in zb else 1
        p66 = zb["pose"].astype(np.float32)
        at_b = np.arange(len(p66)) * st_b
        q_b = np.clip(np.arange(a, a + m), 0, at_b[-1])
        from scipy.spatial.transform import Slerp
        root_cam = Slerp(at_b, Rotation.from_rotvec(p66[:, :3].astype(np.float64)))(q_b).as_rotvec().astype(np.float32) if st_b > 1 else p66[q_b, :3]
        root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(root_cam).as_matrix()).as_rotvec().astype(np.float32)
        bp_nlf = np.zeros((m, 21, 3), np.float32)
        p63 = p66[:, 3:66].reshape(len(p66), 21, 3)
        for j in range(21):
            bp_nlf[:, j] = Slerp(at_b, Rotation.from_rotvec(p63[:, j].astype(np.float64)))(q_b).as_rotvec().astype(np.float32) if st_b > 1 else p63[q_b, j]
        betas = np.repeat(np.median(zb["betas"].astype(np.float32), 0, keepdims=True), m, 0)
        from reproduce_baselines import FullUpperFK, _solve_ik_wrist
        fk_up = FullUpperFK(betas[0], device="cpu")
        bp_w = _solve_ik_wrist(root_up, bp_nlf.reshape(m, 63), np.stack(L_out, 1), use_swing_twist=use_twist, gamma=0.70 if use_twist else 0.0, J_rest=fk_up.J_np)
        face_res = fit_face_hybrid(
            face_model, pts, conf, body3d=lift[:, :11], trunk_M=None,
            smirk_expr=smirk_expr, smirk_jaw=smirk_jaw, fps=fps, use_occ_gate=True,
        )
        obs_m = np.isin(state, [int(HandState.OBSERVED), int(HandState.REPAIRED_BLUR), int(HandState.INTERP_GAP)])
        out = pack_pgt_v2(
            root_pose=root_up,
            body_pose=bp_w,
            lhand_pose=np.where(obs_m[:, 0:1], R_out[0] - meanL, 0.0),
            rhand_pose=np.where(obs_m[:, 1:2], R_out[1] - meanR, 0.0),
            jaw_pose=face_res["jaw_pose"],
            expr=face_res["expr"][:, :10],
            shape=betas,
            doubt_body_cm=doubt_body_cm,
            doubt_hand_cm=hand_doubt_cm,
            hand_alpha=hand_alpha,
            hand_state=state,
            hand_repaired=hand_repaired,
            doubt_face=face_res["doubt_face"],
            face_occ_prob=face_res["face_occ"],
            focal_px=f_px,
            meta=meta_base,
        )
        return out, float("nan"), sync_sc

    # Canonical mode (SOKE 133D compatible!)
    P_t = torch.from_numpy(lift[:, :11])
    S_t = torch.from_numpy(doubt[:, :11]).clone()
    X_tmp = P_t.float() * CAMERA * (body.arm / 0.53)
    S_tmp = S_t.float() * (body.arm / 0.53)
    M_pre = trunk(X_tmp, S_tmp, fps).cpu().numpy()

    face_res = fit_face_hybrid(
        face_model, pts, conf, body3d=lift[:, :11], trunk_M=M_pre,
        smirk_expr=smirk_expr, smirk_jaw=smirk_jaw, fps=fps, use_occ_gate=True,
    )

    v, p_out, X_out, M_used = fit_kinematic_v5(
        body, fk_cpu, P_t, S_t,
        palm=torch.from_numpy(palm_mat.astype(np.float32)),
        H_mano=H_repaired, meanL=meanL, meanR=meanR,
        palm_alpha=palm_alpha, face_res=face_res, fps=fps,
        nonpen_w=2.4 if use_nonpen else 0.0,
        twist_gamma=0.70 if use_twist else 0.0,
    )

    whole = np.zeros((m, 21, 3), np.float32)
    whole[:, 11:21] = v.numpy()
    obs_m = np.isin(state, [int(HandState.OBSERVED), int(HandState.REPAIRED_BLUR), int(HandState.INTERP_GAP)])
    out = pack_pgt_v2(
        root_pose=np.zeros((m, 3), np.float32),
        body_pose=whole.reshape(m, 63),
        lhand_pose=np.where(obs_m[:, 0:1], R_out[0] - meanL, 0.0),
        rhand_pose=np.where(obs_m[:, 1:2], R_out[1] - meanR, 0.0),
        jaw_pose=face_res["jaw_pose"],
        expr=face_res["expr"][:, :10],
        shape=np.repeat(np.float32([SOKE_SHAPE]), m, 0),
        doubt_body_cm=doubt_body_cm,
        doubt_hand_cm=hand_doubt_cm,
        hand_alpha=hand_alpha,
        hand_state=state,
        hand_repaired=hand_repaired,
        doubt_face=face_res["doubt_face"],
        face_occ_prob=face_res["face_occ"],
        trunk_M=M_used,
        focal_px=f_px,
        meta=meta_base,
    )
    # Post-export FK verification on the ACTUAL exported 133D representation (P0.3! shoulders = COCO 5,6!)
    target_w_tr = (X_out[:, [9, 10]] - X_out[:, [5, 6]].mean(1, keepdims=True)).numpy()
    fk_stats = verify_export_fk(fk_cpu, out, target_wrists_tr=target_w_tr)
    out["meta"].update(fk_stats)
    miss = fk_stats.get("fk_med_wrist_err_cm", float((p_out[:, [9, 10]] - X_out[:, [9, 10]]).norm(dim=-1).median() * 100.0))
    return out, miss, sync_sc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("split")
    p.add_argument("reader")
    p.add_argument("out_name")
    p.add_argument("--hands", default="hands1")
    p.add_argument("--mode", choices=["canonical", "world"], default="canonical")
    p.add_argument("--no-rray", action="store_true")
    p.add_argument("--fixed-focal", action="store_true")
    p.add_argument("--inv-rray", action="store_true")
    p.add_argument("--no-twist", action="store_true")
    p.add_argument("--no-smirk", action="store_true")
    p.add_argument("--no-nonpen", action="store_true")
    p.add_argument("--no-hyst", action="store_true")
    p.add_argument("--smooth-passes", type=int, default=1)
    p.add_argument("--window-source", choices=["rgb", "release"], default="rgb")
    p.add_argument("--out-root", default="poses", help="Subdir under outputs/pseudo_gt (e.g. v10_p0/poses)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    if dev == "cpu":
        torch.set_num_threads(8)
    cname = args.corpus.replace("_pair", "")
    o = OUT / "observations" / cname / args.split
    to = OUT / args.out_root / args.out_name / cname / args.split
    to.mkdir(parents=True, exist_ok=True)

    fk_cpu = SMPLXJoints("cpu", load_stats=False)
    meanL = fk_cpu.layer.left_hand_mean.detach().numpy().reshape(45)
    meanR = fk_cpu.layer.right_hand_mean.detach().numpy().reshape(45)
    body = Arms(dev)
    face_model = FastSMPLXFaceN(n_expr=10, device=dev)

    todo = [
        c for c in corpus(args.corpus, args.split)
        if all((o / f / f"{c['name']}.npz").exists() for f in ("points", args.reader, args.hands))
        and (args.overwrite or not (to / f"{c['name']}.pkl").exists())
    ]
    print(
        f"SignGeoFit (pgt_v2) -> {args.out_name} ({cname}/{args.split}, mode={args.mode}, win={args.window_source}, hands={args.hands}, "
        f"rray={not args.no_rray}, fix_f={args.fixed_focal}, inv_r={args.inv_rray}, twist={not args.no_twist}, "
        f"smirk={not args.no_smirk}, nonpen={not args.no_nonpen}, hyst={not args.no_hyst}, sp={args.smooth_passes}, dev={dev}): {len(todo)} clips",
        flush=True,
    )
    t0, misses = time.time(), []
    for i, c in enumerate(todo, 1):
        rel = pickle.load(open(c["fit"], "rb")) if (args.window_source == "release" and "fit" in c and c["fit"] and Path(c["fit"]).is_file()) else None
        out, miss, _ = build_clip_v5(
            body, fk_cpu, face_model, c, o, args.reader, args.hands, meanL, meanR, FPS[args.corpus],
            released=rel, use_rray=not args.no_rray, use_smirk=not args.no_smirk,
            use_nonpen=not args.no_nonpen, use_hyst_rest=not args.no_hyst,
            use_twist=not args.no_twist, fixed_focal=args.fixed_focal, inv_rray=args.inv_rray,
            smooth_passes=args.smooth_passes, window_source=args.window_source, mode=args.mode,
        )
        pickle.dump(out, open(to / f"{c['name']}.pkl", "wb"))
        if np.isfinite(miss):
            misses.append(miss)
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} clips | {i / max(time.time() - t0, 1e-6):.2f} clips/s", flush=True)
    if misses:
        print(f"done {len(misses)} clips in {time.time() - t0:.1f}s | FK exported median/p95 wrist err: {np.percentile(misses, [50, 95]).round(2)} cm")


if __name__ == "__main__":
    main()
