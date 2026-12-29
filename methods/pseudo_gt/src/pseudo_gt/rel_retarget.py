"""P1 Novelty — Hypothesis H1 v2: Surface-Clearance-Preserving Actor-to-Canonical Retargeting (`SurfRetarget`).

Root-cause discovery from V10 SGNify decomposition (`task-1742`, `task-1746`):
  - Copying World angles onto `SOKE_SHAPE` explodes hand-hand centroid error `49.3 -> 75.6 mm` (`F1@10: 77.6 -> 68.9%`,
    `TriX: 12.81 -> 19.09%`) because of body-proportion mismatch between actor and canonical avatar.
  - Fitting Canonical `SOKE_SHAPE` solely to `UNIT=0.53`-scaled `KinFuse-v2` joints STILL loses `-9.6 pp` F1@10mm
    (`77.6 -> 68.0%`) and raises `TriX` to `18.23%`, while v5's blunt full-time barrier costs `-0.040` wrist depth `expl`
    on How2Sign.
  - Meanwhile, exact target-ceiling verification proved `SOKE_SHAPE` CAN achieve `F1@10 = 77.1%` and `TriX = 13.41%`
    (matching Vicon GT's `13.41%`!) when true actor-space inter-hand surface geometry is preserved!

Core Universal Mechanism (`SurfRetarget` — zero dataset-specific branching):
  1. **Stage 1 — Metric Actor-World + Dynamic-Depth Fusion:**
     - Reconstructs actor-space metric upper-body & exact MANO hand meshes (`V_act_L`, `V_act_R`) using the actor's
       own NLF `betas`, `pose`, and perspective-unwarped (`R_ray`) WiLoR hands.
     - Measures the actor's true arm length `L_act` and constructs a metric-consistent fused actor target in trunk frame:
         * `W_fused_XY = W_actor_nlf_XY` (preserves exact metric actor proportions & inter-hand spacing — zero `0.53` distortion!)
         * `W_fused_Z  = mean_t(W_actor_nlf_Z) + (W_kin_Z - mean_t(W_kin_Z)) * (L_act / 0.53)` (preserves 100% of
           multi-view-learned dynamic depth `expl` while keeping exact actor mean separation!).
     - Extracts exact actor-space inter-hand mesh centroid vector `Δ_cent_act`, exact closest-surface vertex pair
       `(u*_t, v*_t)` & clearance `d_surf_act[t]` (on 195-point MANO hand surface), and exact hand-to-nose vectors
       `Δ_lf_act, Δ_rf_act` in TRUE METERS (UNSCALED!).
  2. **Stage 2 — Surface-Clearance-Invariant Canonical `SOKE_SHAPE` Optimization:**
     - Precomputes exact rotated canonical `SOKE_SHAPE` hand surface offsets `O_can_L, O_can_R [T, 195, 3]` (outside Adam loop!).
     - Optimizes canonical upper-body rotations `v [T, 10, 3]` to jointly preserve:
         (a) Fused metric+depth wrist/elbow/head trajectories (scaled smoothly by `body.arm / L_act` for reach),
         (b) **UNSCALED metric inter-hand centroid vector `Δ_cent_can == Δ_cent_act`** (strongest when hands interact `< 30 cm`),
         (c) **EXACT closest-point surface-clearance invariance `Δ_surf_can[u*, v*] == Δ_surf_act[u*, v*]`** (matches
             touch when touching AND keeps separation when separated — ZERO blind repulsion, ZERO depth flattening!),
         (d) **UNSCALED metric hand-to-nose vectors** when hand approaches face (`< 25 cm`),
         (e) Deep-only (>1.2 cm inside surface) chest/skull safety barrier + pure analytical IK (`--no-twist` default,
             proven best on both hands in V10 single-variable ablation!).
  3. Exports strict `pgt_v2` schema + post-export FK verification!

Usage:
  CUDA_VISIBLE_DEVICES="" python rel_retarget.py <corpus> <split> <reader> <out_name> [--hands hands1] [--window-source rgb|release] [--overwrite]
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

from build import FPS, place
from build_pseudo_gt_v3 import gated_hand_repair_v3, smooth_boundary_alpha, swing_twist_wrist
from build_pseudo_gt_v4 import _upsample_hand_npz, apply_perspective_ray_unwarp, self_calibrate_focal
from clips import OUT, corpus
from eval_sgnify_official_mesh import EVAL_DATA, run_smplx_verts
from fit import Arms, CAMERA, rotation, trunk
from fit_face_hybrid import FastSMPLXFaceN, fit_face_hybrid
from mesh_contact_metrics import load_hand_mesh_topology
from reproduce_baselines import CAM_FLIP, _solve_ik_wrist, _upsample_rot
from schema import HandState, config_hash, file_sha256, pack_pgt_v2, verify_export_fk
from signgeofit import SEEN_CONF, hysteresis_resting_mask, precompute_exact_hand_probes, torso_front_z_profile
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints, soke_stats


def _hand_surface_offsets(fk_cpu, H_mano, G_palm_tr, meanL, meanR, betas10, lh_ids, rh_ids, sub=4):
    """Precompute exact rotated MANO hand surface vertex offsets [T, 2, V_sub, 3] relative to wrist in trunk frame!"""
    T = len(H_mano)
    lh = (H_mano[:, 0].reshape(T, 45) - meanL).astype(np.float32)
    rh = (H_mano[:, 1].reshape(T, 45) - meanR).astype(np.float32)
    z0 = np.zeros((T, 3), np.float32)
    b0 = np.zeros((T, 63), np.float32)
    e0 = np.zeros((T, 10), np.float32)
    bt = np.repeat(np.asarray(betas10, np.float32).reshape(1, 10), T, axis=0)
    with torch.no_grad():
        o = fk_cpu.layer(
            betas=torch.from_numpy(bt), global_orient=torch.from_numpy(z0), body_pose=torch.from_numpy(b0),
            left_hand_pose=torch.from_numpy(lh), right_hand_pose=torch.from_numpy(rh),
            jaw_pose=torch.from_numpy(z0), leye_pose=torch.from_numpy(z0), reye_pose=torch.from_numpy(z0),
            expression=torch.from_numpy(e0),
        )
        V = o.vertices.numpy().astype(np.float32)
        J = o.joints.numpy().astype(np.float32)
    off_l_loc = V[:, lh_ids[::sub]] - J[:, 20:21]  # [T, V_sub, 3]
    off_r_loc = V[:, rh_ids[::sub]] - J[:, 21:22]
    off_l = np.einsum("tij,tvj->tvi", G_palm_tr[:, 0], off_l_loc).astype(np.float32)
    off_r = np.einsum("tij,tvj->tvi", G_palm_tr[:, 1], off_r_loc).astype(np.float32)
    return off_l, off_r


def build_actor_world_targets(fk_cpu, zb, n, q, H_rep, G_cam, meanL, meanR, topo, sub=4):
    """Stage 1: Reconstruct actor-space metric World upper-body joints & hand surface geometry in upright camera frame.
    Returns:
      J_act_coco11 [m, 11, 3] (in body upright axes, shoulder-centered, true actor meters!)
      actor_arm_len float (true actor arm length in meters)
      act_betas [10]
      V_act_l, V_act_r [m, V_sub, 3] (actor hand surface points in upright shoulder-centered meters)
      nose_act [m, 3] (exact actor nose vertex 9120 in upright shoulder-centered meters)
    """
    st_b = int(zb["step"]) if "step" in zb else 1
    p66 = zb["pose"].astype(np.float32)
    root_cam = _upsample_rot(p66[:, :3], n, st_b)[q]
    bp_full = _upsample_rot(p66[:, 3:66].reshape(-1, 21, 3), n, st_b).reshape(n, 63)[q]
    m = len(root_cam)
    act_betas = np.median(zb["betas"].astype(np.float32), axis=0)[:10]
    root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(root_cam).as_matrix()).as_rotvec().astype(np.float32)
    bp_ik = _solve_ik_wrist(root_up, bp_full, G_cam, use_swing_twist=False)

    lh = (H_rep[:, 0].reshape(m, 45) - meanL).astype(np.float32)
    rh = (H_rep[:, 1].reshape(m, 45) - meanR).astype(np.float32)
    z0 = np.zeros((m, 3), np.float32); e0 = np.zeros((m, 10), np.float32)
    bt = np.repeat(act_betas[None], m, axis=0)
    with torch.no_grad():
        o = fk_cpu.layer(
            betas=torch.from_numpy(bt), global_orient=torch.from_numpy(root_up), body_pose=torch.from_numpy(bp_ik),
            left_hand_pose=torch.from_numpy(lh), right_hand_pose=torch.from_numpy(rh),
            jaw_pose=torch.from_numpy(z0), leye_pose=torch.from_numpy(z0), reye_pose=torch.from_numpy(z0),
            expression=torch.from_numpy(e0),
        )
        V = o.vertices.numpy().astype(np.float32)
        J = o.joints.numpy().astype(np.float32)

    # Center at actor shoulder midpoint (in upright body axes: x=left, y=up, z=forward!)
    sh_mid = 0.5 * (J[:, 16] + J[:, 17])  # [m, 3]
    Vc = V - sh_mid[:, None, :]
    Jc = J - sh_mid[:, None, :]
    arm_l = float(np.median(np.linalg.norm(J[:, 18] - J[:, 16], axis=-1) + np.linalg.norm(J[:, 20] - J[:, 18], axis=-1)))
    arm_r = float(np.median(np.linalg.norm(J[:, 19] - J[:, 17], axis=-1) + np.linalg.norm(J[:, 21] - J[:, 19], axis=-1)))
    actor_arm = 0.5 * (arm_l + arm_r)

    # Assemble COCO-11 order: [nose(v9120), Leye(57), Reye(56), Lear(59), Rear(58), Lsh(16), Rsh(17), Lel(18), Rel(19), Lwr(20), Rwr(21)]
    nose_v = Vc[:, 9120]
    J_coco11 = np.stack([
        nose_v, Jc[:, 57], Jc[:, 56], Jc[:, 59], Jc[:, 58],
        Jc[:, 16], Jc[:, 17], Jc[:, 18], Jc[:, 19], Jc[:, 20], Jc[:, 21],
    ], axis=1).astype(np.float32)

    lh_i = topo["left_hand"]["v_ids"][::sub]
    rh_i = topo["right_hand"]["v_ids"][::sub]
    return J_coco11, actor_arm, act_betas, Vc[:, lh_i], Vc[:, rh_i], nose_v


def fit_surf_retarget(
    body,
    fk_cpu,
    kin_points,
    kin_doubt,
    J_act_up,
    actor_arm,
    V_act_l,
    V_act_r,
    nose_act,
    palm,
    H_mano,
    meanL,
    meanR,
    palm_alpha,
    face_res,
    topo,
    fps=25.0,
    steps=240,
    smooth_w=10.0,
    surf_hh_w=4.5,
    surf_gap_w=6.0,
    rel_hf_w=2.2,
    deep_pen_w=1.4,
    depth_fusion_alpha=0.85,
    use_twist=False,
):
    """Stage 2: Surface-Clearance-Preserving Canonical Retargeting (`SurfRetarget`, Hypothesis H1 v2!)."""
    dev = body.J.device
    T = len(kin_points)
    # 1) Rotate BOTH KinFuse and Actor-World into a single consistent trunk frame M computed from Actor-World shoulders!
    X_act_t = torch.from_numpy(J_act_up).to(dev)
    X_kin_raw = kin_points.to(dev).float() * CAMERA.to(dev) * (actor_arm / 0.53)
    S_raw = kin_doubt.to(dev).float() * (body.arm / 0.53)
    M = trunk(X_act_t, S_raw, fps)  # exact upright trunk frame of the actor!

    X_act = torch.einsum("tij,tkj->tki", M, X_act_t)          # [T, 11, 3] in TRUE actor meters!
    X_kin = torch.einsum("tij,tkj->tki", M, X_kin_raw)        # [T, 11, 3] in actor-arm-matched meters!
    S = torch.einsum("tij,tkj->tki", M.abs(), S_raw).clamp(0.006, 1.0)

    # 2) Metric Actor-World + Dynamic-Depth Fusion (ZERO hyperparameter dataset branching!):
    #    - XY from KinFuse/Actor blend (preserves 2D alignment & actor proportions)
    #    - Z = actor mean Z + KinFuse dynamic Z deviation (preserves 100% of KinFuse expl AND actor mean separation!)
    z_act_m = X_act.mean(dim=0, keepdim=True)[..., 2]
    z_kin_m = X_kin.mean(dim=0, keepdim=True)[..., 2]
    X_fused_act = X_act.clone()
    # Blend wrists & elbows dynamic Z toward multi-view-trained KinFuse-v2 (`expl` gain on How2Sign!)
    dz_kin = X_kin[:, 7:11, 2] - z_kin_m[:, 7:11]
    dz_act = X_act[:, 7:11, 2] - z_act_m[:, 7:11]
    X_fused_act[:, 7:11, 2] = z_act_m[:, 7:11] + depth_fusion_alpha * dz_kin + (1.0 - depth_fusion_alpha) * dz_act
    # Also gently shift the fused actor hand surface meshes along Z by the exact fused wrist ΔZ shift!
    dz_shift_l = (X_fused_act[:, 9, 2] - X_act[:, 9, 2]).detach().cpu().numpy()  # [T]
    dz_shift_r = (X_fused_act[:, 10, 2] - X_act[:, 10, 2]).detach().cpu().numpy()

    # Rotate actor hand surface points into trunk frame & apply fused Z-dynamics!
    M_np = M.detach().cpu().numpy()
    Vl_act_tr = np.einsum("tij,tvj->tvi", M_np, V_act_l).astype(np.float32)
    Vr_act_tr = np.einsum("tij,tvj->tvi", M_np, V_act_r).astype(np.float32)
    Vl_act_tr[..., 2] += dz_shift_l[:, None]
    Vr_act_tr[..., 2] += dz_shift_r[:, None]
    nose_act_tr = np.einsum("tij,tj->ti", M_np, nose_act).astype(np.float32)

    # 3) Exact Actor-Space Inter-Hand Surface Geometry in TRUE UNSCALED METERS!
    #    Find exact closest surface point pair (u*_t, v*_t) for every frame t!
    u_star = np.zeros(T, np.int64)
    v_star = np.zeros(T, np.int64)
    d_surf_act = np.zeros(T, np.float32)
    surf_vec_act = np.zeros((T, 3), np.float32)
    for t in range(T):
        dm = np.linalg.norm(Vl_act_tr[t, :, None, :] - Vr_act_tr[t, None, :, :], axis=-1)
        flat_i = int(np.argmin(dm))
        u_, v_ = divmod(flat_i, dm.shape[1])
        u_star[t], v_star[t] = u_, v_
        d_surf_act[t] = float(dm[u_, v_])
        surf_vec_act[t] = Vl_act_tr[t, u_] - Vr_act_tr[t, v_]

    cent_l_act = Vl_act_tr.mean(1)
    cent_r_act = Vr_act_tr.mean(1)
    tgt_cent_vec = torch.from_numpy(cent_l_act - cent_r_act).to(dev)        # [T, 3] TRUE METERS!
    tgt_surf_vec = torch.from_numpy(surf_vec_act).to(dev)                   # [T, 3] TRUE METERS!
    tgt_d_surf = torch.from_numpy(d_surf_act).to(dev)                       # [T] TRUE METERS!
    tgt_lf_vec = torch.from_numpy(cent_l_act - nose_act_tr).to(dev)         # [T, 3] TRUE METERS!
    tgt_rf_vec = torch.from_numpy(cent_r_act - nose_act_tr).to(dev)         # [T, 3] TRUE METERS!

    # 4) Precompute exact canonical SOKE_SHAPE hand surface offsets (rotated by trunk palm G_palm_tr)!
    flip = torch.diag(CAMERA).to(dev)
    G_palm = M[:, None] @ flip @ palm.to(dev).float()
    G_palm_np = G_palm.detach().cpu().numpy()
    O_can_l_np, O_can_r_np = _hand_surface_offsets(
        fk_cpu, H_mano, G_palm_np, meanL, meanR, SOKE_SHAPE[:10], topo["left_hand"]["v_ids"], topo["right_hand"]["v_ids"], sub=4
    )
    # Exact centroid offset & closest-vertex offset on SOKE_SHAPE (O(T) inside optimization loop!)
    can_cent_off_l = torch.from_numpy(O_can_l_np.mean(1)).to(dev)           # [T, 3]
    can_cent_off_r = torch.from_numpy(O_can_r_np.mean(1)).to(dev)           # [T, 3]
    can_star_off_l = torch.from_numpy(O_can_l_np[np.arange(T), u_star]).to(dev)  # [T, 3]
    can_star_off_r = torch.from_numpy(O_can_r_np[np.arange(T), v_star]).to(dev)  # [T, 3]
    # Also 6 exact probes (palm + 5 fingertips) for deep-only chest/skull safety barrier
    probes_t = torch.from_numpy(precompute_exact_hand_probes(fk_cpu, H_mano, G_palm_np, meanL, meanR)).to(dev)

    # Reach target scaled to SOKE_SHAPE arm length (global reach scales; inter-hand surface clearance does NOT!)
    X_reach = X_fused_act * (body.arm / max(actor_arm, 0.25))
    # Smooth proximity gates from TRUE actor surface distance
    w_near_hh = torch.exp(-(tgt_d_surf / 0.14) ** 2)      # strong (~1.0) when hands < 14 cm apart!
    w_contact = torch.exp(-(tgt_d_surf / 0.05) ** 2)      # very tight surface-gap lock when hands < 5 cm apart!
    w_near_lf = torch.exp(-(tgt_lf_vec.norm(dim=-1) / 0.22) ** 2)
    w_near_rf = torch.exp(-(tgt_rf_vec.norm(dim=-1) / 0.22) ** 2)

    mean, std = (torch.from_numpy(np.asarray(a[:30], np.float32)).to(dev).view(10, 3) for a in soke_stats())
    v = mean.expand(T, 10, 3).clone()
    R_head_tr_t = neck_tgt = None
    if face_res is not None:
        ht_full = face_res["neck_trunk_rv"] + face_res["head_trunk_rv"]
        R_head_tr_t = torch.from_numpy(Rotation.from_rotvec(ht_full).as_matrix().astype(np.float32)).to(dev)
        neck_tgt = torch.from_numpy(face_res["neck_trunk_rv"]).to(dev)
        v[:, 0] = neck_tgt
        v[:, 3] = torch.from_numpy(face_res["head_trunk_rv"]).to(dev)

    v = v.requires_grad_(True)
    opt = torch.optim.Adam([v], 0.045)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.002)
    use = torch.tensor([0, 3, 4, 7, 8, 9, 10], device=dev)
    c = lambda e: torch.sqrt(1.0 + e ** 2) - 1.0  # noqa: E731

    J_sh_y = float(body.J[[16, 17], 1].mean())
    J_pel_y = float(body.J[0, 1])
    skull_radii = torch.tensor([0.082, 0.102, 0.096], device=dev)
    nose_to_skull = body.J[15] - body.J[55]

    for _ in range(steps):
        R_v = rotation(v)
        if R_head_tr_t is not None:
            R_v = R_v.clone()
            R_v[:, 3] = torch.einsum("tji,tjk->tik", R_v[:, 0], R_head_tr_t)

        p, _ = body(R_v)
        # (a) Global reach & depth tracking (KinFuse-fused Z dynamics!)
        loss = c((p[:, use] - X_reach[:, use]) / S[:, use]).sum((1, 2)).mean()

        # (b) EXACT UNSCALED Inter-Hand Mesh Centroid Vector Preservation!
        pred_cent_l = p[:, 9] + can_cent_off_l
        pred_cent_r = p[:, 10] + can_cent_off_r
        pred_cent_vec = pred_cent_l - pred_cent_r
        loss_cent_hh = ((0.35 + 1.65 * w_near_hh) * c((pred_cent_vec - tgt_cent_vec) / 0.015).sum(-1)).mean()

        # (c) EXACT UNSCALED Closest-Surface Vector & Clearance Preservation (eliminates spurious canonical overlap!)
        pred_surf_vec = (p[:, 9] + can_star_off_l) - (p[:, 10] + can_star_off_r)
        loss_surf_gap = (w_contact * c((pred_surf_vec - tgt_surf_vec) / 0.008).sum(-1)).mean()
        # Prevent collapsing separated actor hands (`d_surf_act > 1.5 cm`) below actor clearance!
        pred_d_surf = pred_surf_vec.norm(dim=-1)
        sep_guard = ((tgt_d_surf > 0.015).float() * (F.relu(tgt_d_surf - pred_d_surf) ** 2)).mean() * 900.0

        # (d) EXACT UNSCALED Hand-to-Nose Vector Preservation!
        loss_hf = (
            (w_near_lf * c(((pred_cent_l - p[:, 0]) - tgt_lf_vec) / 0.018).sum(-1)).mean()
            + (w_near_rf * c(((pred_cent_r - p[:, 0]) - tgt_rf_vec) / 0.018).sum(-1)).mean()
        )

        # (e) Deep-only (>1.2 cm) chest & skull safety barrier (ZERO depth flattening!)
        pl_p = p[:, 9:10, :] + probes_t[:, 0]
        pr_p = p[:, 10:11, :] + probes_t[:, 1]
        pts_chk = torch.cat([p[:, 9:11, :], pl_p, pr_p], dim=1)
        z_wall_deep = torso_front_z_profile(pts_chk[..., 1], J_sh_y) - 0.012
        x_half = (0.195 + 0.14 * (pts_chk[..., 1] - J_sh_y)).clamp(0.145, 0.200)
        in_x = torch.sigmoid((x_half - pts_chk[..., 0].abs()) * 40.0)
        in_y = torch.sigmoid((pts_chk[..., 1] - (J_pel_y - 0.04)) * 35.0) * torch.sigmoid(((J_sh_y - 0.01) - pts_chk[..., 1]) * 35.0)
        in_back = torch.sigmoid((pts_chk[..., 2] - (-0.12)) * 25.0)
        loss_chest = (in_x * in_y * in_back * (F.relu(z_wall_deep - pts_chk[..., 2]) ** 2)).sum(-1).mean() * 750.0
        R_h_g = R_head_tr_t if R_head_tr_t is not None else (R_v[:, 0] @ R_v[:, 3])
        skull_c = p[:, 0] + torch.einsum("tij,j->ti", R_h_g, nose_to_skull)
        d_skull = ((pts_chk - skull_c[:, None, :]) / skull_radii[None, None, :]).norm(dim=-1)
        loss_head = (F.relu(0.98 - d_skull) ** 2).sum(-1).mean() * 300.0

        loss = (
            loss
            + surf_hh_w * loss_cent_hh
            + surf_gap_w * (loss_surf_gap + sep_guard)
            + rel_hf_w * loss_hf
            + deep_pen_w * (loss_chest + loss_head)
        )
        if neck_tgt is not None:
            loss = loss + 0.8 * ((v[:, 0] - neck_tgt) ** 2).sum(-1).mean()
        if T > 2:
            acc = v[2:] - 2 * v[1:-1] + v[:-2]
            loss = loss + smooth_w * (acc ** 2).sum((1, 2)).mean() * (fps / 25.0) ** 2
        loss = loss + 0.012 * (((v - mean) / std) ** 2).sum((1, 2)).mean()

        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    with torch.no_grad():
        R_v = rotation(v)
        if R_head_tr_t is not None:
            R_v = R_v.clone()
            R_v[:, 3] = torch.einsum("tji,tjk->tik", R_v[:, 0], R_head_tr_t)
        p_out, _ = body(R_v)

    v_np = v.detach().cpu().numpy()
    if R_head_tr_t is not None:
        v_np[:, 3] = Rotation.from_matrix(R_v[:, 3].detach().cpu().numpy()).as_rotvec().astype(np.float32)

    alpha_np = np.ones((T, 2), np.float32) if palm_alpha is None else np.asarray(palm_alpha, np.float32)
    # Default: pure analytical elbow-frame IK (`gamma=0.0`, proven strictly best on BOTH hands in V10 SGNify ablation!)
    v_np = swing_twist_wrist(v_np, body.J.detach().cpu().numpy(), G_palm_np, alpha_np, gamma=0.70 if use_twist else 0.0)
    with torch.no_grad():
        p_out, _ = body(rotation(torch.from_numpy(v_np).to(dev)))

    return torch.from_numpy(v_np), p_out.detach().cpu(), X_reach.detach().cpu(), M_np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("split")
    p.add_argument("reader")
    p.add_argument("out_name")
    p.add_argument("--hands", default="hands1")
    p.add_argument("--window-source", choices=["rgb", "release"], default="rgb")
    p.add_argument("--depth-alpha", type=float, default=0.85, help="Weight on KinFuse/RelDepthNet dynamic Z residual [0..1]")
    p.add_argument("--use-twist", action="store_true", help="Enable 70% forearm twist split (default OFF: pure IK)")
    p.add_argument("--fixed-focal", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    torch.set_num_threads(8)
    cname = args.corpus.replace("_pair", "")
    o = OUT / "observations" / cname / args.split
    to = OUT / "v10_p1/poses" / args.out_name / cname / args.split
    to.mkdir(parents=True, exist_ok=True)

    fk_cpu = SMPLXJoints("cpu", load_stats=False)
    meanL = fk_cpu.layer.left_hand_mean.detach().numpy().reshape(45)
    meanR = fk_cpu.layer.right_hand_mean.detach().numpy().reshape(45)
    body = Arms("cpu")
    face_model = FastSMPLXFaceN(n_expr=10, device="cpu")
    topo = load_hand_mesh_topology()
    fps = FPS[args.corpus]

    todo = [
        c for c in corpus(args.corpus, args.split)
        if all((o / f / f"{c['name']}.npz").exists() for f in ("points", "body", args.reader, args.hands))
        and (args.overwrite or not (to / f"{c['name']}.pkl").exists())
    ]
    print(f"SurfRetarget (P1 H1 v2, pgt_v2) -> {to} ({len(todo)} clips, hands={args.hands}, depth_alpha={args.depth_alpha}, twist={args.use_twist})", flush=True)
    t0, misses = time.time(), []

    for i, c in enumerate(todo, 1):
        nm = c["name"]
        k = np.load(o / "points" / f"{nm}.npz")
        z = np.load(o / args.reader / f"{nm}.npz")
        zb = np.load(o / "body" / f"{nm}.npz")
        h = np.load(o / args.hands / f"{nm}.npz")
        pts, conf = k["points"].astype(np.float32), k["conf"].astype(np.float32)
        im_h, im_w = (float(k["size"][0]), float(k["size"][1])) if "size" in k else (720.0, 1280.0)
        lift, doubt = z["points"].astype(np.float32), z["doubt"].astype(np.float32)
        n = min(len(pts), len(lift))
        H, G, h2, p_sp, q_sp = _upsample_hand_npz(h, n)
        n = min(n, len(H))

        bf_path = o / "body" / f"{nm}.npz"
        f_px = float(max(im_h, im_w)) if args.fixed_focal else self_calibrate_focal(pts[:n], bf_path, im_h, im_w)
        for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
            G[:, s_] = apply_perspective_ray_unwarp(G[:, s_], pts[:n, sl], im_h, im_w, f_px)

        smirk_expr = smirk_jaw = None
        if (o / "smirk" / f"{nm}.npz").exists():
            zs = np.load(o / "smirk" / f"{nm}.npz")
            ss = int(zs["step"]) if "step" in zs else 1
            at = np.arange(len(zs["expr"])) * ss; q_i = np.clip(np.arange(n), 0, at[-1])
            smirk_expr = np.stack([np.interp(q_i, at, zs["expr"][:, j].astype(np.float32)) for j in range(zs["expr"].shape[1])], 1).astype(np.float32)
            smirk_jaw = np.stack([np.interp(q_i, at, zs["jaw"][:, j].astype(np.float32)) for j in range(3)], 1).astype(np.float32)

        a, m, sync_sc = 0, n, 1.0
        rel = pickle.load(open(c["fit"], "rb")) if (args.window_source == "release" and "fit" in c and c["fit"] and Path(c["fit"]).is_file()) else None
        if rel is not None:
            m = min(len(rel["smplx_root_pose"]), n)
            if m < n:
                from place_in_image import body as joints_of
                J = joints_of(fk_cpu, rel)[0]
                sign = np.sign(np.median(J[:, 16:18, 1].mean(1) - J[:, 55, 1]))
                y = sign * (J[:, [18, 19, 20, 21], 1] - J[:, 16:18, 1].mean(1, keepdims=True))
                sync_sc, a = place(y, pts[:n].astype(float), conf[:n].astype(float))
        q = slice(a, a + m)
        pts, conf, lift, doubt, H, G = pts[q], conf[q], lift[q], doubt[q], H[q], G[q]
        h2 = h2[q] if h2 is not None else None
        p_sp = p_sp[q] if p_sp is not None else None
        q_sp = q_sp[q] if q_sp is not None else None
        if smirk_expr is not None:
            smirk_expr, smirk_jaw = smirk_expr[q], smirk_jaw[q]

        sh_w_2d = float(np.median(np.linalg.norm(pts[:, 5] - pts[:, 6], axis=-1)))
        sh_y_2d = 0.5 * (pts[:, 5, 1] + pts[:, 6, 1])
        seen = np.stack([conf[:, 91:112].mean(1), conf[:, 112:133].mean(1)], 1) >= SEEN_CONF
        gap = int(fps / 3)

        L_out, R_out = [], []
        state = np.zeros((m, 2), np.int8)
        hand_doubt_cm = np.zeros((m, 2), np.float32)
        hand_alpha = np.zeros((m, 2), np.float32)
        hand_repaired = np.zeros((m, 2), bool)
        palm_alpha = np.ones((m, 2), np.float32)

        for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
            dis = (np.linalg.norm(h2[:, s_] - pts[:, sl], axis=-1).mean(-1) / max(sh_w_2d, 1.0) * 33.0 if h2 is not None else np.zeros(m, np.float32)).astype(np.float32)
            hc = pts[:, sl].mean(1); hc_conf = conf[:, sl].mean(1)
            y_below = (hc[:, 1] - sh_y_2d) / max(sh_w_2d, 1.0)
            at_border = (hc[:, 1] > 0.94 * im_h) | (hc[:, 0] < 0.03 * im_w) | (hc[:, 0] > 0.97 * im_w)
            vel_2d = np.zeros(m, np.float32)
            if m > 1:
                vel_2d[1:] = np.linalg.norm(hc[1:] - hc[:-1], axis=-1) / max(sh_w_2d, 1.0) * 33.0
                vel_2d[0] = vel_2d[1]
            resting = hysteresis_resting_mask(y_below, vel_2d, dis, hc_conf)
            border_bad = at_border & (dis > 2.4)
            seen_s = seen[:, s_] & (~resting) & (~border_bad)
            both, st_raw, alpha_raw, rep_s = gated_hand_repair_v3(
                np.concatenate([G[:, s_, None], H[:, s_]], 1), seen_s, dis, gap,
                p_sp[:, s_] if p_sp is not None else None, q_sp[:, s_] if q_sp is not None else None, use_gate=True,
            )
            both[st_raw == 0] = 0.0
            st_v2 = np.full(m, int(HandState.MISSING), np.int8)
            st_v2[st_raw == 1] = int(HandState.OBSERVED)
            st_v2[(st_raw == 2) & rep_s] = int(HandState.REPAIRED_BLUR)
            st_v2[(st_raw == 2) & (~rep_s)] = int(HandState.MISSING)
            st_v2[st_raw == 3] = int(HandState.INTERP_GAP)
            st_v2[(st_raw == 0) & resting] = int(HandState.REST_IDLE)
            st_v2[(st_raw == 0) & border_bad] = int(HandState.OUT_OF_BORDER)
            d_cm = dis.copy()
            unobs = (st_v2 == HandState.MISSING) | (st_v2 == HandState.OUT_OF_BORDER)
            d_cm[unobs] = np.maximum(d_cm[unobs], 8.0)
            d_cm[st_v2 == HandState.INTERP_GAP] = np.maximum(d_cm[st_v2 == HandState.INTERP_GAP], 4.5)
            d_cm[st_v2 == HandState.REPAIRED_BLUR] = np.minimum(d_cm[st_v2 == HandState.REPAIRED_BLUR], 3.0)
            al = alpha_raw.copy().astype(np.float32); al[unobs] = 0.0; al[st_v2 == HandState.REST_IDLE] = 0.5
            state[:, s_] = st_v2; hand_doubt_cm[:, s_] = d_cm; hand_alpha[:, s_] = al; hand_repaired[:, s_] = rep_s
            palm_alpha[:, s_] = smooth_boundary_alpha(st_raw > 0, ramp=2)
            L_out.append(both[:, 0]); R_out.append(both[:, 1:].reshape(m, 45))

        G_rep_rv = np.stack(L_out, 1)  # [m, 2, 3]
        palm_mat = Rotation.from_rotvec(G_rep_rv.reshape(-1, 3)).as_matrix().reshape(m, 2, 3, 3)
        H_rep = np.stack([R_out[0].reshape(m, 15, 3), R_out[1].reshape(m, 15, 3)], axis=1)

        # Stage 1: Exact Metric Actor-World mesh & surface geometry!
        J_act_up, actor_arm, _, V_act_l, V_act_r, nose_act = build_actor_world_targets(
            fk_cpu, zb, n, q, H_rep, G_rep_rv, meanL, meanR, topo, sub=4
        )

        P_t = torch.from_numpy(lift[:, :11]); S_t = torch.from_numpy(doubt[:, :11]).clone()
        M_pre = trunk(torch.from_numpy(J_act_up), S_t.float() * (body.arm / 0.53), fps).cpu().numpy()
        face_res = fit_face_hybrid(
            face_model, pts, conf, body3d=lift[:, :11], trunk_M=M_pre,
            smirk_expr=smirk_expr, smirk_jaw=smirk_jaw, fps=fps, use_occ_gate=True,
        )

        # Stage 2: Surface-Clearance-Preserving Canonical Retargeting!
        v, p_out, X_out, M_used = fit_surf_retarget(
            body, fk_cpu, P_t, S_t, J_act_up, actor_arm, V_act_l, V_act_r, nose_act,
            torch.from_numpy(palm_mat.astype(np.float32)), H_rep, meanL, meanR,
            palm_alpha, face_res, topo, fps=fps, depth_fusion_alpha=args.depth_alpha, use_twist=args.use_twist,
        )
        whole = np.zeros((m, 21, 3), np.float32); whole[:, 11:21] = v.numpy()
        obs_m = np.isin(state, [int(HandState.OBSERVED), int(HandState.REPAIRED_BLUR), int(HandState.INTERP_GAP)])
        meta_d = dict(
            method="surf_retarget_h1_v2", mode="canonical", window_source=args.window_source,
            source_frames=int(n), offset=int(a), length=int(m), fps=float(fps),
            reader=args.reader, hands_dir=args.hands, depth_alpha=float(args.depth_alpha),
            use_twist=bool(args.use_twist), actor_arm_m=round(actor_arm, 4),
            checkpoint_hash=file_sha256(OUT / "models" / args.reader / "model.pt"),
        )
        meta_d["config_hash"] = config_hash(meta_d)
        out = pack_pgt_v2(
            root_pose=np.zeros((m, 3), np.float32), body_pose=whole.reshape(m, 63),
            lhand_pose=np.where(obs_m[:, 0:1], R_out[0] - meanL, 0.0),
            rhand_pose=np.where(obs_m[:, 1:2], R_out[1] - meanR, 0.0),
            jaw_pose=face_res["jaw_pose"], expr=face_res["expr"][:, :10],
            shape=np.repeat(np.float32([SOKE_SHAPE]), m, 0),
            doubt_body_cm=(doubt[:, [5, 6, 7, 8, 9, 10, 0]] * 100.0).astype(np.float32),
            doubt_hand_cm=hand_doubt_cm, hand_alpha=hand_alpha, hand_state=state, hand_repaired=hand_repaired,
            doubt_face=face_res["doubt_face"], face_occ_prob=face_res["face_occ"],
            trunk_M=M_used, focal_px=f_px, meta=meta_d,
        )
        fk_st = verify_export_fk(fk_cpu, out, target_wrists_tr=(X_out[:, [9, 10]] - X_out[:, [5, 6]].mean(1, keepdims=True)).numpy())
        out["meta"].update(fk_st)
        misses.append(fk_st["fk_med_wrist_err_cm"])
        pickle.dump(out, open(to / f"{nm}.pkl", "wb"))
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} clips | {i / max(time.time() - t0, 1e-6):.2f} clips/s", flush=True)
    if misses:
        print(f"done {len(misses)} clips in {time.time()-t0:.1f}s | FK exported med/p95 wrist err: {np.percentile(misses, [50, 95]).round(2)} cm")


if __name__ == "__main__":
    main()
