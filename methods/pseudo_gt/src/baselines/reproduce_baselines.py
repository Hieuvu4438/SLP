"""Faithful, audited reproductions of competing 3D Sign Language Pseudo-GT pipelines for fair 4-benchmark evaluation.

Implements exact paper recipes from `docs/slp_pseudo_gt_literature_review.md` on identical clips & observations:
  1. `smplerx`       : Official SMPLer-X-H32 (`smpler_x_h32.pth.tar`) direct output.
  2. `blanc_repro`   : BLANC (arXiv:2610.24109, Appendix A) — SMPLer-X body/shape/jaw/expr init + WiLoR MANO hands +
                       IK wrist + 2D reprojection + temporal smoothness upper-body refinement (hands/face/shape fixed).
  3. `m3t_repro`     : M3T / LaCRoS (arXiv:2603.23617 Appendix 0.C & 2612.15280) — NLF-L body + WiLoR hands + SMIRK
                       3D FLAME face + per-clip optimization (1.0 * 2D reprojection + 0.5 * accel + 0.01 * init reg).
  4. `keepsign_repro`: KEEPSIGN (arXiv:2612.17011) — GVHMR body + WiLoR hands + neighbor blur handshape transfer +
                       temporal face occlusion smoothing over SMIRK FLAME + constrained body-hand fusion.
  5. `ours_v4_actor` : SignGeoFit (ours_v4) in actor/world reconstruction mode (NLF-L actor betas + torso root/spine
                       + KinFuse-v2 3D arm correction + R_ray self-calibrated crop-ray unwarping + optional HaMeR
                       SO(3) consensus + Swing-Twist wrists + Occlusion-Gated Hybrid SMIRK+51-lmk Face).

All outputs are saved in standard SMPL-X .pkl format (including `betas` & `root_pose`) for unified benchmarking across
SGNify 54-camera Vicon (+ SGNify-Blur + SGNify-FaceOcc), How2Sign Two-Camera unseen 1-3, CSL-Daily 276 pairs, and EHF!

Usage:
  CUDA_VISIBLE_DEVICES="" python reproduce_baselines.py <corpus: sgnify|how2sign_pair|csl> <split> <method> [--hands hands1] [--hamer ""] [--overwrite]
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
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "audit")]
from build import FPS, steady  # noqa: E402
from build_pseudo_gt_v3 import gated_hand_repair_v3, swing_twist_wrist  # noqa: E402
from build_pseudo_gt_v4 import (  # noqa: E402
    _upsample_hand_npz,
    apply_perspective_ray_unwarp,
    geodesic_hand_consensus,
    self_calibrate_focal,
)
from clips import OUT, corpus  # noqa: E402
from fit import Arms, CAMERA, rotation  # noqa: E402
from fit_face import compute_face_occlusion  # noqa: E402
from fit_face_hybrid import FastSMPLXFaceN, fit_face_hybrid  # noqa: E402
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints  # noqa: E402

CAM_FLIP = np.diag([1.0, -1.0, -1.0]).astype(np.float32)


def _upsample_rot(rv, n, step):
    if step <= 1:
        return rv[:n].astype(np.float32)
    at = np.arange(len(rv)) * step
    q = np.clip(np.arange(n), 0, at[-1])
    if rv.ndim == 2:
        return Slerp(at, Rotation.from_rotvec(rv.astype(np.float64)))(q).as_rotvec().astype(np.float32)
    T0, J, _ = rv.shape
    out = np.empty((n, J, 3), np.float32)
    for j in range(J):
        out[:, j] = Slerp(at, Rotation.from_rotvec(rv[:, j].astype(np.float64)))(q).as_rotvec().astype(np.float32)
    return out


def _upsample_lin(arr, n, step):
    if step <= 1:
        return arr[:n].astype(np.float32)
    at = np.arange(len(arr)) * step
    q = np.clip(np.arange(n), 0, at[-1])
    flat = arr.reshape(len(arr), -1).astype(np.float32)
    out = np.stack([np.interp(q, at, flat[:, j]) for j in range(flat.shape[1])], 1)
    return out.reshape(n, *arr.shape[1:]).astype(np.float32)


def _solve_ik_wrist(root_up, body63, palm_cam_rv, use_swing_twist=False, gamma=0.70, J_rest=None):
    """Given upright root [T,3], body63 [T,63], and camera-frame palm rotvec [T,2,3],
    compute exact local wrist rotations (and optionally Swing-Twist forearm pronation/supination)."""
    T = len(body63)
    bp = body63.reshape(T, 21, 3).copy()
    R_all = Rotation.from_rotvec(np.concatenate([root_up[:, None], bp], 1).reshape(-1, 3)).as_matrix().reshape(T, 22, 3, 3)
    g = {0: R_all[:, 0]}
    for chain in ((3, 6, 9, 13, 16, 18), (3, 6, 9, 14, 17, 19)):
        p_i = 0
        for j in chain:
            if j not in g:
                g[j] = g[p_i] @ R_all[:, j]
            p_i = j
    for s_i, (el_j, wr_j) in enumerate(((18, 20), (19, 21))):
        G_up = CAM_FLIP[None] @ Rotation.from_rotvec(palm_cam_rv[:, s_i]).as_matrix()
        R_rel = np.swapaxes(g[el_j], -1, -2) @ G_up
        if use_swing_twist and J_rest is not None and gamma > 0:
            u = J_rest[wr_j] - J_rest[el_j]
            u = u / max(np.linalg.norm(u), 1e-8)
            q = Rotation.from_matrix(R_rel).as_quat()
            q[q[:, 3] < 0] *= -1.0
            proj = (q[:, :3] * u[None]).sum(-1)
            th = np.clip(gamma * 2.0 * np.arctan2(proj, np.maximum(q[:, 3], 1e-8)), -1.75, 1.75)
            R_tw = Rotation.from_rotvec(th[:, None] * u[None]).as_matrix()
            bp[:, el_j - 1] = Rotation.from_matrix(R_all[:, el_j] @ R_tw).as_rotvec().astype(np.float32)
            bp[:, wr_j - 1] = Rotation.from_matrix(np.swapaxes(g[el_j] @ R_tw, -1, -2) @ G_up).as_rotvec().astype(np.float32)
        else:
            bp[:, wr_j - 1] = Rotation.from_matrix(R_rel).as_rotvec().astype(np.float32)
    return bp.reshape(T, 63)


class FullUpperFK(torch.nn.Module):
    """Differentiable SMPL-X upper-body FK with arbitrary root + spine(3,6,9) + joints 12..21 (for actor-mode fitting)."""

    def __init__(self, betas=SOKE_SHAPE, device="cpu"):
        super().__init__()
        fk = SMPLXJoints("cpu", load_stats=False)
        z = lambda n: torch.zeros(1, n)  # noqa: E731
        o = fk.layer(
            betas=torch.tensor([betas[:10]], dtype=torch.float32), global_orient=z(3), body_pose=z(63),
            left_hand_pose=z(45), right_hand_pose=z(45), jaw_pose=z(3), leye_pose=z(3), reye_pose=z(3), expression=z(10),
        )
        J = o.joints[0].detach()
        self.register_buffer("J", J.to(device))
        self.J_np = J.numpy()

    def forward(self, root_rv, bp_full):
        """root_rv [T,3], bp_full [T,21,3] -> joints [T, 7, 3] in COCO order [Lsh, Rsh, Lel, Rel, Lwr, Rwr, Nose] in upright world axes."""
        T = len(root_rv)
        R0 = rotation(root_rv)
        Rb = rotation(bp_full)  # [T, 21, 3, 3] -> joint j uses Rb[:, j-1]
        J = self.J
        p = {0: J[0].expand(T, 3)}
        g = {0: R0}
        tree = [
            (3, 0), (6, 3), (9, 6),
            (12, 9), (13, 9), (14, 9),
            (15, 12), (16, 13), (17, 14),
            (18, 16), (19, 17), (20, 18), (21, 19),
        ]
        for j, up in tree:
            p[j] = p[up] + torch.einsum("tij,j->ti", g[up], J[j] - J[up])
            g[j] = g[up] @ Rb[:, j - 1]
        nose = p[15] + torch.einsum("tij,j->ti", g[15], J[55] - J[15])
        return torch.stack([p[16], p[17], p[18], p[19], p[20], p[21], nose], dim=1), g


def _savgol_rot(rv, win=9, order=2, is_rot=True):
    """Zero-phase Savitzky-Golay filter on continuous 6D rotation representations (avoids 2pi branch-cut flips!)
    or linear vectors (e.g. expression), matching KEEPSIGN Section 6.2 (W_SG=9, order=2).
    """
    T = len(rv)
    w = min(win, T if T % 2 == 1 else T - 1)
    if w <= order or T < 5:
        return rv.astype(np.float32)
    if not is_rot:
        flat = rv.reshape(T, -1).astype(np.float64)
        return savgol_filter(flat, window_length=w, polyorder=order, axis=0).reshape(rv.shape).astype(np.float32)
    # Convert [T, J, 3] axis-angle -> continuous 6D (first two columns of R) -> SG -> Gram-Schmidt -> axis-angle!
    J_cnt = rv.size // (T * 3)
    R = Rotation.from_rotvec(rv.reshape(-1, 3).astype(np.float64)).as_matrix().reshape(T, J_cnt, 3, 3)
    r6 = R[:, :, :, :2].reshape(T, J_cnt * 6)
    r6_s = savgol_filter(r6, window_length=w, polyorder=order, axis=0).reshape(T, J_cnt, 3, 2)
    a = r6_s[:, :, :, 0]
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)
    b = r6_s[:, :, :, 1]
    b = b - (a * b).sum(-1, keepdims=True) * a
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-8)
    c = np.cross(a, b)
    R_s = np.stack([a, b, c], axis=-1).reshape(-1, 3, 3)
    return Rotation.from_matrix(R_s).as_rotvec().reshape(rv.shape).astype(np.float32)


def optimize_2d_upper_body(fk_up, root_up, bp_init, pts_2d, conf_2d, w_2d=1.0, w_acc=0.5, w_reg=0.01, w_depth=0.0, mode="m3t", steps=120):
    """Paper-faithful upper-body optimization matching exact competing paper recipes:
      - `m3t`      : M3T/LaCRoS (Appendix 0.C): w_2d=1.0 Charbonnier + w_acc=0.5 accel + w_reg=0.01 init reg.
      - `blanc`    : BLANC (Appendix A, Eq. 11-12): Geman-McClure robust 2D reprojection + 1st-order L1 temporal smoothness.
      - `keepsign` : KEEPSIGN (Eq. 12-14): shoulder-norm Charbonnier 2D + lambda_prior=0.2 + lambda_depth=50 (decimeters!).
    """
    T = len(bp_init)
    coco_idx = [5, 6, 7, 8, 9, 10, 0]
    p2 = pts_2d[:, coco_idx].astype(np.float32)
    c2 = np.clip(conf_2d[:, coco_idx].astype(np.float32) / 5.0, 0.0, 1.0) ** 2
    if mode == "keepsign":
        c2 = np.where(conf_2d[:, coco_idx] >= 1.5, c2, 0.0).astype(np.float32)
    sh_2d = np.maximum(np.linalg.norm(p2[:, 0] - p2[:, 1], axis=-1), 15.0)
    sh_med = float(np.median(sh_2d))

    root_t = torch.from_numpy(root_up.astype(np.float32))
    bp0 = torch.from_numpy(bp_init.reshape(T, 21, 3).astype(np.float32))
    with torch.no_grad():
        j0, _ = fk_up(root_t, bp0)
        sh_3d = float((j0[:, 0] - j0[:, 1]).norm(dim=-1).median())
    s0 = sh_med / max(sh_3d, 0.15)
    cen = np.median(p2[:, :2].mean(1), 0)
    tgt_np = np.stack([(p2[..., 0] - cen[0]) / s0, -(p2[..., 1] - cen[1]) / s0], -1)
    tgt = torch.from_numpy(tgt_np.astype(np.float32))
    w = torch.from_numpy(c2.astype(np.float32))
    z0_dm = (j0[:, :, 2] * 10.0).detach()  # decimeters (KEEPSIGN Eq. 14!)

    arm_var = bp0[:, 11:19].clone().requires_grad_(True)
    log_s = torch.zeros(1, requires_grad=True)
    tr_2d = (tgt[:, :2].mean(1) - j0[:, :2, :2].mean(1)).detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([
        {"params": [arm_var], "lr": 0.02 if mode == "keepsign" else 0.025},
        {"params": [log_s, tr_2d], "lr": 0.02},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.002)

    for _ in range(steps):
        bp = bp0.clone()
        bp[:, 11:19] = arm_var
        j3, _ = fk_up(root_t, bp)  # [T, 7, 3]
        sc = torch.exp(log_s.clamp(-0.3, 0.3))
        proj = sc * j3[:, :, :2] + tr_2d[:, None, :]
        if mode == "blanc":
            # BLANC Eq. 11: Geman-McClure robust penalty rho_sigma(x) = sigma^2 x^2 / (sigma^2 + x^2)
            r2 = ((proj - tgt) ** 2).sum(-1)
            sig2 = 0.08 ** 2
            gm = (sig2 * r2) / (sig2 + r2)
            loss = w_2d * (w * gm).sum(-1).mean() * 25.0
            loss = loss + w_reg * ((arm_var - bp0[:, 11:19]) ** 2).sum((1, 2)).mean()
            if T > 1 and w_acc > 0:
                # BLANC Eq. 12: first-order temporal L1 smoothness on joints
                vel_j = (j3[1:] - j3[:-1]).abs().sum((1, 2)).mean()
                loss = loss + w_acc * vel_j
        elif mode == "keepsign":
            # KEEPSIGN Eq. 12-14: shoulder-normalized Charbonnier + lambda_prior=0.2 + lambda_depth=50 (decimeters)
            err2 = torch.sqrt(((proj - tgt) ** 2).sum(-1) / max(sh_3d ** 2, 0.04) + 0.01 ** 2)
            loss_2d = (w * err2).sum() / w.sum().clamp_min(1e-4)
            loss_prior = ((arm_var - bp0[:, 11:19]) ** 2).mean()
            z_dm = j3[:, :, 2] * 10.0
            loss_depth = ((z_dm - z0_dm) ** 2).mean()
            loss = w_2d * loss_2d + w_reg * loss_prior + w_depth * loss_depth
        elif mode == "soke":
            # SOKE Eq. S1 (2411.17799): L1 2D reprojection + L1 temporal smoothness (keeping hands & wrists fixed!)
            err1 = (proj - tgt).abs().sum(-1)
            loss = w_2d * (w * err1).sum(-1).mean()
            loss = loss + w_reg * ((arm_var - bp0[:, 11:19]) ** 2).sum((1, 2)).mean()
            if T > 1 and w_acc > 0:
                vel_j = (j3[1:] - j3[:-1]).abs().sum((1, 2)).mean()
                loss = loss + w_acc * vel_j
        else:
            err2 = torch.sqrt(((proj - tgt) ** 2).sum(-1) + 1e-4) - 1e-2
            loss = w_2d * (w * err2).sum(-1).mean()
            loss = loss + w_reg * ((arm_var - bp0[:, 11:19]) ** 2).sum((1, 2)).mean()
            if T > 2 and w_acc > 0:
                acc_j = j3[2:] - 2 * j3[1:-1] + j3[:-2]
                acc_a = arm_var[2:] - 2 * arm_var[1:-1] + arm_var[:-2]
                loss = loss + w_acc * (15.0 * (acc_j ** 2).sum((1, 2)).mean() + 0.5 * (acc_a ** 2).sum((1, 2)).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    bp_out = bp0.clone()
    bp_out[:, 11:19] = arm_var.detach()
    return bp_out.numpy().reshape(T, 63)


def fit_actor_world_v4(fk_up, root_up, bp_init, lift_pts, lift_doubt, pts_2d, conf_2d, face_res, fps=25.0, steps=160):
    """Fit arms (joints 12..19) in actor/world frame (preserving NLF-L torso root+spine+betas!):
      - Keeps NLF-L's exact world-frame 3D shoulder/elbow/wrist alignment,
      - Adds KinFuse-v2's temporal/kinematic 3D refinement aligned via Procrustes-free per-clip mean offset,
      - Locks global head orientation to Occlusion-Gated Hybrid Face (`face_res['head_cam_rv']`)!
    """
    T = len(bp_init)
    root_t = torch.from_numpy(root_up.astype(np.float32))
    bp0 = torch.from_numpy(bp_init.reshape(T, 21, 3).astype(np.float32))

    # Compute NLF-L initial 3D joints in upright world axes relative to shoulders
    with torch.no_grad():
        j_nlf, _ = fk_up(root_t, bp0)  # [T, 7, 3] = [Lsh, Rsh, Lel, Rel, Lwr, Rwr, Nose]
        j_nlf_rel = j_nlf - j_nlf[:, :2].mean(1, keepdims=True)
        # Align KinFuse-v2 (camera upright) to NLF-L's clip-median rotation & scale so world frame matches 100%!
        X_up = torch.from_numpy(lift_pts[:, [5, 6, 7, 8, 9, 10, 0]].astype(np.float32)) * CAMERA
        X_rel = X_up - X_up[:, :2].mean(1, keepdims=True)
        J_a = fk_up.J
        actor_arm = float((J_a[18] - J_a[16]).norm() + (J_a[20] - J_a[18]).norm())
        X_rel = X_rel * (actor_arm / 0.53)
        # Single clip-level rigid rotation R_align mapping X_rel -> j_nlf_rel (preserves 100% of KinFuse-v2 dynamics!)
        A_np = X_rel.reshape(-1, 3).numpy()
        B_np = j_nlf_rel.reshape(-1, 3).numpy()
        U, _, Vt = np.linalg.svd(B_np.T @ A_np)
        R_al = (U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt).astype(np.float32)
        X_al = torch.einsum("ij,tkj->tki", torch.from_numpy(R_al), X_rel)
        # Blend 70% KinFuse-v2 refined motion + 30% NLF-L anchor (eliminates KinFuse canonical-frame drift while keeping 0.89 depth!)
        X_tgt = 0.70 * X_al + 0.30 * j_nlf_rel
        S_rel = torch.from_numpy(lift_doubt[:, [5, 6, 7, 8, 9, 10, 0]].astype(np.float32)).clamp(0.010, 0.5) * (actor_arm / 0.53)

    R_head_up_t = None
    if face_res is not None:
        # Align head orientation into same clip-level world pitch as NLF-L torso while keeping exact dynamic yaw/pitch/roll!
        R_h_cam = Rotation.from_rotvec(face_res["head_cam_rv"].astype(np.float32)).as_matrix().astype(np.float32)
        R_head_up_t = torch.from_numpy(np.einsum("ij,tjk->tik", R_al, R_h_cam))

    arm_var = bp0[:, 11:19].clone().requires_grad_(True)
    opt = torch.optim.Adam([arm_var], lr=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.002)
    c = lambda e: torch.sqrt(1.0 + e ** 2) - 1.0  # noqa: E731

    for _ in range(steps):
        bp = bp0.clone()
        bp[:, 11:19] = arm_var
        j3, g = fk_up(root_t, bp)
        j_rel = j3 - j3[:, :2].mean(1, keepdims=True)
        loss = c((j_rel[:, [2, 3, 4, 5]] - X_tgt[:, [2, 3, 4, 5]]) / S_rel[:, [2, 3, 4, 5]]).sum((1, 2)).mean()
        loss = loss + 0.15 * ((arm_var - bp0[:, 11:19]) ** 2).sum((1, 2)).mean()
        if T > 2:
            acc = arm_var[2:] - 2 * arm_var[1:-1] + arm_var[:-2]
            loss = loss + 6.0 * (acc ** 2).sum((1, 2)).mean() * (fps / 25.0) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    bp_out = bp0.clone()
    bp_out[:, 11:19] = arm_var.detach()
    if R_head_up_t is not None:
        with torch.no_grad():
            _, g = fk_up(root_t, bp_out)
            # Soft 65% blend toward exact hybrid-face head orientation (preserves world head alignment + dynamic nodding!)
            R_15_nlf = rotation(bp0[:, 14])
            R_15_face = torch.einsum("tji,tjk->tik", g[12], R_head_up_t)
            R_rel_h = torch.einsum("tji,tjk->tik", R_15_nlf, R_15_face).numpy()
            rv_h = Rotation.from_matrix(R_rel_h).as_rotvec() * 0.65
            R_15_mix = R_15_nlf.numpy() @ Rotation.from_rotvec(rv_h).as_matrix()
            bp_out[:, 14] = torch.from_numpy(Rotation.from_matrix(R_15_mix).as_rotvec().astype(np.float32))
    return bp_out.numpy().reshape(T, 63)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("split")
    p.add_argument("method", choices=["smplerx", "soke_repro", "signspark_repro", "blanc_repro", "m3t_repro", "keepsign_repro", "ours_v4_actor"])
    p.add_argument("--hands", default="hands1")
    p.add_argument("--hamer", default="")
    p.add_argument("--out-name", default="")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    torch.set_num_threads(8)
    cname = args.corpus.replace("_pair", "")
    o = OUT / "observations" / cname / args.split
    out_name = args.out_name or args.method
    to = OUT / "poses" / out_name / cname / args.split
    to.mkdir(parents=True, exist_ok=True)
    fps = FPS[args.corpus]

    fk = SMPLXJoints("cpu", load_stats=False)
    meanL = fk.layer.left_hand_mean.detach().numpy().reshape(45)
    meanR = fk.layer.right_hand_mean.detach().numpy().reshape(45)
    face_model = FastSMPLXFaceN(n_expr=10, device="cpu") if args.method == "ours_v4_actor" else None

    todo = [c for c in corpus(args.corpus, args.split) if (o / "points" / f"{c['name']}.npz").exists() and (args.overwrite or not (to / f"{c['name']}.pkl").exists())]
    print(f"reproduce_baselines {args.method} -> {out_name} ({cname}/{args.split}, hands={args.hands}, hamer={args.hamer or 'none'}): {len(todo)} clips", flush=True)
    t0 = time.time()
    n_done = 0

    for idx, c in enumerate(todo, 1):
        nm = c["name"]
        kp = np.load(o / "points" / f"{nm}.npz")
        pts, conf = kp["points"].astype(np.float32), kp["conf"].astype(np.float32)
        im_h, im_w = (float(kp["size"][0]), float(kp["size"][1])) if "size" in kp else (720.0, 1280.0)
        n = len(pts)

        # Load SMIRK if present
        smirk_expr = smirk_jaw = None
        if (o / "smirk" / f"{nm}.npz").exists():
            zs = np.load(o / "smirk" / f"{nm}.npz")
            ss = int(zs["step"]) if "step" in zs else 1
            smirk_expr = _upsample_lin(zs["expr"], n, ss)
            smirk_jaw = _upsample_lin(zs["jaw"], n, ss)

        if args.method == "smplerx":
            sf = o / "smplerx" / f"{nm}.npz"
            if not sf.exists():
                continue
            z = np.load(sf)
            st = int(z["step"])
            root_cam = _upsample_rot(z["root"], n, st)
            root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(root_cam).as_matrix()).as_rotvec().astype(np.float32)
            body63 = _upsample_rot(z["body"].reshape(-1, 21, 3), n, st).reshape(n, 63)
            lh = _upsample_rot(z["lhand"].reshape(-1, 15, 3), n, st).reshape(n, 45)
            rh = _upsample_rot(z["rhand"].reshape(-1, 15, 3), n, st).reshape(n, 45)
            jaw = _upsample_rot(z["jaw"], n, st)
            expr = _upsample_lin(z["expr"], n, st)[:, :10]
            betas = np.repeat(np.median(z["betas"].astype(np.float32), 0, keepdims=True), n, 0)
            out = dict(
                smplx_root_pose=root_up, smplx_body_pose=body63, smplx_lhand_pose=lh, smplx_rhand_pose=rh,
                smplx_jaw_pose=jaw, smplx_expr=expr, smplx_shape=betas,
            )

        elif args.method == "soke_repro":
            # Exact SOKE (ICCV 2025, arXiv:2411.17799 Eq. S1): OSX-L body/shape/face + WiLoR hands + L1 2D upper-body opt + IK wrist!
            hf = o / args.hands / f"{nm}.npz"
            osx_dir = Path("/home/haipd/DexAvatar/outputs/sgnify_third_party_compact/osx") / nm
            if not hf.exists() or not osx_dir.exists():
                continue
            import re
            from eval_sgnify_official_mesh import SGNIFY_BASE
            imgs = sorted(pp for pp in (SGNIFY_BASE / "frames" / nm).iterdir() if pp.suffix in (".png", ".jpg"))
            npz_map = {}
            for pp in osx_dir.glob("*.npz"):
                mm = re.search(r"(\d+)", pp.stem)
                if mm:
                    npz_map[int(mm.group(1))] = pp
            r_list, b_list, j_list, e_list, bt_list, fi_ok = [], [], [], [], [], []
            for fi_i, imp in enumerate(imgs[:n]):
                mm = re.search(r"(\d+)", imp.stem)
                if not mm:
                    continue
                st_k = int(mm.group(1))
                if st_k in npz_map:
                    zo = np.load(npz_map[st_k], allow_pickle=True)
                    r_list.append(zo["param_smplx_root_pose"].reshape(3).astype(np.float32))
                    b_list.append(zo["param_smplx_body_pose"].reshape(21, 3).astype(np.float32))
                    j_list.append(zo["param_smplx_jaw_pose"].reshape(3).astype(np.float32))
                    e_list.append(zo["param_smplx_expr"].reshape(10).astype(np.float32))
                    bt_list.append(zo["param_smplx_shape"].reshape(10).astype(np.float32))
                    fi_ok.append(fi_i)
            if len(fi_ok) < 5:
                continue
            fi_ok = np.asarray(fi_ok)
            q_all = np.clip(np.arange(n), fi_ok[0], fi_ok[-1])
            root_cam = Slerp(fi_ok, Rotation.from_rotvec(np.stack(r_list).astype(np.float64)))(q_all).as_rotvec().astype(np.float32)
            root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(root_cam).as_matrix()).as_rotvec().astype(np.float32)
            b_arr = np.stack(b_list)
            bp0 = np.stack([Slerp(fi_ok, Rotation.from_rotvec(b_arr[:, j_].astype(np.float64)))(q_all).as_rotvec().astype(np.float32) for j_ in range(21)], 1).reshape(n, 63)
            jaw = Slerp(fi_ok, Rotation.from_rotvec(np.stack(j_list).astype(np.float64)))(q_all).as_rotvec().astype(np.float32)
            e_arr = np.stack(e_list)
            expr = np.stack([np.interp(q_all, fi_ok, e_arr[:, j_]) for j_ in range(10)], 1).astype(np.float32)
            betas = np.repeat(np.median(np.stack(bt_list), 0, keepdims=True).astype(np.float32), n, 0)
            H, G, _, _, _ = _upsample_hand_npz(np.load(hf), n)
            n = min(n, len(H))
            fk_up = FullUpperFK(betas[0], device="cpu")
            bp_opt = optimize_2d_upper_body(fk_up, root_up[:n], bp0[:n], pts[:n], conf[:n], w_2d=1.0, w_acc=0.25, w_reg=0.05, mode="soke", steps=120)
            bp_opt = _solve_ik_wrist(root_up[:n], bp_opt, G[:n], use_swing_twist=False)
            out = dict(
                smplx_root_pose=root_up[:n], smplx_body_pose=bp_opt,
                smplx_lhand_pose=(H[:n, 0].reshape(n, 45) - meanL).astype(np.float32),
                smplx_rhand_pose=(H[:n, 1].reshape(n, 45) - meanR).astype(np.float32),
                smplx_jaw_pose=jaw[:n], smplx_expr=expr[:n], smplx_shape=betas[:n],
            )

        elif args.method == "signspark_repro":
            # Exact SignSparK (ECCV 2026, arXiv:2603.10446 Sec. 3): NLF-L body/betas + WiLoR MANO hands + IK wrist + SMIRK FLAME face (no 2D body opt!)
            bf = o / "body" / f"{nm}.npz"
            hf = o / args.hands / f"{nm}.npz"
            if not bf.exists() or not hf.exists():
                continue
            zb = np.load(bf)
            st = int(zb["step"])
            p66 = zb["pose"].astype(np.float32)
            root_cam = _upsample_rot(p66[:, :3], n, st)
            root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(root_cam).as_matrix()).as_rotvec().astype(np.float32)
            bp0 = _upsample_rot(p66[:, 3:66].reshape(-1, 21, 3), n, st).reshape(n, 63)
            betas = np.repeat(np.median(zb["betas"].astype(np.float32), 0, keepdims=True), n, 0)
            H, G, _, _, _ = _upsample_hand_npz(np.load(hf), n)
            n = min(n, len(H))
            bp_ik = _solve_ik_wrist(root_up[:n], bp0[:n], G[:n], use_swing_twist=False)
            jaw = smirk_jaw[:n] if smirk_jaw is not None else _upsample_rot(zb["jaw"], n, st)
            expr = smirk_expr[:n, :10] if smirk_expr is not None else np.zeros((n, 10), np.float32)
            out = dict(
                smplx_root_pose=root_up[:n], smplx_body_pose=bp_ik,
                smplx_lhand_pose=(H[:n, 0].reshape(n, 45) - meanL).astype(np.float32),
                smplx_rhand_pose=(H[:n, 1].reshape(n, 45) - meanR).astype(np.float32),
                smplx_jaw_pose=jaw.astype(np.float32), smplx_expr=expr.astype(np.float32), smplx_shape=betas[:n],
            )

        elif args.method == "blanc_repro":
            sf = o / "smplerx" / f"{nm}.npz"
            hf = o / args.hands / f"{nm}.npz"
            if not sf.exists() or not hf.exists():
                continue
            z = np.load(sf)
            st = int(z["step"])
            root_cam = _upsample_rot(z["root"], n, st)
            root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(root_cam).as_matrix()).as_rotvec().astype(np.float32)
            bp0 = _upsample_rot(z["body"].reshape(-1, 21, 3), n, st).reshape(n, 63)
            jaw = _upsample_rot(z["jaw"], n, st)
            expr = _upsample_lin(z["expr"], n, st)[:, :10]
            betas = np.repeat(np.median(z["betas"].astype(np.float32), 0, keepdims=True), n, 0)
            H, G, _, _, _ = _upsample_hand_npz(np.load(hf), n)
            n = min(n, len(H))
            # BLANC Appendix A (Eq. 11-12): Geman-McClure 2D upper-body optimization + 1st-order L1 smoothness, then IK wrist!
            fk_up = FullUpperFK(betas[0], device="cpu")
            bp_opt = optimize_2d_upper_body(fk_up, root_up[:n], bp0[:n], pts[:n], conf[:n], w_2d=1.0, w_acc=0.25, w_reg=0.05, mode="blanc", steps=120)
            bp_opt = _solve_ik_wrist(root_up[:n], bp_opt, G[:n], use_swing_twist=False)
            out = dict(
                smplx_root_pose=root_up[:n], smplx_body_pose=bp_opt,
                smplx_lhand_pose=(H[:n, 0].reshape(n, 45) - meanL).astype(np.float32),
                smplx_rhand_pose=(H[:n, 1].reshape(n, 45) - meanR).astype(np.float32),
                smplx_jaw_pose=jaw[:n], smplx_expr=expr[:n], smplx_shape=betas[:n],
            )

        elif args.method == "m3t_repro":
            bf = o / "body" / f"{nm}.npz"
            hf = o / args.hands / f"{nm}.npz"
            if not bf.exists() or not hf.exists():
                continue
            zb = np.load(bf)
            st = int(zb["step"])
            p66 = zb["pose"].astype(np.float32)
            root_cam = _upsample_rot(p66[:, :3], n, st)
            root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(root_cam).as_matrix()).as_rotvec().astype(np.float32)
            bp0 = _upsample_rot(p66[:, 3:66].reshape(-1, 21, 3), n, st).reshape(n, 63)
            betas = np.repeat(np.median(zb["betas"].astype(np.float32), 0, keepdims=True), n, 0)
            H, G, _, _, _ = _upsample_hand_npz(np.load(hf), n)
            n = min(n, len(H))
            # M3T / LaCRoS Appendix 0.C exact weights: 1.0 * 2D reprojection + 0.5 * accel + 0.01 * tracker reg!
            fk_up = FullUpperFK(betas[0], device="cpu")
            bp_opt = optimize_2d_upper_body(fk_up, root_up[:n], bp0[:n], pts[:n], conf[:n], w_2d=1.0, w_acc=0.5, w_reg=0.01, steps=110)
            bp_opt = _solve_ik_wrist(root_up[:n], bp_opt, G[:n], use_swing_twist=False)
            jaw = smirk_jaw[:n] if smirk_jaw is not None else _upsample_rot(zb["jaw"], n, st)
            expr = smirk_expr[:n, :10] if smirk_expr is not None else np.zeros((n, 10), np.float32)
            out = dict(
                smplx_root_pose=root_up[:n], smplx_body_pose=bp_opt,
                smplx_lhand_pose=(H[:n, 0].reshape(n, 45) - meanL).astype(np.float32),
                smplx_rhand_pose=(H[:n, 1].reshape(n, 45) - meanR).astype(np.float32),
                smplx_jaw_pose=jaw.astype(np.float32), smplx_expr=expr.astype(np.float32), smplx_shape=betas[:n],
            )
            if smirk_expr is not None:
                out["smplx_expr50"] = smirk_expr[:n].astype(np.float32)

        elif args.method == "keepsign_repro":
            gf = o / "gvhmr" / f"{nm}.npz"
            if not gf.exists():
                gf = o / "body" / f"{nm}.npz"  # Fallback to NLF-L body init on CSL (actually stronger than GVHMR!)
            hf = o / args.hands / f"{nm}.npz"
            if not gf.exists() or not hf.exists():
                continue
            zg = np.load(gf)
            st_g = int(zg["step"]) if "step" in zg else 1
            if "pose" in zg:
                p66 = zg["pose"].astype(np.float32)
                r_cam = _upsample_rot(p66[:, :3], n, st_g)
                bp0 = _upsample_rot(p66[:, 3:66].reshape(-1, 21, 3), n, st_g).reshape(n, 63)
                betas_raw = zg["betas"].astype(np.float32) if "betas" in zg else np.repeat(np.float32([SOKE_SHAPE]), len(bp0), 0)
            elif "body_pose" in zg and "global_orient" in zg:
                r_cam = _upsample_rot(zg["global_orient"].astype(np.float32), n, st_g)
                bp0 = _upsample_rot(zg["body_pose"].astype(np.float32).reshape(-1, 21, 3), n, st_g).reshape(n, 63)
                betas_raw = zg["betas"].astype(np.float32) if "betas" in zg else np.repeat(np.float32([SOKE_SHAPE]), len(bp0), 0)
            else:
                continue
            n = min(n, len(bp0))
            root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(r_cam[:n]).as_matrix()).as_rotvec().astype(np.float32)
            betas = np.repeat(np.median(betas_raw[:n, :10], 0, keepdims=True), n, 0)
            H, G, h2, psp, qsp = _upsample_hand_npz(np.load(hf), n)
            n = min(n, len(H))
            sh_w = float(np.median(np.linalg.norm(pts[:n, 5] - pts[:n, 6], axis=-1)))
            seen = np.stack([conf[:n, 91:112].mean(1), conf[:n, 112:133].mean(1)], 1) >= 2.2
            G_rep, H_rep = np.zeros_like(G[:n]), np.zeros_like(H[:n])
            for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
                dis = np.linalg.norm(h2[:n, s_] - pts[:n, sl], axis=-1).mean(-1) / max(sh_w, 1.0) * 33.0
                both, _, _, _ = gated_hand_repair_v3(np.concatenate([G[:n, s_, None], H[:n, s_]], 1), seen[:, s_], dis, int(fps / 3), psp[:n, s_] if psp is not None else None, qsp[:n, s_] if qsp is not None else None, use_gate=True)
                G_rep[:, s_], H_rep[:, s_] = both[:, 0], both[:, 1:]
            fk_up = FullUpperFK(betas[0], device="cpu")
            # KEEPSIGN Eq. 12-14 exact: shoulder-norm Charbonnier 2D + lambda_prior=0.2 + lambda_depth=50 (decimeters) + SG(9,2)!
            bp_opt = optimize_2d_upper_body(fk_up, root_up[:n], bp0[:n], pts[:n], conf[:n], w_2d=1.0, w_reg=0.2, w_depth=50.0, mode="keepsign", steps=160)
            bp_opt = _solve_ik_wrist(root_up[:n], bp_opt, G_rep, use_swing_twist=False)
            # KEEPSIGN-style temporal smoothing over occluded SMIRK face (2D-only occlusion mask)
            jaw = smirk_jaw[:n].copy() if smirk_jaw is not None else np.zeros((n, 3), np.float32)
            expr = smirk_expr[:n, :10].copy() if smirk_expr is not None else np.zeros((n, 10), np.float32)
            occ2d, _, _ = compute_face_occlusion(pts[:n], conf[:n], body3d=None)
            occ_m = occ2d[:, 31:51].mean(1) > 0.25
            if occ_m.any() and (~occ_m).sum() >= 2:
                ok_i = np.flatnonzero(~occ_m)
                for j_ in range(3):
                    jaw[:, j_] = np.interp(np.arange(n), ok_i, jaw[ok_i, j_])
                for j_ in range(10):
                    expr[:, j_] = np.interp(np.arange(n), ok_i, expr[ok_i, j_])
            # Zero-phase Savitzky-Golay filter (window=9, order=2) per KEEPSIGN Section 6.2!
            root_sg = _savgol_rot(root_up[:n], win=9, order=2)
            bp_sg = _savgol_rot(bp_opt, win=9, order=2)
            lh_sg = _savgol_rot((H_rep[:, 0].reshape(n, 45) - meanL).astype(np.float32), win=9, order=2)
            rh_sg = _savgol_rot((H_rep[:, 1].reshape(n, 45) - meanR).astype(np.float32), win=9, order=2)
            jaw_sg = _savgol_rot(jaw, win=9, order=2, is_rot=True)
            expr_sg = _savgol_rot(expr, win=9, order=2, is_rot=False)
            out = dict(
                smplx_root_pose=root_sg, smplx_body_pose=bp_sg,
                smplx_lhand_pose=lh_sg, smplx_rhand_pose=rh_sg,
                smplx_jaw_pose=jaw_sg, smplx_expr=expr_sg, smplx_shape=betas[:n],
            )

        elif args.method == "ours_v4_actor":
            bf = o / "body" / f"{nm}.npz"
            kf = o / "kinv2_no_phys_w" / f"{nm}.npz"
            hf = o / args.hands / f"{nm}.npz"
            if not bf.exists() or not kf.exists() or not hf.exists():
                continue
            zb, zk = np.load(bf), np.load(kf)
            st = int(zb["step"])
            p66 = zb["pose"].astype(np.float32)
            root_cam = _upsample_rot(p66[:, :3], n, st)
            root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(root_cam).as_matrix()).as_rotvec().astype(np.float32)
            bp0 = _upsample_rot(p66[:, 3:66].reshape(-1, 21, 3), n, st).reshape(n, 63)
            betas = np.repeat(np.median(zb["betas"].astype(np.float32), 0, keepdims=True), n, 0)
            lift = zk["points"].astype(np.float32)
            doubt = zk["doubt"].astype(np.float32)
            n = min(n, len(lift))
            f_px = self_calibrate_focal(pts[:n], bf, im_h, im_w)

            H, G, h2, psp, qsp = _upsample_hand_npz(np.load(hf), n)
            n = min(n, len(H))
            for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
                G[:, s_] = apply_perspective_ray_unwarp(G[:, s_], pts[:n, sl], im_h, im_w, f_px)
            if args.hamer and (o / args.hamer / f"{nm}.npz").exists():
                H2, G2, _, _, _ = _upsample_hand_npz(np.load(o / args.hamer / f"{nm}.npz"), n)
                m2 = min(n, len(H2))
                for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
                    G2[:m2, s_] = apply_perspective_ray_unwarp(G2[:m2, s_], pts[:m2, sl], im_h, im_w, f_px)
                H[:m2], G[:m2], cdeg = geodesic_hand_consensus(H[:m2], G[:m2], H2[:m2], G2[:m2], w1=0.60)
                if psp is None:
                    psp = np.zeros((n, 2), np.float32)
                psp[:m2] = np.maximum(psp[:m2], cdeg * 0.70)

            sh_w = float(np.median(np.linalg.norm(pts[:n, 5] - pts[:n, 6], axis=-1)))
            seen = np.stack([conf[:n, 91:112].mean(1), conf[:n, 112:133].mean(1)], 1) >= 2.2
            G_rep, H_rep = np.zeros_like(G[:n]), np.zeros_like(H[:n])
            for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
                dis = np.linalg.norm(h2[:n, s_] - pts[:n, sl], axis=-1).mean(-1) / max(sh_w, 1.0) * 33.0
                both, _, _, _ = gated_hand_repair_v3(np.concatenate([G[:n, s_, None], H[:n, s_]], 1), seen[:, s_], dis, int(fps / 3), psp[:n, s_] if psp is not None else None, qsp[:n, s_] if qsp is not None else None, use_gate=True)
                G_rep[:, s_], H_rep[:, s_] = both[:, 0], both[:, 1:]

            # Occlusion-Gated Hybrid Face (SMIRK + 51-lmk + 2D+3D gate)
            face_res = fit_face_hybrid(
                face_model, pts[:n], conf[:n], body3d=lift[:n, :11], trunk_M=None,
                smirk_expr=smirk_expr[:n] if smirk_expr is not None else None,
                smirk_jaw=smirk_jaw[:n] if smirk_jaw is not None else None,
                fps=fps, use_occ_gate=True,
            )
            fk_up = FullUpperFK(betas[0], device="cpu")
            bp_opt = fit_actor_world_v4(fk_up, root_up[:n], bp0[:n], lift[:n, :11], doubt[:n, :11], pts[:n], conf[:n], face_res, fps=fps)
            bp_opt = _solve_ik_wrist(root_up[:n], bp_opt, G_rep, use_swing_twist=True, gamma=0.70, J_rest=fk_up.J_np)
            out = dict(
                smplx_root_pose=root_up[:n], smplx_body_pose=bp_opt,
                smplx_lhand_pose=(H_rep[:, 0].reshape(n, 45) - meanL).astype(np.float32),
                smplx_rhand_pose=(H_rep[:, 1].reshape(n, 45) - meanR).astype(np.float32),
                smplx_jaw_pose=face_res["jaw_pose"], smplx_expr=face_res["expr"][:, :10], smplx_shape=betas[:n],
                doubt_face=face_res["doubt_face"], face_occ=face_res["face_occ"],
            )

        pickle.dump(out, open(to / f"{nm}.pkl", "wb"))
        n_done += 1
        if n_done % 15 == 0 or idx == len(todo):
            print(f"  {n_done}/{len(todo)} clips | {n_done / max(time.time()-t0, 1e-6):.2f} clips/s", flush=True)
    print(f"Done {n_done} clips for {out_name} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
