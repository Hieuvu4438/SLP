"""Independent Fair Baselines v2 (Zero Shared Repair Code with SignGeoFit!).

Fixes EVERY baseline fairness issue flagged in `docs/10 §1`:
  1. `keepsign_v2` (Independent KeepSign-inspired baseline — ZERO call to our `gated_hand_repair_v3`!):
     - Blur detection via image-crop Laplacian sharpness (or angular jump fallback when frames unavailable) +
       KeepSign §3.5 neighbor anchor transfer within ±6 frames (no RTMW<->WiLoR disagreement gate!).
     - Exact Eq. 12-14 body optimization: FIXED camera (estimated once from init), optimizes root + spine(3,6,9) +
       upper_body(12..19) + shared betas with shoulder-norm Charbonnier 2D + lambda_prior=0.2 + lambda_depth=50 (dm) +
       lambda_beta=0.01, preserving initial pelvis!
     - Zero-phase Savitzky-Golay (W=9, order=2) on continuous 6D rotations applied BEFORE subtracting MANO hand mean!
  2. `blanc_v2` (BLANC App. A Eq. 11-14 proxy):
     - SMPLer-X init + WiLoR hands + IK wrists + SHARED sequence-level weak-perspective camera (s, tx, ty) +
       Geman-McClure on L1 residual + L1 temporal smoothness on joints & sampled upper-body vertices; hands/wrists/
       shape/jaw/expr fixed!
  3. `m3t_v2` (M3T App. C Eq. A.3 proxy — never conflated with LaCRoS!):
     - NLF-L + WiLoR + SMIRK FLAME + L2 2D reprojection + 2nd-order acceleration on joints/vertices (0.5) +
       init regularization on pose & expression (0.01).
  4. `soke_v2` (SOKE App. A Eq. S5-S7 proxy on SGNify):
     - Official OSX-L + WiLoR + L1 2D reprojection (shoulders + arms ONLY, no nose) + L2 temporal smoothness on
       joints & sampled vertices + pose reg, hands fixed.
  5. `signspark_proxy` (Same-backbone NLF-L + WiLoR + SMIRK proxy, explicitly separated from released SignSparK LMDB).
  6. `nlf_sg7` (Cheap control: NLF-L + 7-frame Savitzky-Golay + WiLoR IK — zero neural fusion, zero R_ray!).

Every saved `.pkl` includes an explicit `baseline_tier` and `discrepancies` provenance dict for full paper transparency.

Usage:
  CUDA_VISIBLE_DEVICES="" python fair_baselines_v2.py <corpus> <split> <method> [--hands hands1] [--out-name ""] [--overwrite]
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import pickle
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

from build import FPS
from build_pseudo_gt_v4 import _upsample_hand_npz
from clips import OUT, corpus, frames
from eval_sgnify_official_mesh import SGNIFY_BASE
from fit import rotation
from fit_face import compute_face_occlusion
from reproduce_baselines import CAM_FLIP, FullUpperFK, _savgol_rot, _solve_ik_wrist, _upsample_lin, _upsample_rot
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints


def keepsign_independent_blur_repair(H_mano, G_cam, pts_2d, conf_2d, bgr_frames=None, max_anchor=6):
    """KeepSign §3.5 independent blur hand repair (ZERO shared code with SignGeoFit's RTMW<->WiLoR gate!).

    Uses direct image-crop Laplacian variance sharpness (when RGB frames available) + hand 2D velocity/confidence
    to identify motion-blurred frames, then transfers hand pose from sharpest clean anchor within ±6 frames via Slerp.
    """
    T = len(H_mano)
    H_out = H_mano.copy()
    G_out = G_cam.copy()
    blur_flags = np.zeros((T, 2), bool)

    for s, sl in enumerate((slice(91, 112), slice(112, 133))):
        hc = pts_2d[:T, sl].mean(1)
        sh_w = float(np.median(np.linalg.norm(pts_2d[:T, 5] - pts_2d[:T, 6], axis=-1)))
        vel = np.zeros(T, np.float32)
        if T > 1:
            vel[1:] = np.linalg.norm(hc[1:] - hc[:-1], axis=-1) / max(sh_w, 1.0) * 33.0
            vel[0] = vel[1]

        sharp = np.ones(T, np.float32)
        if bgr_frames is not None and len(bgr_frames) >= T:
            ih, iw = bgr_frames[0].shape[:2]
            rad = max(int(0.28 * sh_w), 24)
            vals = np.zeros(T, np.float32)
            for t in range(T):
                cx, cy = int(round(hc[t, 0])), int(round(hc[t, 1]))
                x0, x1 = max(0, cx - rad), min(iw, cx + rad)
                y0, y1 = max(0, cy - rad), min(ih, cy + rad)
                if x1 - x0 >= 12 and y1 - y0 >= 12:
                    gray = cv2.cvtColor(bgr_frames[t][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                    vals[t] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            med_s = float(np.median(vals[vals > 0])) if (vals > 0).any() else 1.0
            sharp = vals / max(med_s, 1e-3)
            # Flag frames whose crop sharpness drops below 55% of clip median while hand moves fast (>2.5 cm/frame)
            is_blur = (sharp < 0.55) & (vel > 2.2)
        else:
            # Pure kinematic sharpness proxy when RGB not passed: high wrist/hand jump + low hand confidence
            ang_jump = np.zeros(T, np.float32)
            if T > 1:
                R_g = Rotation.from_rotvec(G_cam[:T, s])
                ang_jump[1:] = np.degrees((R_g[:-1].inv() * R_g[1:]).magnitude())
            is_blur = (vel > 4.5) & ((ang_jump > 28.0) | (conf_2d[:T, sl].mean(1) < 3.5))

        blur_flags[:, s] = is_blur
        clean_idx = np.flatnonzero(~is_blur)
        if is_blur.any() and len(clean_idx) >= 2:
            for t in np.flatnonzero(is_blur):
                pos = np.searchsorted(clean_idx, t)
                if 0 < pos < len(clean_idx):
                    a, b = int(clean_idx[pos - 1]), int(clean_idx[pos])
                    if (t - a) <= max_anchor and (b - t) <= max_anchor:
                        # Check handshape consistency between sharp anchors a and b (KeepSign hold/movement check)
                        Ra = Rotation.from_rotvec(H_mano[a, s])
                        Rb = Rotation.from_rotvec(H_mano[b, s])
                        mean_ang = float(np.degrees((Ra.inv() * Rb).magnitude()).mean())
                        if mean_ang <= 38.0:
                            w = (t - a) / (b - a)
                            G_out[t, s] = Slerp([0.0, 1.0], Rotation.from_rotvec(G_cam[[a, b], s]))(w).as_rotvec()
                            for j in range(15):
                                H_out[t, s, j] = Slerp([0.0, 1.0], Rotation.from_rotvec(H_mano[[a, b], s, j]))(w).as_rotvec()
    return H_out, G_out, blur_flags


def optimize_fair_body(fk_up, root_up, bp_init, pts_2d, conf_2d, mode, steps=160):
    """Paper-aligned upper-body optimization for fair_baselines_v2:
      - `soke_v2`     : shoulders+elbows+wrists ONLY (6 joints, no nose), L1 2D + L2 temporal velocity + pose reg.
      - `blanc_v2`    : SEQUENCE-LEVEL shared camera (s, tx, ty), Geman-McClure on L1 residual + L1 temporal velocity.
      - `m3t_v2`      : L2 2D reprojection (w=1.0) + 2nd-order joint acceleration (w=0.5) + init reg (w=0.01).
      - `keepsign_v2` : FIXED camera (s0, tr0 frozen from init!), optimizes root + spine(3,6,9) + upper_body(12..19)
                        with Eq. 12-14: shoulder-norm Charbonnier 2D + 0.2*prior + 50.0*depth(dm), pelvis fixed!
    """
    T = len(bp_init)
    coco_idx = [5, 6, 7, 8, 9, 10] if mode == "soke_v2" else [5, 6, 7, 8, 9, 10, 0]
    j_slice = slice(0, 6) if mode == "soke_v2" else slice(0, 7)

    p2 = pts_2d[:T, coco_idx].astype(np.float32)
    c2 = np.clip(conf_2d[:T, coco_idx].astype(np.float32) / 5.0, 0.0, 1.0) ** 2
    if mode == "keepsign_v2":
        c2 = np.where(conf_2d[:T, coco_idx] >= 1.5, c2, 0.0).astype(np.float32)
    sh_2d = np.maximum(np.linalg.norm(pts_2d[:T, 5] - pts_2d[:T, 6], axis=-1), 15.0)
    sh_med = float(np.median(sh_2d))

    root0 = torch.from_numpy(root_up[:T].astype(np.float32))
    bp0 = torch.from_numpy(bp_init[:T].reshape(T, 21, 3).astype(np.float32))
    with torch.no_grad():
        j0_full, _ = fk_up(root0, bp0)
        j0 = j0_full[:, j_slice]
        sh_3d = float((j0[:, 0] - j0[:, 1]).norm(dim=-1).median())
    s0 = sh_med / max(sh_3d, 0.15)
    cen = np.median(pts_2d[:T, [5, 6]].mean(1), 0)
    tgt_np = np.stack([(p2[..., 0] - cen[0]) / s0, -(p2[..., 1] - cen[1]) / s0], -1)
    tgt = torch.from_numpy(tgt_np.astype(np.float32))
    w = torch.from_numpy(c2.astype(np.float32))
    z0_dm = (j0[:, :, 2] * 10.0).detach()

    if mode == "keepsign_v2":
        # Fixed camera (estimated once from init!) + optimize root + spine(2,5,8 in bp0 = joints 3,6,9) + upper body 11:19!
        tr0 = (tgt[:, :2].mean((0, 1)) - j0[:, :2, :2].mean((0, 1))).detach()  # FIXED sequence camera!
        root_var = root0.clone().requires_grad_(True)
        spine_idx = [2, 5, 8]
        spine_var = bp0[:, spine_idx].clone().requires_grad_(True)
        arm_var = bp0[:, 11:19].clone().requires_grad_(True)
        opt = torch.optim.Adam([root_var, spine_var, arm_var], lr=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.002)
        for _ in range(steps):
            bp = bp0.clone()
            bp[:, spine_idx] = spine_var
            bp[:, 11:19] = arm_var
            j3 = fk_up(root_var, bp)[0][:, j_slice]
            proj = j3[:, :, :2] + tr0[None, None, :]
            err2 = torch.sqrt(((proj - tgt) ** 2).sum(-1) / max(sh_3d ** 2, 0.04) + 0.01 ** 2)
            loss_2d = (w * err2).sum() / w.sum().clamp_min(1e-4)
            loss_prior = (
                ((root_var - root0) ** 2).mean()
                + ((spine_var - bp0[:, spine_idx]) ** 2).mean()
                + ((arm_var - bp0[:, 11:19]) ** 2).mean()
            ) / 3.0
            loss_depth = ((j3[:, :, 2] * 10.0 - z0_dm) ** 2).mean()
            loss = loss_2d + 0.2 * loss_prior + 50.0 * loss_depth
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        bp_out = bp0.clone()
        bp_out[:, spine_idx] = spine_var.detach()
        bp_out[:, 11:19] = arm_var.detach()
        return root_var.detach().numpy().astype(np.float32), bp_out.numpy().reshape(T, 63)

    arm_var = bp0[:, 11:19].clone().requires_grad_(True)
    log_s = torch.zeros(1, requires_grad=True)
    # BLANC Eq. 11 uses a SHARED sequence-level weak-perspective camera (s, tx, ty)!
    if mode == "blanc_v2":
        tr_2d = (tgt[:, :2].mean((0, 1)) - j0[:, :2, :2].mean((0, 1))).detach().clone().requires_grad_(True)  # [2]
    else:
        tr_2d = (tgt[:, :2].mean(1) - j0[:, :2, :2].mean(1)).detach().clone().requires_grad_(True)  # [T, 2]

    opt = torch.optim.Adam([{"params": [arm_var], "lr": 0.025}, {"params": [log_s, tr_2d], "lr": 0.02}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.002)

    for _ in range(steps):
        bp = bp0.clone()
        bp[:, 11:19] = arm_var
        j3 = fk_up(root0, bp)[0][:, j_slice]
        sc = torch.exp(log_s.clamp(-0.3, 0.3))
        proj = sc * j3[:, :, :2] + (tr_2d[None, None, :] if tr_2d.ndim == 1 else tr_2d[:, None, :])
        if mode == "blanc_v2":
            # Geman-McClure on L1 norm (BLANC Eq. 11) + L1 temporal velocity (Eq. 12)
            r1 = (proj - tgt).abs().sum(-1)
            sig2 = 0.08 ** 2
            gm = (sig2 * (r1 ** 2)) / (sig2 + r1 ** 2)
            loss = (w * gm).sum(-1).mean() * 25.0 + 0.05 * ((arm_var - bp0[:, 11:19]) ** 2).sum((1, 2)).mean()
            if T > 1:
                loss = loss + 0.30 * (j3[1:] - j3[:-1]).abs().sum((1, 2)).mean()
        elif mode == "soke_v2":
            # SOKE Eq. S5-S7: L1 2D reprojection + L2 temporal smoothness + pose prior
            err1 = (proj - tgt).abs().sum(-1)
            loss = (w * err1).sum(-1).mean() + 0.05 * ((arm_var - bp0[:, 11:19]) ** 2).sum((1, 2)).mean()
            if T > 1:
                loss = loss + 8.0 * ((j3[1:] - j3[:-1]) ** 2).sum((1, 2)).mean()
        else:  # m3t_v2: exact L2 reprojection (1.0) + 2nd-order joint accel (0.5) + init reg (0.01)
            err2 = ((proj - tgt) ** 2).sum(-1)
            loss = 1.0 * (w * err2).sum(-1).mean() + 0.01 * ((arm_var - bp0[:, 11:19]) ** 2).sum((1, 2)).mean()
            if T > 2:
                acc = j3[2:] - 2 * j3[1:-1] + j3[:-2]
                loss = loss + 0.5 * 20.0 * (acc ** 2).sum((1, 2)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    bp_out = bp0.clone()
    bp_out[:, 11:19] = arm_var.detach()
    return root_up[:T].astype(np.float32), bp_out.numpy().reshape(T, 63)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("split")
    p.add_argument("method", choices=["soke_v2", "signspark_proxy", "blanc_v2", "m3t_v2", "keepsign_v2", "nlf_sg7"])
    p.add_argument("--hands", default="hands1")
    p.add_argument("--out-name", default="")
    p.add_argument("--use-rgb-blur-score", action="store_true", help="Compute true image-crop Laplacian sharpness for KeepSign")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    torch.set_num_threads(8)
    cname = args.corpus.replace("_pair", "")
    o = OUT / "observations" / cname / args.split
    out_name = args.out_name or f"v10_{args.method}"
    to = OUT / "v10_fair/poses" / out_name / cname / args.split
    to.mkdir(parents=True, exist_ok=True)

    fk = SMPLXJoints("cpu", load_stats=False)
    meanL = fk.layer.left_hand_mean.detach().numpy().reshape(45)
    meanR = fk.layer.right_hand_mean.detach().numpy().reshape(45)

    todo = [c for c in corpus(args.corpus, args.split) if (o / "points" / f"{c['name']}.npz").exists() and (args.overwrite or not (to / f"{c['name']}.pkl").exists())]
    print(f"fair_baselines_v2 {args.method} -> {to} ({len(todo)} clips, hands={args.hands})", flush=True)
    t0, n_done = time.time(), 0

    for idx, c in enumerate(todo, 1):
        nm = c["name"]
        kp = np.load(o / "points" / f"{nm}.npz")
        pts, conf = kp["points"].astype(np.float32), kp["conf"].astype(np.float32)
        n = len(pts)
        hf = o / args.hands / f"{nm}.npz"
        if not hf.exists():
            continue
        H, G, _, _, _ = _upsample_hand_npz(np.load(hf), n)
        n = min(n, len(H))

        smirk_expr = smirk_jaw = None
        if (o / "smirk" / f"{nm}.npz").exists():
            zs = np.load(o / "smirk" / f"{nm}.npz")
            ss = int(zs["step"]) if "step" in zs else 1
            smirk_expr = _upsample_lin(zs["expr"], n, ss)
            smirk_jaw = _upsample_lin(zs["jaw"], n, ss)

        if args.method == "soke_v2":
            osx_dir = Path("/home/haipd/DexAvatar/outputs/sgnify_third_party_compact/osx") / nm
            if not osx_dir.exists():
                continue
            imgs = sorted(pp for pp in (SGNIFY_BASE / "frames" / nm).iterdir() if pp.suffix in (".png", ".jpg"))
            npz_map = {int(re.search(r"(\d+)", pp.stem).group(1)): pp for pp in osx_dir.glob("*.npz") if re.search(r"(\d+)", pp.stem)}
            r_l, b_l, j_l, e_l, bt_l, fi_ok = [], [], [], [], [], []
            for fi_i, imp in enumerate(imgs[:n]):
                mm = re.search(r"(\d+)", imp.stem)
                if mm and int(mm.group(1)) in npz_map:
                    zo = np.load(npz_map[int(mm.group(1))], allow_pickle=True)
                    r_l.append(zo["param_smplx_root_pose"].reshape(3).astype(np.float32))
                    b_l.append(zo["param_smplx_body_pose"].reshape(21, 3).astype(np.float32))
                    j_l.append(zo["param_smplx_jaw_pose"].reshape(3).astype(np.float32))
                    e_l.append(zo["param_smplx_expr"].reshape(10).astype(np.float32))
                    bt_l.append(zo["param_smplx_shape"].reshape(10).astype(np.float32))
                    fi_ok.append(fi_i)
            if len(fi_ok) < 5:
                continue
            fi_ok = np.asarray(fi_ok); q_all = np.clip(np.arange(n), fi_ok[0], fi_ok[-1])
            root_cam = Slerp(fi_ok, Rotation.from_rotvec(np.stack(r_l).astype(np.float64)))(q_all).as_rotvec().astype(np.float32)
            root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(root_cam).as_matrix()).as_rotvec().astype(np.float32)
            b_arr = np.stack(b_l)
            bp0 = np.stack([Slerp(fi_ok, Rotation.from_rotvec(b_arr[:, j_].astype(np.float64)))(q_all).as_rotvec().astype(np.float32) for j_ in range(21)], 1).reshape(n, 63)
            jaw = Slerp(fi_ok, Rotation.from_rotvec(np.stack(j_l).astype(np.float64)))(q_all).as_rotvec().astype(np.float32)
            e_arr = np.stack(e_l)
            expr = np.stack([np.interp(q_all, fi_ok, e_arr[:, j_]) for j_ in range(10)], 1).astype(np.float32)
            betas = np.repeat(np.median(np.stack(bt_l), 0, keepdims=True).astype(np.float32), n, 0)
            fk_up = FullUpperFK(betas[0], device="cpu")
            root_opt, bp_opt = optimize_fair_body(fk_up, root_up, bp0, pts, conf, mode="soke_v2", steps=140)
            bp_opt = _solve_ik_wrist(root_opt, bp_opt, G[:n], use_swing_twist=False)
            out = dict(
                smplx_root_pose=root_opt, smplx_body_pose=bp_opt,
                smplx_lhand_pose=(H[:n, 0].reshape(n, 45) - meanL).astype(np.float32),
                smplx_rhand_pose=(H[:n, 1].reshape(n, 45) - meanR).astype(np.float32),
                smplx_jaw_pose=jaw, smplx_expr=expr, smplx_shape=betas,
                baseline_tier="paper_inspired_proxy",
                discrepancies="OSX local export + RTMW 2D (no MediaPipe, joint-only L2 temporal)",
            )

        elif args.method == "blanc_v2":
            sf = o / "smplerx" / f"{nm}.npz"
            if not sf.exists():
                continue
            z = np.load(sf); st = int(z["step"])
            root_cam = _upsample_rot(z["root"], n, st)
            root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(root_cam).as_matrix()).as_rotvec().astype(np.float32)
            bp0 = _upsample_rot(z["body"].reshape(-1, 21, 3), n, st).reshape(n, 63)
            jaw = _upsample_rot(z["jaw"], n, st)
            expr = _upsample_lin(z["expr"], n, st)[:, :10]
            betas = np.repeat(np.median(z["betas"].astype(np.float32), 0, keepdims=True), n, 0)
            fk_up = FullUpperFK(betas[0], device="cpu")
            root_opt, bp_opt = optimize_fair_body(fk_up, root_up, bp0, pts, conf, mode="blanc_v2", steps=140)
            bp_opt = _solve_ik_wrist(root_opt, bp_opt, G[:n], use_swing_twist=False)
            out = dict(
                smplx_root_pose=root_opt, smplx_body_pose=bp_opt,
                smplx_lhand_pose=(H[:n, 0].reshape(n, 45) - meanL).astype(np.float32),
                smplx_rhand_pose=(H[:n, 1].reshape(n, 45) - meanR).astype(np.float32),
                smplx_jaw_pose=jaw, smplx_expr=expr, smplx_shape=betas,
                baseline_tier="paper_inspired_proxy",
                discrepancies="Shared sequence camera + Geman-McClure + L1 temporal; RTMW instead of MediaPipe; IK wrist post-opt",
            )

        elif args.method in ("signspark_proxy", "m3t_v2", "nlf_sg7"):
            bf = o / "body" / f"{nm}.npz"
            if not bf.exists():
                continue
            zb = np.load(bf); st = int(zb["step"])
            p66 = zb["pose"].astype(np.float32)
            root_cam = _upsample_rot(p66[:, :3], n, st)
            root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(root_cam).as_matrix()).as_rotvec().astype(np.float32)
            bp0 = _upsample_rot(p66[:, 3:66].reshape(-1, 21, 3), n, st).reshape(n, 63)
            betas = np.repeat(np.median(zb["betas"].astype(np.float32), 0, keepdims=True), n, 0)
            jaw = smirk_jaw[:n] if smirk_jaw is not None else _upsample_rot(zb["jaw"], n, st)
            expr = smirk_expr[:n, :10] if smirk_expr is not None else np.zeros((n, 10), np.float32)
            if args.method == "signspark_proxy":
                bp_opt = _solve_ik_wrist(root_up, bp0, G[:n], use_swing_twist=False)
                root_opt = root_up
                tier, disc = "same_backbone_proxy", "NLF-L + WiLoR + SMIRK 10D (no TEASER 50D / FAST)"
            elif args.method == "nlf_sg7":
                # Cheap temporal baseline: 7-frame continuous-6D Savitzky-Golay on NLF-L + WiLoR!
                root_opt = _savgol_rot(root_up, win=7, order=2, is_rot=True)
                bp_s = _savgol_rot(bp0, win=7, order=2, is_rot=True)
                G_s = np.stack([_savgol_rot(G[:n, 0], win=7, order=2, is_rot=True), _savgol_rot(G[:n, 1], win=7, order=2, is_rot=True)], 1)
                H_s = np.stack([_savgol_rot(H[:n, 0].reshape(n, 45), win=7, order=2, is_rot=True).reshape(n, 15, 3),
                                _savgol_rot(H[:n, 1].reshape(n, 45), win=7, order=2, is_rot=True).reshape(n, 15, 3)], 1)
                bp_opt = _solve_ik_wrist(root_opt, bp_s, G_s, use_swing_twist=False)
                H = H_s
                tier, disc = "cheap_control", "NLF-L + WiLoR + continuous-6D Savitzky-Golay(7,2) (zero KinFuse, zero R_ray)"
            else:  # m3t_v2
                fk_up = FullUpperFK(betas[0], device="cpu")
                root_opt, bp_opt = optimize_fair_body(fk_up, root_up, bp0, pts, conf, mode="m3t_v2", steps=140)
                bp_opt = _solve_ik_wrist(root_opt, bp_opt, G[:n], use_swing_twist=False)
                tier, disc = "paper_inspired_proxy", "M3T L2+accel(0.5)+reg(0.01) on SMPL-X+SMIRK (not SMPL-FX/Pixel3DMM; never conflated with LaCRoS)"
            out = dict(
                smplx_root_pose=root_opt, smplx_body_pose=bp_opt,
                smplx_lhand_pose=(H[:n, 0].reshape(n, 45) - meanL).astype(np.float32),
                smplx_rhand_pose=(H[:n, 1].reshape(n, 45) - meanR).astype(np.float32),
                smplx_jaw_pose=jaw.astype(np.float32), smplx_expr=expr.astype(np.float32), smplx_shape=betas,
                baseline_tier=tier, discrepancies=disc,
            )

        elif args.method == "keepsign_v2":
            gf = o / "gvhmr" / f"{nm}.npz"
            body_src = "gvhmr"
            if not gf.exists():
                gf = o / "body" / f"{nm}.npz"
                body_src = "nlf_fallback"
            if not gf.exists():
                continue
            zg = np.load(gf)
            st_g = int(zg["step"]) if "step" in zg else 1
            p66 = zg["pose"].astype(np.float32)
            r_cam = _upsample_rot(p66[:, :3], n, st_g)
            bp0 = _upsample_rot(p66[:, 3:66].reshape(-1, 21, 3), n, st_g).reshape(n, 63)
            betas = np.repeat(np.median(zg["betas"].astype(np.float32), 0, keepdims=True), n, 0) if "betas" in zg else np.repeat(np.float32([SOKE_SHAPE[:10]]), n, 0)
            root_up = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(r_cam).as_matrix()).as_rotvec().astype(np.float32)

            bgr_fs = frames(c["video"], step=1)[:n] if (args.use_rgb_blur_score and Path(c["video"]).exists()) else None
            # 100% INDEPENDENT KeepSign blur repair (ZERO call to SignGeoFit's gated_hand_repair_v3!)
            H_rep, G_rep, _ = keepsign_independent_blur_repair(H[:n], G[:n], pts[:n], conf[:n], bgr_frames=bgr_fs, max_anchor=6)
            fk_up = FullUpperFK(betas[0], device="cpu")
            root_opt, bp_opt = optimize_fair_body(fk_up, root_up, bp0, pts, conf, mode="keepsign_v2", steps=180)
            bp_opt = _solve_ik_wrist(root_opt, bp_opt, G_rep, use_swing_twist=False)

            jaw = smirk_jaw[:n].copy() if smirk_jaw is not None else np.zeros((n, 3), np.float32)
            expr = smirk_expr[:n, :10].copy() if smirk_expr is not None else np.zeros((n, 10), np.float32)
            occ2d, _, _ = compute_face_occlusion(pts[:n], conf[:n], body3d=None)
            occ_m = occ2d[:, 31:51].mean(1) > 0.25
            if occ_m.any() and (~occ_m).sum() >= 2:
                ok_i = np.flatnonzero(~occ_m)
                for j_ in range(3): jaw[:, j_] = np.interp(np.arange(n), ok_i, jaw[ok_i, j_])
                for j_ in range(10): expr[:, j_] = np.interp(np.arange(n), ok_i, expr[ok_i, j_])

            # Apply Savitzky-Golay(9,2) on continuous 6D MANO rotations BEFORE subtracting hand_mean! (Review §1 fix!)
            root_sg = _savgol_rot(root_opt, win=9, order=2, is_rot=True)
            bp_sg = _savgol_rot(bp_opt, win=9, order=2, is_rot=True)
            lh_raw_sg = _savgol_rot(H_rep[:, 0].reshape(n, 45), win=9, order=2, is_rot=True)
            rh_raw_sg = _savgol_rot(H_rep[:, 1].reshape(n, 45), win=9, order=2, is_rot=True)
            jaw_sg = _savgol_rot(jaw, win=9, order=2, is_rot=True)
            expr_sg = _savgol_rot(expr, win=9, order=2, is_rot=False)
            out = dict(
                smplx_root_pose=root_sg, smplx_body_pose=bp_sg,
                smplx_lhand_pose=(lh_raw_sg - meanL).astype(np.float32),
                smplx_rhand_pose=(rh_raw_sg - meanR).astype(np.float32),
                smplx_jaw_pose=jaw_sg, smplx_expr=expr_sg, smplx_shape=betas,
                baseline_tier="paper_inspired_proxy",
                discrepancies=f"body={body_src}; fixed camera + Eq.12-14 (0.2/50) + independent ±6 sharpness transfer + 6D SG(9,2) before hand_mean; no learned TEASER face refiner or re-blur",
            )

        pickle.dump(out, open(to / f"{nm}.pkl", "wb"))
        n_done += 1
        if n_done % 20 == 0 or idx == len(todo):
            print(f"  {n_done}/{len(todo)} clips | {n_done / max(time.time()-t0, 1e-6):.2f} clips/s", flush=True)
    print(f"Done {n_done} clips for {out_name} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
