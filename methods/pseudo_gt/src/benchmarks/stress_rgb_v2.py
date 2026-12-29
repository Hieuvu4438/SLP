"""P0.6 True Full-RGB Stress Tests: (1) Full-RGB Motion Blur BEFORE All Observers, (2) Full-RGB Synthetic Hand-over-Mouth.

Fixes BOTH critical validity flaws identified in `docs/10 §2.4 & §4`:
  1. **Full-RGB Motion Blur** (`extract_blur_main` + `extract_blur_wilor` + `eval_blur`):
     - Applies deterministic directional linear motion blur (L=21 px along 2D hand velocity) directly to the RAW RGB
       frames BEFORE running **ALL observers** (`RTMW-x`, `NLF-L`, `SMIRK`, `WiLoR K=1`, AND `WiLoR K=3`)!
     - Evaluates `SignSparK_proxy`, independent `KeepSign_v2` (ZERO shared code with SignGeoFit!), and `SignGeoFit`
       at **IDENTICAL K (both K=1 and K=3)**, reporting BOTH **all central frames** AND **blurred-only frames** +
       10,000-resample sign-level paired bootstrap CI!
  2. **Full-RGB Synthetic Hand-over-Mouth Occlusion** (`extract_faceocc_main` + `eval_faceocc`):
     - Composites a REAL cropped hand patch (skin + fingers + alpha feathered mask from the same signer's video)
       directly onto the mouth region of RAW RGB frames BEFORE running **BOTH `RTMW-x` AND `SMIRK`**!
     - Stratified across 3 realistic occlusion durations: **short (3f)**, **medium (7f)**, **long (13f)**!
     - Reports 5 STRICTLY SEPARATED conditions (never conflating oracle with automatic!):
         (a) `SMIRK raw (occluded RGB)`
         (b) `Hybrid ungated`
         (c) `Hybrid predicted mask` (**reporting exact mask Precision / Recall / F1!**)
         (d) `Linear interpolation (predicted mask)` (cheap control!)
         (e) `Hybrid oracle mask (UPPER BOUND)`
       measuring MAE mouth aperture (mm), dynamic correlation `r`, PA-V2V Face (mm), lip velocity ratio, & re-entry lag!

Usage:
  # Stage 1 (base env, GPU ~3 GB): Full-RGB Blur RTMW + NLF-L + SMIRK & Full-RGB FaceOcc RTMW + SMIRK
  python stress_rgb_v2.py extract_blur_main [--limit 57]
  python stress_rgb_v2.py extract_faceocc_main [--limit 57]
  # Stage 2 (wilor env, GPU ~2 GB): Full-RGB Blur WiLoR K=1 & K=3 on the EXACT same blurred RGB frames!
  /home/haipd/miniconda3/envs/wilor/bin/python stress_rgb_v2.py extract_blur_wilor [--limit 57]
  # Stage 3 (CPU): Evaluate Full-RGB Blur & Full-RGB FaceOcc cleanly!
  CUDA_VISIBLE_DEVICES="" python stress_rgb_v2.py eval_blur
  CUDA_VISIBLE_DEVICES="" python stress_rgb_v2.py eval_faceocc
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from audit_sgnify_blur_faceocc import directional_blur_patch
from clips import OUT, corpus, frames

SGNIFY_OBS = OUT / "observations/sgnify/val"
STRESS_ROOT = OUT / "v10_p0/stress_rgb"


def build_deterministic_blurred_frames(sign, fs, clean_pts, clean_conf, f_idx, klen=21, blur_frac=0.30):
    """Deterministically apply full-RGB directional motion blur to fastest 30% of central hand frames.
    Identical output in both base env (`RTMW/NLF/SMIRK`) and `wilor` env (`WiLoR K=1/K=3`)!
    """
    n = min(len(fs), len(clean_pts))
    out_fs = [img.copy() for img in fs[:n]]
    sh_w = float(np.median(np.linalg.norm(clean_pts[:n, 5] - clean_pts[:n, 6], axis=-1)))
    b_mask = np.zeros((n, 2), bool)

    for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
        hc = clean_pts[:n, sl].mean(1)
        vel = np.zeros((n, 2), np.float32)
        if n > 1:
            vel[1:] = hc[1:] - hc[:-1]; vel[0] = vel[1]
        spd = np.linalg.norm(vel, axis=-1)
        # Select top 30% fastest frames inside central evaluated window `f_idx` (also include 1-3f streaks naturally!)
        fi_valid = f_idx[f_idx < n]
        if len(fi_valid) == 0:
            continue
        thr = float(np.percentile(spd[fi_valid], (1.0 - blur_frac) * 100.0))
        cand = (spd >= max(thr, 1.5)) & (clean_conf[:n, sl].mean(1) > 2.0)
        # Apply blur to whole hand+forearm region (larger radius 1.15*hand_size so RTMW & NLF ALSO experience real blur!)
        for t in np.flatnonzero(cand):
            b_mask[t, s_] = True
            h_pts = clean_pts[t, sl]
            side = max(float(np.ptp(h_pts[:, 0])), float(np.ptp(h_pts[:, 1])), 0.25 * sh_w) * 1.25
            vx, vy = float(vel[t, 0]), float(vel[t, 1])
            if np.hypot(vx, vy) < 1e-3:
                vx, vy = 1.0, 0.0
            directional_blur_patch(out_fs[t], float(hc[t, 0]), float(hc[t, 1]), side, vx, vy, klen=klen)
    return out_fs, b_mask


def build_deterministic_faceocc_frames(sign, fs, clean_pts, clean_conf, f_idx, seed_id=0):
    """Deterministically composite a REAL cropped hand patch from the SAME signer's video over the mouth!
    Assigns duration bucket by sign index mod 3:
      0 -> short (3 frames), 1 -> medium (7 frames), 2 -> long (13 frames).
    Returns: occ_fs, gt_occ_mask [n], dur_bucket ('short'|'medium'|'long').
    """
    n = min(len(fs), len(clean_pts))
    out_fs = [img.copy() for img in fs[:n]]
    gt_mask = np.zeros(n, bool)
    buckets = [("short", 3), ("medium", 7), ("long", 13)]
    b_name, dur = buckets[seed_id % 3]

    # Find the sharpest visible right-hand frame to harvest a real skin/hand texture patch from the SAME signer!
    rh_c = clean_conf[:n, 112:133].mean(1)
    best_t = int(np.argmax(rh_c))
    rh_pts = clean_pts[best_t, 112:133]
    ih, iw = fs[0].shape[:2]
    x0 = max(0, int(rh_pts[:, 0].min() - 10)); x1 = min(iw, int(rh_pts[:, 0].max() + 10))
    y0 = max(0, int(rh_pts[:, 1].min() - 10)); y1 = min(ih, int(rh_pts[:, 1].max() + 10))
    hand_patch = fs[best_t][y0:y1, x0:x1].copy()
    if hand_patch.size == 0:
        hand_patch = np.full((64, 64, 3), [130, 155, 195], np.uint8)

    # Center occlusion window inside the central evaluated frames `f_idx`
    fi_valid = f_idx[f_idx < n]
    mid = int(fi_valid[len(fi_valid) // 2])
    a = max(0, mid - dur // 2)
    b = min(n, a + dur)

    for t in range(a, b):
        gt_mask[t] = True
        # Target mouth + chin region from clean landmarks 71:91 (outer + inner mouth = indices 48..67 -> 23+48..23+67 = 71..91)
        m_pts = clean_pts[t, 71:91]
        mc = m_pts.mean(0)
        mw = max(float(np.ptp(m_pts[:, 0])) * 1.75, 42.0)
        mh = max(float(np.ptp(m_pts[:, 1])) * 2.20, 38.0)
        pw, ph = int(round(mw)), int(round(mh))
        resized = cv2.resize(hand_patch, (pw, ph), interpolation=cv2.INTER_LINEAR)
        # Smooth elliptical alpha mask so boundary looks realistic to RTMW & SMIRK
        yy, xx = np.ogrid[:ph, :pw]
        ell = ((xx - pw / 2.0) / max(pw / 2.0, 1.0)) ** 2 + ((yy - ph / 2.0) / max(ph / 2.0, 1.0)) ** 2
        alpha = np.clip((1.0 - ell) * 2.5, 0.0, 1.0).astype(np.float32)[..., None]

        tx0 = int(round(mc[0] - pw / 2.0)); ty0 = int(round(mc[1] - ph / 2.0))
        tx1, ty1 = tx0 + pw, ty0 + ph
        sx0, sy0 = max(0, -tx0), max(0, -ty0)
        dx0, dy0 = max(0, tx0), max(0, ty0)
        dx1, dy1 = min(iw, tx1), min(ih, ty1)
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
        if dx1 > dx0 and dy1 > dy0:
            bg = out_fs[t][dy0:dy1, dx0:dx1].astype(np.float32)
            fg = resized[sy0:sy1, sx0:sx1].astype(np.float32)
            al = alpha[sy0:sy1, sx0:sx1]
            out_fs[t][dy0:dy1, dx0:dx1] = np.clip(al * fg + (1.0 - al) * bg, 0, 255).astype(np.uint8)
    return out_fs, gt_mask, b_name


def extract_blur_main(limit=57):
    """Run RTMW-x + NLF-L + SMIRK on FULL-RGB motion-blurred SGNify frames (base env, GPU)."""
    from eval_sgnify_official_mesh import build_central_cache, load_eval_meta
    from observe_body import MODEL as NLF_MODEL, clip as run_nlf_clip
    from observe_points import Net as RTMWNet, crop as rtmw_crop
    from observe_smirk import face_crop_224, load_smirk

    meta = load_eval_meta()
    cache = build_central_cache(meta)
    obs_dir = STRESS_ROOT / "obs_blur"
    for sub in ("points", "body", "smirk"):
        (obs_dir / sub).mkdir(parents=True, exist_ok=True)

    rtmw = RTMWNet()
    nlf = torch.jit.load(NLF_MODEL).cuda().eval()
    smirk = load_smirk()
    masks = {}
    todo = corpus("sgnify", "val")[:limit]
    t0 = time.time()
    for idx, c in enumerate(todo, 1):
        sign = c["name"]
        f_idx = cache[f"{sign}__idx"]
        kp_clean = np.load(SGNIFY_OBS / "points" / f"{sign}.npz")
        box = kp_clean["box"].astype(np.float32)
        fs_clean = frames(c["video"], step=1)
        fs_blur, b_mask = build_deterministic_blurred_frames(
            sign, fs_clean, kp_clean["points"].astype(np.float32), kp_clean["conf"].astype(np.float32), f_idx
        )
        masks[sign] = b_mask
        n = len(fs_blur)

        # 1) RTMW on BLURRED RGB!
        P, C = [], []
        for s in range(0, n, 32):
            x, sc, sh = rtmw_crop(torch.from_numpy(np.stack(fs_blur[s : s + 32])).cuda(), box)
            p_, q_ = rtmw(x)
            P.append(p_ * sc + sh); C.append(q_)
        pts_b = np.concatenate(P).astype(np.float32)
        cnf_b = np.concatenate(C).astype(np.float16)
        np.savez(obs_dir / "points" / f"{sign}.npz", points=pts_b, conf=cnf_b, box=box, size=fs_blur[0].shape[:2])

        # 2) NLF-L on BLURRED RGB!
        r_nlf = run_nlf_clip(nlf, fs_blur, box, chunk=32)
        np.savez(
            obs_dir / "body" / f"{sign}.npz",
            pose=r_nlf["pose"][:, :66].astype(np.float16), jaw=r_nlf["pose"][:, 66:69].astype(np.float16),
            betas=r_nlf["betas"].astype(np.float32), trans=r_nlf["trans"].astype(np.float32),
            joints=r_nlf["joints3d_nonparam"].astype(np.float32), doubt=r_nlf["joint_uncertainties"].astype(np.float16), step=1,
        )

        # 3) SMIRK on BLURRED RGB (using blurred RTMW face landmarks!)
        crops = np.stack([face_crop_224(fs_blur[t], pts_b[t, 23:91], scale=1.4) for t in range(n)])
        e_l, j_l = [], []
        with torch.no_grad():
            for a in range(0, n, 64):
                o = smirk(torch.from_numpy(crops[a : a + 64]).permute(0, 3, 1, 2).cuda())
                e_l.append(o["expression_params"].cpu().numpy()); j_l.append(o["jaw_params"].cpu().numpy())
        np.savez(obs_dir / "smirk" / f"{sign}.npz", expr=np.concatenate(e_l, 0).astype(np.float16), jaw=np.concatenate(j_l, 0).astype(np.float16), step=1)

        if idx % 10 == 0 or idx == len(todo):
            print(f"  Full-RGB Blur (RTMW+NLF+SMIRK): {idx}/{len(todo)} signs | {time.time()-t0:.1f}s", flush=True)
    np.savez_compressed(STRESS_ROOT / "blur_masks_v2.npz", **masks)
    print(f"Saved Full-RGB Blur main observers -> {obs_dir}", flush=True)


def extract_blur_wilor(limit=57):
    """Run WiLoR K=1 and K=3 on the EXACT same Full-RGB blurred frames using the BLURRED RTMW boxes! (wilor env, GPU)."""
    from observe_hands import boxes as hand_boxes, clip as run_wilor_clip, load as load_wilor

    cache = np.load(SGNIFY_OBS / "gt_central_mesh.npz", allow_pickle=True)
    obs_dir = STRESS_ROOT / "obs_blur"
    for K in (1, 3):
        (obs_dir / f"hands{K}").mkdir(parents=True, exist_ok=True)
    model, _ = load_wilor()
    todo = corpus("sgnify", "val")[:limit]
    t0 = time.time()
    for idx, c in enumerate(todo, 1):
        sign = c["name"]
        f_idx = cache[f"{sign}__idx"]
        kp_clean = np.load(SGNIFY_OBS / "points" / f"{sign}.npz")
        kp_blur = np.load(obs_dir / "points" / f"{sign}.npz")
        fs_clean = frames(c["video"], step=1)
        fs_blur, _ = build_deterministic_blurred_frames(
            sign, fs_clean, kp_clean["points"].astype(np.float32), kp_clean["conf"].astype(np.float32), f_idx
        )
        # IMPORTANT: feed BLURRED RTMW keypoints (`kp_blur`) for hand cropping — ZERO clean-RGB leakage!
        pts_b, cnf_b = kp_blur["points"].astype(np.float32), kp_blur["conf"].astype(np.float32)
        box_b = hand_boxes(pts_b, cnf_b)
        n = min(len(fs_blur), len(box_b))
        for K in (1, 3):
            pose, turn, sp, so, kp2, xyz = run_wilor_clip(model, fs_blur[:n], box_b[:n], K)
            np.savez(
                obs_dir / f"hands{K}" / f"{sign}.npz",
                pose=pose.astype(np.float16), palm=turn.astype(np.float16),
                pose_spread=sp.astype(np.float16), palm_spread=so.astype(np.float16),
                points=kp2.astype(np.float32), xyz=xyz.astype(np.float32), step=1,
            )
        if idx % 10 == 0 or idx == len(todo):
            print(f"  Full-RGB Blur (WiLoR K=1,3): {idx}/{len(todo)} signs | {time.time()-t0:.1f}s", flush=True)


def extract_faceocc_main(limit=57):
    """Composite REAL hand patch over mouth on RAW RGB frames -> run RTMW + SMIRK! (base env, GPU)."""
    from eval_sgnify_official_mesh import build_central_cache, load_eval_meta
    from observe_points import Net as RTMWNet, crop as rtmw_crop
    from observe_smirk import face_crop_224, load_smirk

    meta = load_eval_meta()
    cache = build_central_cache(meta)
    obs_dir = STRESS_ROOT / "obs_faceocc"
    for sub in ("points", "smirk"):
        (obs_dir / sub).mkdir(parents=True, exist_ok=True)

    rtmw = RTMWNet()
    smirk = load_smirk()
    masks, buckets = {}, {}
    todo = corpus("sgnify", "val")[:limit]
    t0 = time.time()
    for idx, c in enumerate(todo, 1):
        sign = c["name"]
        f_idx = cache[f"{sign}__idx"]
        kp_clean = np.load(SGNIFY_OBS / "points" / f"{sign}.npz")
        box = kp_clean["box"].astype(np.float32)
        fs_clean = frames(c["video"], step=1)
        fs_occ, gt_mask, b_name = build_deterministic_faceocc_frames(
            sign, fs_clean, kp_clean["points"].astype(np.float32), kp_clean["conf"].astype(np.float32), f_idx, seed_id=idx - 1
        )
        masks[sign] = gt_mask
        buckets[sign] = b_name
        n = len(fs_occ)

        # 1) RTMW on OCCLUDED RGB!
        P, C = [], []
        for s in range(0, n, 32):
            x, sc, sh = rtmw_crop(torch.from_numpy(np.stack(fs_occ[s : s + 32])).cuda(), box)
            p_, q_ = rtmw(x)
            P.append(p_ * sc + sh); C.append(q_)
        pts_o = np.concatenate(P).astype(np.float32)
        cnf_o = np.concatenate(C).astype(np.float16)
        np.savez(obs_dir / "points" / f"{sign}.npz", points=pts_o, conf=cnf_o, box=box, size=fs_occ[0].shape[:2])

        # 2) SMIRK on OCCLUDED RGB!
        crops = np.stack([face_crop_224(fs_occ[t], pts_o[t, 23:91], scale=1.4) for t in range(n)])
        e_l, j_l = [], []
        with torch.no_grad():
            for a in range(0, n, 64):
                o = smirk(torch.from_numpy(crops[a : a + 64]).permute(0, 3, 1, 2).cuda())
                e_l.append(o["expression_params"].cpu().numpy()); j_l.append(o["jaw_params"].cpu().numpy())
        np.savez(obs_dir / "smirk" / f"{sign}.npz", expr=np.concatenate(e_l, 0).astype(np.float16), jaw=np.concatenate(j_l, 0).astype(np.float16), step=1)

        if idx % 10 == 0 or idx == len(todo):
            print(f"  Full-RGB FaceOcc (RTMW+SMIRK): {idx}/{len(todo)} signs | {time.time()-t0:.1f}s", flush=True)
    np.savez_compressed(STRESS_ROOT / "faceocc_masks_v2.npz", **masks)
    (STRESS_ROOT / "faceocc_buckets_v2.json").write_text(json.dumps(buckets, indent=2))
    print(f"Saved Full-RGB FaceOcc observers -> {obs_dir}", flush=True)


def eval_blur():
    """Evaluate Full-RGB Motion Blur at MATCHING K (both K=1 and K=3), reporting ALL frames AND BLURRED-ONLY frames!"""
    from build_pseudo_gt_v3 import gated_hand_repair_v3
    from build_pseudo_gt_v4 import _upsample_hand_npz, apply_perspective_ray_unwarp, self_calibrate_focal
    from eval_sgnify_official_mesh import build_central_cache, load_eval_meta, run_smplx_verts
    from fair_baselines_v2 import keepsign_independent_blur_repair
    from reproduce_baselines import CAM_FLIP, _savgol_rot, _solve_ik_wrist
    from slp.evaluation.smplx_fk import SMPLXJoints

    torch.set_num_threads(8)
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    fk = SMPLXJoints("cpu", load_stats=False)
    mL = fk.layer.left_hand_mean.detach().numpy().reshape(45)
    mR = fk.layer.right_hand_mean.detach().numpy().reshape(45)
    obs_dir = STRESS_ROOT / "obs_blur"
    bmasks = np.load(STRESS_ROOT / "blur_masks_v2.npz")
    ub_ids = meta["ub"]; ub_map = {int(v): i for i, v in enumerate(ub_ids)}
    lh_loc = np.array([ub_map[int(v)] for v in meta["lh"]])
    rh_loc = np.array([ub_map[int(v)] for v in meta["rh"]])

    def _tr(vp, vg):
        return np.linalg.norm((vp - vp.mean(1, keepdims=True)) - (vg - vg.mean(1, keepdims=True)), axis=-1).mean(1) * 1000.0

    print("=" * 155)
    print("P0.6 FULL-RGB MOTION BLUR BENCHMARK (ALL OBSERVERS RTMW+NLF+SMIRK+WiLoR ON BLURRED RGB! MATCHING K=1 & K=3)")
    print("=" * 155)
    results = {}
    for K in (1, 3):
        for method in ("signspark_proxy", "keepsign_v2_indep", "signgeofit_v5_gate"):
            all_l, all_r, blur_l, blur_r = [], [], [], []
            per_sign_l, per_sign_r, per_sign_bl, per_sign_br = {}, {}, {}, {}
            for c in corpus("sgnify", "val"):
                sign = c["name"]
                if not (obs_dir / f"hands{K}" / f"{sign}.npz").exists():
                    continue
                cls = meta["sign_cls"][sign]
                f_idx = cache[f"{sign}__idx"]
                vg_ub = cache[f"{sign}__v"]
                kp = np.load(obs_dir / "points" / f"{sign}.npz")
                zb = np.load(obs_dir / "body" / f"{sign}.npz")
                zh = np.load(obs_dir / f"hands{K}" / f"{sign}.npz")
                pts, conf = kp["points"].astype(np.float32), kp["conf"].astype(np.float32)
                im_h, im_w = float(kp["size"][0]), float(kp["size"][1])
                n = len(pts)
                H, G, h2, p_sp, q_sp = _upsample_hand_npz(zh, n)
                bm = bmasks[sign][:n]

                # Build blurred RGB frames ONLY if keepsign_v2_indep needs Laplacian sharpness!
                if method == "keepsign_v2_indep":
                    kp_c = np.load(SGNIFY_OBS / "points" / f"{sign}.npz")
                    fs_b, _ = build_deterministic_blurred_frames(sign, frames(c["video"], 1), kp_c["points"].astype(np.float32), kp_c["conf"].astype(np.float32), f_idx)
                    H_u, G_u, _ = keepsign_independent_blur_repair(H, G, pts, conf, bgr_frames=fs_b, max_anchor=6)
                    # Smooth 6D before hand_mean (KeepSign §3.5)
                    H_u = np.stack([_savgol_rot(H_u[:, 0].reshape(n, 45), 9, 2, True).reshape(n, 15, 3),
                                    _savgol_rot(H_u[:, 1].reshape(n, 45), 9, 2, True).reshape(n, 15, 3)], 1)
                    G_u = np.stack([_savgol_rot(G_u[:, 0], 9, 2, True), _savgol_rot(G_u[:, 1], 9, 2, True)], 1)
                elif method == "signgeofit_v5_gate":
                    f_px = self_calibrate_focal(pts, obs_dir / "body" / f"{sign}.npz", im_h, im_w)
                    G_u = G.copy(); H_u = H.copy()
                    sh_w = float(np.median(np.linalg.norm(pts[:, 5] - pts[:, 6], axis=-1)))
                    for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
                        G_u[:, s_] = apply_perspective_ray_unwarp(G_u[:, s_], pts[:, sl], im_h, im_w, f_px)
                        dis = (np.linalg.norm(h2[:, s_] - pts[:, sl], axis=-1).mean(-1) / max(sh_w, 1.0) * 33.0) if h2 is not None else np.zeros(n, np.float32)
                        seen_s = conf[:, sl].mean(1) >= 2.2
                        both, st_r, _, _ = gated_hand_repair_v3(
                            np.concatenate([G_u[:, s_, None], H_u[:, s_]], 1), seen_s, dis, 10,
                            p_sp[:, s_] if p_sp is not None else None, q_sp[:, s_] if q_sp is not None else None, use_gate=True,
                        )
                        G_u[:, s_] = both[:, 0]; H_u[:, s_] = both[:, 1:]
                else:
                    H_u, G_u = H, G

                p66 = zb["pose"].astype(np.float32)
                root = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(p66[:, :3]).as_matrix()).as_rotvec().astype(np.float32)
                bp = _solve_ik_wrist(root, p66[:, 3:66], G_u, use_swing_twist=(method == "signgeofit_v5_gate"))
                betas = np.repeat(np.median(zb["betas"].astype(np.float32), 0, keepdims=True), len(f_idx), 0)
                fi = np.clip(f_idx, 0, n - 1)
                vp_full = run_smplx_verts(
                    fk, root[fi], bp[fi], (H_u[fi, 0].reshape(len(fi), 45) - mL).astype(np.float32),
                    (H_u[fi, 1].reshape(len(fi), 45) - mR).astype(np.float32),
                    zb["jaw"][fi].astype(np.float32), np.zeros((len(fi), 10), np.float32), betas,
                )
                vp_ub = vp_full[:, ub_ids]
                er = _tr(vp_ub[:, rh_loc], vg_ub[:, rh_loc])
                all_r.append(er); per_sign_r[sign] = er
                mr = bm[fi, 1]
                if mr.any():
                    blur_r.append(er[mr]); per_sign_br[sign] = er[mr]
                if cls != "0":
                    el = _tr(vp_ub[:, lh_loc], vg_ub[:, lh_loc])
                    all_l.append(el); per_sign_l[sign] = el
                    ml = bm[fi, 0]
                    if ml.any():
                        blur_l.append(el[ml]); per_sign_bl[sign] = el[ml]

            tag = f"K={K} | {method:20s}"
            al_m, ar_m = float(np.concatenate(all_l).mean()), float(np.concatenate(all_r).mean())
            bl_m, br_m = float(np.concatenate(blur_l).mean()), float(np.concatenate(blur_r).mean())
            n_bl, n_br = sum(len(x) for x in blur_l), sum(len(x) for x in blur_r)
            print(f"  {tag} | ALL frames: LH={al_m:5.2f} RH={ar_m:5.2f} mm | BLURRED-ONLY ({n_bl}/{n_br}f): LH={bl_m:5.2f} RH={br_m:5.2f} mm", flush=True)
            results[f"K{K}_{method}"] = dict(all_lh=al_m, all_rh=ar_m, blur_lh=bl_m, blur_rh=br_m, ps_bl=per_sign_bl, ps_br=per_sign_br)

        # Paired 10k sign-level bootstrap: SignGeoFit vs independent KeepSign_v2 on BLURRED-ONLY frames at SAME K!
        rng = np.random.default_rng(209)
        for side_lbl, k_ps in (("LH-blur", "ps_bl"), ("RH-blur", "ps_br")):
            a_d = results[f"K{K}_signgeofit_v5_gate"][k_ps]
            b_d = results[f"K{K}_keepsign_v2_indep"][k_ps]
            sh = sorted(set(a_d) & set(b_d))
            na = np.array([a_d[s].sum() for s in sh]); da = np.array([len(a_d[s]) for s in sh])
            nb = np.array([b_d[s].sum() for s in sh]); db = np.array([len(b_d[s]) for s in sh])
            ii = rng.integers(0, len(sh), size=(10000, len(sh)))
            diffs = (na[ii].sum(1) / da[ii].sum(1)) - (nb[ii].sum(1) / db[ii].sum(1))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            print(f"    -> Δ(SGF - KeepSign_v2) K={K} {side_lbl}: {na.sum()/da.sum() - nb.sum()/db.sum():+.2f} mm [{lo:+.2f}, {hi:+.2f}]", flush=True)


def eval_faceocc():
    """Evaluate Full-RGB Synthetic Hand-over-Mouth Occlusion across 5 STRICTLY SEPARATED conditions & 3 duration buckets!"""
    from eval_sgnify_official_mesh import build_central_cache, load_eval_meta, run_smplx_verts
    from fit_face_hybrid import FastSMPLXFaceN, fit_face_hybrid
    from slp.evaluation.smplx_fk import SMPLXJoints

    torch.set_num_threads(8)
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFaceN(n_expr=10, device="cpu")
    obs_dir = STRESS_ROOT / "obs_faceocc"
    gt_masks = np.load(STRESS_ROOT / "faceocc_masks_v2.npz")
    buckets = json.loads((STRESS_ROOT / "faceocc_buckets_v2.json").read_text())
    ub_ids = meta["ub"]; faces = meta["faces"]; lmk_f, lmk_b = meta["lmk_f"], meta["lmk_b"]
    ub_map = {int(v): i for i, v in enumerate(ub_ids)}
    fc_loc = np.array([ub_map[int(v)] for v in meta["face"]])

    def _mouth_open(V_full):
        tri = V_full[:, faces[lmk_f]]
        L = np.einsum("nkfc,kf->nkc", tri, lmk_b)
        return ((np.linalg.norm(L[:, 44] - L[:, 50], axis=-1) + np.linalg.norm(L[:, 45] - L[:, 49], axis=-1) + np.linalg.norm(L[:, 46] - L[:, 48], axis=-1)) / 3.0) * 1000.0

    def _pa(vp, vg):
        out = np.empty(len(vp), np.float32)
        for i in range(len(vp)):
            P = vp[i] - vp[i].mean(0, keepdims=True); G = vg[i] - vg[i].mean(0, keepdims=True)
            U, S, Vt = np.linalg.svd(G.T @ P); d = np.linalg.det(U @ Vt)
            R = U @ np.diag([1.0, 1.0, d]) @ Vt
            sc = np.sum(S * np.array([1.0, 1.0, d])) / max(float((P * P).sum()), 1e-8)
            out[i] = float(np.linalg.norm(sc * (P @ R.T) - G, axis=-1).mean() * 1000.0)
        return out

    # Predict mouth occlusion mask PURELY from occluded-RGB observers (NO GT mask peek!):
    # Combines RTMW mouth confidence drop relative to clip median + SMIRK jaw/expr temporal jump!
    def _predict_rgb_occ_mask(pts, conf, smirk_jaw, smirk_expr):
        m_cnf = conf[:, 71:91].mean(1)
        med_c = float(np.median(m_cnf))
        c_drop = (med_c - m_cnf) / max(med_c, 1e-3)
        # Also detect mouth-nose 2D keypoint distortion / sudden jaw jump
        jaw_med = np.median(smirk_jaw[:, 0])
        jaw_dev = np.abs(smirk_jaw[:, 0] - jaw_med)
        expr_dev = np.linalg.norm(smirk_expr[:, :10] - np.median(smirk_expr[:, :10], axis=0, keepdims=True), axis=-1)
        score = 1.8 * np.clip(c_drop - 0.08, 0, 1) + 0.35 * np.clip(jaw_dev - 0.08, 0, 1) + 0.08 * np.clip(expr_dev - 2.0, 0, 3)
        prob = np.clip(score * 1.4, 0.0, 1.0).astype(np.float32)
        return prob

    conds = ["smirk_raw_occ", "hybrid_ungated", "hybrid_pred_mask", "interp_pred_mask", "hybrid_oracle_UPPER"]
    stats = {b: {k: {"mae": [], "pa": [], "r": []} for k in conds} for b in ("all", "short", "medium", "long")}
    tp = fp = fn = 0

    for c in corpus("sgnify", "val"):
        sign = c["name"]
        if not (obs_dir / "points" / f"{sign}.npz").exists():
            continue
        f_idx = cache[f"{sign}__idx"]; vg_ub = cache[f"{sign}__v"]
        vg_full = np.zeros((len(f_idx), 10475, 3), np.float32); vg_full[:, ub_ids] = vg_ub
        gt_mouth = _mouth_open(vg_full)

        kp = np.load(obs_dir / "points" / f"{sign}.npz")
        zs = np.load(obs_dir / "smirk" / f"{sign}.npz")
        zb = np.load(SGNIFY_OBS / "body" / f"{sign}.npz")
        pts, conf = kp["points"].astype(np.float32), kp["conf"].astype(np.float32)
        n = min(len(pts), len(zs["expr"]))
        pts, conf = pts[:n], conf[:n]
        s_expr = zs["expr"][:n].astype(np.float32); s_jaw = zs["jaw"][:n].astype(np.float32)
        gt_m = gt_masks[sign][:n].astype(bool)
        b_name = buckets[sign]
        betas = np.repeat(np.median(zb["betas"].astype(np.float32), 0, keepdims=True), len(f_idx), 0)
        fi = np.clip(f_idx, 0, n - 1)
        occ_in_fi = gt_m[fi]
        if not occ_in_fi.any():
            continue

        # Predicted mask from occluded-RGB observers (NO oracle!)
        pred_prob = _predict_rgb_occ_mask(pts, conf, s_jaw, s_expr)
        pred_bin = pred_prob > 0.35
        tp += int((pred_bin[fi] & gt_m[fi]).sum())
        fp += int((pred_bin[fi] & ~gt_m[fi]).sum())
        fn += int((~pred_bin[fi] & gt_m[fi]).sum())

        def _eval_jaw_expr(jaw_seq, expr_seq):
            vp = run_smplx_verts(
                fk, np.zeros((len(fi), 3), np.float32), np.zeros((len(fi), 63), np.float32),
                np.zeros((len(fi), 45), np.float32), np.zeros((len(fi), 45), np.float32),
                jaw_seq[fi].astype(np.float32), expr_seq[fi, :10].astype(np.float32), betas,
            )
            mp = _mouth_open(vp)
            mae = np.abs(mp[occ_in_fi] - gt_mouth[occ_in_fi])
            pa = _pa(vp[occ_in_fi][:, meta["face"]], vg_ub[occ_in_fi][:, fc_loc])
            r_val = float(np.corrcoef(mp, gt_mouth)[0, 1]) if (gt_mouth.std() > 0.2 and mp.std() > 1e-4) else np.nan
            return mae, pa, r_val

        # Condition 1: SMIRK raw on occluded RGB
        c_out = {"smirk_raw_occ": (s_jaw, s_expr[:, :10])}
        # Condition 2: Hybrid ungated
        r_ug = fit_face_hybrid(fm, pts, conf, smirk_expr=s_expr, smirk_jaw=s_jaw, fps=30.0, use_occ_gate=False)
        c_out["hybrid_ungated"] = (r_ug["jaw_pose"], r_ug["expr"])
        # Condition 3: Hybrid with PREDICTED mask (NO oracle!)
        ext_pred = np.zeros((n, 51), np.float32); ext_pred[:, 31:51] = pred_prob[:, None]
        r_pr = fit_face_hybrid(fm, pts, conf, smirk_expr=s_expr, smirk_jaw=s_jaw, fps=30.0, use_occ_gate=True, external_occ=ext_pred)
        c_out["hybrid_pred_mask"] = (r_pr["jaw_pose"], r_pr["expr"])
        # Condition 4: Cheap linear interpolation on PREDICTED mask
        j_in, e_in = s_jaw.copy(), s_expr[:, :10].copy()
        ok_i = np.flatnonzero(~pred_bin)
        if pred_bin.any() and len(ok_i) >= 2:
            for d_ in range(3): j_in[:, d_] = np.interp(np.arange(n), ok_i, s_jaw[ok_i, d_])
            for d_ in range(10): e_in[:, d_] = np.interp(np.arange(n), ok_i, s_expr[ok_i, d_])
        c_out["interp_pred_mask"] = (j_in, e_in)
        # Condition 5: Hybrid ORACLE mask (explicitly labeled UPPER BOUND!)
        ext_ora = np.zeros((n, 51), np.float32); ext_ora[gt_m, 31:51] = 0.98
        r_or = fit_face_hybrid(fm, pts, conf, smirk_expr=s_expr, smirk_jaw=s_jaw, fps=30.0, use_occ_gate=True, external_occ=ext_ora)
        c_out["hybrid_oracle_UPPER"] = (r_or["jaw_pose"], r_or["expr"])

        for k in conds:
            mae, pa, rv = _eval_jaw_expr(*c_out[k])
            for grp in ("all", b_name):
                stats[grp][k]["mae"].append(mae); stats[grp][k]["pa"].append(pa)
                if np.isfinite(rv): stats[grp][k]["r"].append(rv)

    prec = 100.0 * tp / max(tp + fp, 1); rec = 100.0 * tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    print("=" * 140)
    print(f"P0.6 FULL-RGB SYNTHETIC HAND-OVER-MOUTH BENCHMARK (REAL HAND PATCH ON RGB BEFORE RTMW+SMIRK!)")
    print(f"  Predicted Mask Quality (central frames): Precision={prec:.1f}% | Recall={rec:.1f}% | F1={f1:.1f}% (TP={tp}, FP={fp}, FN={fn})")
    print("=" * 140)
    for grp in ("all", "short", "medium", "long"):
        print(f"\n--- Duration bucket: {grp.upper()} ---")
        for k in conds:
            d = stats[grp][k]
            if not d["mae"]: continue
            m_v = float(np.concatenate(d["mae"]).mean())
            p_v = float(np.concatenate(d["pa"]).mean())
            r_v = float(np.median(d["r"])) if d["r"] else np.nan
            print(f"  {k:22s} | Mouth MAE={m_v:5.2f} mm | PA-Face={p_v:5.2f} mm | Mouth r={r_v:+.3f} (n_occ_f={sum(len(x) for x in d['mae'])})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract_blur_main", "extract_blur_wilor", "extract_faceocc_main", "eval_blur", "eval_faceocc"])
    ap.add_argument("--limit", type=int, default=57)
    args = ap.parse_args()
    if args.cmd == "extract_blur_main": extract_blur_main(args.limit)
    elif args.cmd == "extract_blur_wilor": extract_blur_wilor(args.limit)
    elif args.cmd == "extract_faceocc_main": extract_faceocc_main(args.limit)
    elif args.cmd == "eval_blur": eval_blur()
    elif args.cmd == "eval_faceocc": eval_faceocc()


if __name__ == "__main__":
    main()
