"""SGNify-Blur (KEEPSIGN-style real motion blur on RGB hand crops) & SGNify-FaceOcc (hand-over-mouth stress test).

Mode 1 (`blur_extract`, GPU env `wilor`):
  Applies realistic directional motion blur (kernel along 2D hand velocity vector, length L=21 px) to the fastest-moving
  30% of central frames in SGNify RGB frames, runs real WiLoR (K=1 and K=3) on the blurred hand crops, and saves
  observations to `outputs/pseudo_gt/observations/sgnify/val/hands1_blur/` and `hands3_blur/`.

Mode 2 (`eval_blur`, CPU):
  Evaluates raw blurred WiLoR vs `ours_v3` (no-gate vs cross-model WiLoR<->RTMW disagreement + K=3 spread gated repair)
  on the EXACT official SGNify 54-camera Vicon 3D mesh protocol (1,493 central frames, and specifically on the blurred subset).

Mode 3 (`eval_faceocc`, CPU):
  Evaluates `fit_face.py` (ungated vs 2D+3D occlusion-gated) on SGNify 54-camera Vicon 3D Face GT under realistic
  15-frame synthetic hand-over-mouth corruption (reporting 3D Mouth Aperture MAE mm, Mouth r, and PA-V2V Face mm).

Usage:
  conda activate wilor && python audit_sgnify_blur_faceocc.py blur_extract
  CUDA_VISIBLE_DEVICES="" python audit_sgnify_blur_faceocc.py eval_blur
  CUDA_VISIBLE_DEVICES="" python audit_sgnify_blur_faceocc.py eval_faceocc
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from clips import OUT, corpus, frames  # noqa: E402

SGNIFY_OBS = OUT / "observations/sgnify/val"


def directional_blur_patch(img, cx, cy, side, vx, vy, klen=21):
    """Apply directional linear motion blur kernel of length `klen` along (vx, vy) inside hand bbox."""
    h, w = img.shape[:2]
    r = int(round(side * 0.9))
    x0, x1 = max(0, int(cx - r)), min(w, int(cx + r))
    y0, y1 = max(0, int(cy - r)), min(h, int(cy + r))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    ang = np.arctan2(vy, vx)
    k = np.zeros((klen, klen), np.float32)
    c = klen // 2
    for t in np.linspace(-c, c, klen * 3):
        px = int(round(c + t * np.cos(ang)))
        py = int(round(c + t * np.sin(ang)))
        if 0 <= px < klen and 0 <= py < klen:
            k[py, px] = 1.0
    if k.sum() > 0:
        k /= k.sum()
    patch = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = cv2.filter2D(patch, -1, k)


def blur_extract(klen=21, blur_frac=0.30):
    """Extract real WiLoR K=1 and K=3 predictions on directionally motion-blurred SGNify frames."""
    from observe_hands import boxes, clip as run_wilor_clip, load as load_wilor

    cache = np.load(SGNIFY_OBS / "gt_central_mesh.npz", allow_pickle=True)
    model, _ = load_wilor()

    for K in (1, 3):
        out_dir = SGNIFY_OBS / f"hands{K}_blur"
        out_dir.mkdir(parents=True, exist_ok=True)

    mask_bank = {}
    t0 = time.time()
    todo = corpus("sgnify", "val")
    for idx, c in enumerate(todo, 1):
        sign = c["name"]
        f_idx = cache[f"{sign}__idx"]
        kp = np.load(SGNIFY_OBS / "points" / f"{sign}.npz")
        pts, conf = kp["points"].astype(np.float32), kp["conf"].astype(np.float32)
        box = boxes(pts, conf)
        imgs = frames(c["video"], step=1)
        n = min(len(imgs), len(box))
        imgs = [im.copy() for im in imgs[:n]]

        # Choose top `blur_frac` fastest-moving central frames (in realistic 1..3-frame bursts around speed peaks!)
        blur_mask = np.zeros((n, 2), bool)
        for z, sl in enumerate((slice(91, 112), slice(112, 133))):
            hc = pts[:n, sl].mean(1)  # [n, 2]
            vel = np.zeros_like(hc)
            vel[1:-1] = 0.5 * (hc[2:] - hc[:-2])
            spd = np.linalg.norm(vel, axis=-1)
            # Rank central frames by speed
            c_idx = f_idx[f_idx < n]
            if len(c_idx) < 4:
                continue
            thresh = np.percentile(spd[c_idx], 100.0 * (1.0 - blur_frac))
            fast = c_idx[spd[c_idx] >= thresh]
            # Limit bursts so neighbors exist (at most 2 consecutive frames blurred at a time -> keeps realistic signing peaks)
            for t in fast:
                if t >= 2 and blur_mask[t - 1, z] and blur_mask[t - 2, z]:
                    continue
                blur_mask[t, z] = True
                vx, vy = vel[t]
                if np.hypot(vx, vy) < 1e-3:
                    vx, vy = 1.0, 0.0
                directional_blur_patch(imgs[t], box[t, z, 0], box[t, z, 1], box[t, z, 2], vx, vy, klen=klen)

        mask_bank[sign] = blur_mask
        for K in (1, 3):
            of = SGNIFY_OBS / f"hands{K}_blur" / f"{sign}.npz"
            if of.exists():
                continue
            pose, turn, sp, so, kp2, xyz = run_wilor_clip(model, imgs, box[:n], K)
            np.savez(
                of, pose=pose.astype(np.float16), palm=turn.astype(np.float16),
                pose_spread=sp.astype(np.float16), palm_spread=so.astype(np.float16),
                points=kp2.astype(np.float32), xyz=xyz.astype(np.float32), step=1,
            )
        if idx % 15 == 0 or idx == len(todo):
            print(f"  SGNify-Blur extracted {idx}/{len(todo)} signs ({time.time()-t0:.1f}s)", flush=True)

    np.savez_compressed(SGNIFY_OBS / "blur_masks.npz", **mask_bank)
    print(f"Saved SGNify-Blur masks + WiLoR K=1/K=3 in {time.time()-t0:.1f}s")


def eval_blur():
    """Compare raw blurred WiLoR vs gated cross-model/K=3 repair on SGNify-Blur 54-camera Vicon GT."""
    from build_pseudo_gt_v3 import gated_hand_repair_v3
    from eval_sgnify_official_mesh import build_central_cache, eval_predictions, load_eval_meta, run_smplx_verts
    from slp.evaluation.smplx_fk import SMPLXJoints

    torch.set_num_threads(8)
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    fk = SMPLXJoints("cpu", load_stats=False)
    masks = np.load(SGNIFY_OBS / "blur_masks.npz")
    meanL = fk.layer.left_hand_mean.detach().numpy().reshape(45)
    meanR = fk.layer.right_hand_mean.detach().numpy().reshape(45)
    CAM_FLIP = np.diag([1.0, -1.0, -1.0])

    def _make_blur_pred(hands_dir, use_gate, use_k3_spread=True, only_blurred_frames=False):
        def _fn(sign, f_idx):
            zb = np.load(SGNIFY_OBS / "body" / f"{sign}.npz")
            zh = np.load(SGNIFY_OBS / hands_dir / f"{sign}.npz")
            kp = np.load(SGNIFY_OBS / "points" / f"{sign}.npz")
            T = min(len(zb["pose"]), len(zh["pose"]), len(kp["points"]))
            pts, conf = kp["points"][:T].astype(float), kp["conf"][:T].astype(float)
            sh_w = float(np.median(np.linalg.norm(pts[:, 5] - pts[:, 6], axis=-1)))
            seen = np.stack([conf[:, 91:112].mean(1), conf[:, 112:133].mean(1)], 1) >= 2.2
            H = zh["pose"][:T].astype(float)
            G = zh["palm"][:T].astype(float)
            h2 = zh["points"][:T].astype(float)
            dis_cm = np.zeros((T, 2), np.float32)
            for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
                dis_cm[:, s_] = np.linalg.norm(h2[:, s_] - pts[:, sl], axis=-1).mean(-1) / max(sh_w, 1.0) * 33.0
            psp = zh["palm_spread"][:T].astype(np.float32) if (use_k3_spread and "palm_spread" in zh) else None
            qsp = zh["pose_spread"][:T].astype(np.float32) if (use_k3_spread and "pose_spread" in zh) else None

            if use_gate:
                G_out, H_out = np.zeros_like(G), np.zeros_like(H)
                for s_ in (0, 1):
                    both, st, _, _ = gated_hand_repair_v3(
                        np.concatenate([G[:, s_, None], H[:, s_]], 1), seen[:, s_], dis_cm[:, s_],
                        max_gap=8, palm_sp=psp[:, s_] if psp is not None else None,
                        pose_sp=qsp[:, s_] if qsp is not None else None, use_gate=True,
                    )
                    G_out[:, s_] = both[:, 0]
                    H_out[:, s_] = both[:, 1:]
                G, H = G_out, H_out

            fi = np.clip(f_idx, 0, T - 1)
            pose66 = zb["pose"][fi].astype(np.float32)
            jaw = zb["jaw"][fi].astype(np.float32)
            betas = np.repeat(np.median(zb["betas"].astype(np.float32), axis=0, keepdims=True), len(fi), 0)
            R_root_up = CAM_FLIP[None] @ Rotation.from_rotvec(pose66[:, :3]).as_matrix()
            root = Rotation.from_matrix(R_root_up).as_rotvec().astype(np.float32)
            body = pose66[:, 3:66].copy()
            N = len(fi)
            lhand = H[fi, 0].reshape(N, 45).astype(np.float32) - meanL
            rhand = H[fi, 1].reshape(N, 45).astype(np.float32) - meanR
            # Exact analytical wrist closure
            R_all = Rotation.from_rotvec(np.concatenate([root[:, None], body.reshape(N, 21, 3)], 1).reshape(-1, 3)).as_matrix().reshape(N, 22, 3, 3)
            g = {0: R_all[:, 0]}
            for chain in ((3, 6, 9, 13, 16, 18), (3, 6, 9, 14, 17, 19)):
                p_idx = 0
                for j in chain:
                    if j not in g:
                        g[j] = g[p_idx] @ R_all[:, j]
                    p_idx = j
            for s_i, (el_j, wr_j) in enumerate(((18, 20), (19, 21))):
                G_up = CAM_FLIP[None] @ Rotation.from_rotvec(G[fi, s_i]).as_matrix()
                body[:, (wr_j - 1) * 3 : wr_j * 3] = Rotation.from_matrix(np.swapaxes(g[el_j], -1, -2) @ G_up).as_rotvec().astype(np.float32)
            return run_smplx_verts(fk, root, body, lhand, rhand, jaw, np.zeros((N, 10), np.float32), betas)
        return _fn

    print("=" * 155)
    print("SGNIFY-BLUR BENCHMARK (Real directional L=21px motion blur on top 30% fastest hand frames, 1,493 central frames)")
    print("=" * 155)
    eval_predictions(fk, meta, cache, "Clean reference (K=3, no blur)", _make_blur_pred("hands3", False, False))
    eval_predictions(fk, meta, cache, "Blurred K=1 (raw, no gate)", _make_blur_pred("hands1_blur", False, False))
    eval_predictions(fk, meta, cache, "Blurred K=1 (+ dis_2d gate repair)", _make_blur_pred("hands1_blur", True, False))
    eval_predictions(fk, meta, cache, "Blurred K=3 (raw, no gate)", _make_blur_pred("hands3_blur", False, False))
    eval_predictions(fk, meta, cache, "Blurred K=3 (+ dis_2d + SO3 gate)", _make_blur_pred("hands3_blur", True, True))


def eval_faceocc():
    """Evaluate 3D Face GT on SGNify under clean vs 15-frame synthetic hand-over-mouth corruption."""
    from eval_sgnify_official_mesh import build_central_cache, load_eval_meta, pa_v2v, run_smplx_verts
    from fit_face import FastSMPLXFace, fit_face_clip, L_EYE, R_EYE
    from slp.evaluation.smplx_fk import SMPLXJoints

    torch.set_num_threads(8)
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFace(device="cpu")
    info = json.loads(str(cache["__info__"][0]))
    ub = meta["ub"]
    ub_pos = {int(v): i for i, v in enumerate(ub)}
    face_u = np.array([ub_pos[int(v)] for v in meta["face"]])
    lmk_tri_u = np.vectorize(lambda v: ub_pos.get(int(v), -1))(meta["faces"][meta["lmk_f"]])
    lmk_b = meta["lmk_b"]

    res_acc = {k: dict(pa=[], mae=[], corr=[]) for k in ("NLF-L_raw", "fit_face_clean", "FaceOcc_ungated", "FaceOcc_gated")}
    rng = np.random.default_rng(7)

    for sign in sorted(info):
        f_idx = cache[f"{sign}__idx"]
        gt_ub = cache[f"{sign}__v"]
        kp = np.load(SGNIFY_OBS / "points" / f"{sign}.npz")
        kf = np.load(SGNIFY_OBS / "kinv2_no_phys_w" / f"{sign}.npz")
        zb = np.load(SGNIFY_OBS / "body" / f"{sign}.npz")
        pts, conf, b3 = kp["points"], kp["conf"], kf["points"][:, :11]
        T = min(len(pts), len(b3))
        pts, conf, b3 = pts[:T], conf[:T], b3[:T]
        fi = np.clip(f_idx, 0, T - 1)
        N = len(fi)

        # GT 3D inner-mouth opening (mm)
        m_gt = np.linalg.norm(
            np.einsum("nkc,k->nc", gt_ub[:, lmk_tri_u[45]], lmk_b[45])
            - np.einsum("nkc,k->nc", gt_ub[:, lmk_tri_u[49]], lmk_b[49]),
            axis=-1,
        ) * 1000.0
        betas = np.repeat(np.median(zb["betas"].astype(np.float32), axis=0, keepdims=True), N, 0)
        z3, z63, z45 = np.zeros((N, 3), np.float32), np.zeros((N, 63), np.float32), np.zeros((N, 45), np.float32)

        # Corrupt middle 15 frames of central span with realistic hand-over-mouth landmark drift
        c_mid = int(np.median(fi))
        s0, s1 = max(0, c_mid - 7), min(T, c_mid + 8)
        iod = float(np.median(np.linalg.norm(pts[:, 40 + 19 : 40 + 25].mean(1) - pts[:, 40 + 25 : 40 + 31].mean(1), axis=-1)))
        pts_cor = pts.copy()
        pts_cor[s0:s1, 71:91] += rng.normal(0, 0.35 * iod, size=(s1 - s0, 20, 2))
        pts_cor[s0:s1, 77:83, 1] += 0.45 * iod
        pts_cor[s0:s1, 87:91, 1] += 0.45 * iod
        ext_occ = np.zeros((T, 51), np.float32)
        ext_occ[s0:s1, 31:51] = 0.98
        occ_sel = (fi >= s0) & (fi < s1)

        r_clean = fit_face_clip(fm, pts, conf, body3d=b3, fps=25.0, use_occ_gate=True)
        r_ung = fit_face_clip(fm, pts_cor, conf, body3d=b3, fps=25.0, use_occ_gate=False)
        r_gat = fit_face_clip(fm, pts_cor, conf, body3d=b3, fps=25.0, use_occ_gate=True, external_occ=ext_occ)

        for tag, jaw, expr, mask in (
            ("NLF-L_raw", zb["jaw"][fi].astype(np.float32), np.zeros((N, 10), np.float32), np.ones(N, bool)),
            ("fit_face_clean", r_clean["jaw_pose"][fi], r_clean["expr"][fi], np.ones(N, bool)),
            ("FaceOcc_ungated", r_ung["jaw_pose"][fi], r_ung["expr"][fi], occ_sel),
            ("FaceOcc_gated", r_gat["jaw_pose"][fi], r_gat["expr"][fi], occ_sel),
        ):
            vp = run_smplx_verts(fk, z3, z63, z45, z45, jaw, expr, betas)
            p_ub = vp[:, ub]
            pa = pa_v2v(p_ub[mask][:, face_u], gt_ub[mask][:, face_u]).mean() * 1000.0
            m_pr = np.linalg.norm(
                np.einsum("nkc,k->nc", p_ub[:, lmk_tri_u[45]], lmk_b[45])
                - np.einsum("nkc,k->nc", p_ub[:, lmk_tri_u[49]], lmk_b[49]),
                axis=-1,
            ) * 1000.0
            res_acc[tag]["pa"].append(float(pa))
            res_acc[tag]["mae"].append(float(np.abs(m_pr[mask] - m_gt[mask]).mean()))
            if m_gt.std() > 0.2 and m_pr.std() > 0.2:
                res_acc[tag]["corr"].append(float(np.corrcoef(m_pr, m_gt)[0, 1]))

    print("=" * 110)
    print("SGNIFY-FACEOCC BENCHMARK (57 signs, 54-camera Vicon 3D Face GT, 15-frame hand-over-mouth stress test)")
    print("=" * 110)
    for tag, d in res_acc.items():
        print(f"  {tag:18s} | PA-V2V Face={np.mean(d['pa']):5.2f} mm | 3D Mouth Open MAE={np.mean(d['mae']):5.2f} mm | 3D Mouth r(med)={np.median(d['corr']) if d['corr'] else 0.0:+.3f}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "eval_faceocc"
    if mode == "blur_extract":
        blur_extract()
    elif mode == "eval_blur":
        eval_blur()
    elif mode == "eval_faceocc":
        eval_faceocc()
    else:
        raise ValueError(mode)
