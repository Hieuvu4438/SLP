"""Master Multi-Paper Pseudo-GT Benchmark Audit (Ticket 16-19): SGNify 54-Cam Vicon + How2Sign 2-Cam + 3D Interpenetration. (CPU)

Directly benchmarks ALL competing 3D pseudo-GT families side-by-side on identical clips, splits, and metrics:
  - Official released: NSA/SOKE (H2S), SignSparK (H2S/CSL), MV-Sign (H2S)
  - Official pretrained backbones: SMPLer-X-H32, NLF-L, WiLoR, HaMeR, GVHMR, SMIRK
  - Faithful paper reproductions: BLANC (repro), M3T/LaCRoS (repro), KEEPSIGN (repro)
  - Ours: ours_v2, ours_v3, ours_v4 (`SignGeoFit` canonical + actor-world + full ablations)

Usage:
  CUDA_VISIBLE_DEVICES="" python audit_v6_full_benchmark.py --mode {sgnify_hands|sgnify_all|h2s_all} [--dirs ...]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_two_cameras import SMPLX, lay, names, reference  # noqa: E402
from audit_ticket4 import bootstrap_diff_explained, extract_detailed_tracks, summarize_tracks  # noqa: E402
from build_pseudo_gt_v4 import (  # noqa: E402
    _upsample_hand_npz,
    apply_perspective_ray_unwarp,
    geodesic_hand_consensus,
    self_calibrate_focal,
)
from clips import OUT, how2sign_signer  # noqa: E402
from eval_sgnify_official_mesh import EVAL_DATA, SGNIFY_OBS, build_central_cache, eval_predictions, load_eval_meta, run_smplx_verts  # noqa: E402
from hands_two_cameras import compare as compare_hands, score_hands  # noqa: E402
from place_in_image import body as joints_of  # noqa: E402
from shape_noise import default_hand  # noqa: E402
from slp.data.sign_smplx import feats133  # noqa: E402
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints  # noqa: E402

BAD = "3HCjTYIijec_9-2-rgb_front"
CAM_FLIP = np.diag([1.0, -1.0, -1.0]).astype(np.float32)


def eval_sgnify_hand_ablation():
    """Ticket 17: Isolate R_ray + HaMeR vs WiLoR vs WiLoR+HaMeR SO(3) Consensus on SGNify 54-camera Vicon GT!"""
    torch.set_num_threads(8)
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    fk = SMPLXJoints("cpu", load_stats=False)
    mL = fk.layer.left_hand_mean.detach().numpy().reshape(45)
    mR = fk.layer.right_hand_mean.detach().numpy().reshape(45)

    def _make_fn(w_dir, h_dir, use_rray, w1=0.60):
        def _fn(sign, f_idx):
            zb = np.load(SGNIFY_OBS / "body" / f"{sign}.npz")
            kp = np.load(SGNIFY_OBS / "points" / f"{sign}.npz")
            im_h, im_w = float(kp["size"][0]), float(kp["size"][1])
            pts = kp["points"].astype(float)
            n = len(pts)
            f_px = self_calibrate_focal(pts, SGNIFY_OBS / "body" / f"{sign}.npz", im_h, im_w) if use_rray else 0.0

            if w_dir and h_dir:
                H1, G1, _, _, _ = _upsample_hand_npz(np.load(SGNIFY_OBS / w_dir / f"{sign}.npz"), n)
                H2, G2, _, _, _ = _upsample_hand_npz(np.load(SGNIFY_OBS / h_dir / f"{sign}.npz"), n)
                if use_rray:
                    for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
                        G1[:, s_] = apply_perspective_ray_unwarp(G1[:, s_], pts[:n, sl], im_h, im_w, f_px)
                        G2[:, s_] = apply_perspective_ray_unwarp(G2[:, s_], pts[:n, sl], im_h, im_w, f_px)
                H, G, _ = geodesic_hand_consensus(H1, G1, H2, G2, w1=w1)
            else:
                src = w_dir or h_dir
                H, G, _, _, _ = _upsample_hand_npz(np.load(SGNIFY_OBS / src / f"{sign}.npz"), n)
                if use_rray:
                    for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
                        G[:, s_] = apply_perspective_ray_unwarp(G[:, s_], pts[:n, sl], im_h, im_w, f_px)

            pose66 = zb["pose"][f_idx].astype(np.float32)
            jaw = zb["jaw"][f_idx].astype(np.float32)
            betas = np.repeat(np.median(zb["betas"].astype(np.float32), 0, keepdims=True), len(f_idx), 0)
            root = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(pose66[:, :3]).as_matrix()).as_rotvec().astype(np.float32)
            body = pose66[:, 3:66].copy()
            N = len(f_idx)
            R_all = Rotation.from_rotvec(np.concatenate([root[:, None], body.reshape(N, 21, 3)], 1).reshape(-1, 3)).as_matrix().reshape(N, 22, 3, 3)
            g = {0: R_all[:, 0]}
            for chain in ((3, 6, 9, 13, 16, 18), (3, 6, 9, 14, 17, 19)):
                p_i = 0
                for j in chain:
                    if j not in g:
                        g[j] = g[p_i] @ R_all[:, j]
                    p_i = j
            for s_i, (el_j, wr_j) in enumerate(((18, 20), (19, 21))):
                G_up = CAM_FLIP[None] @ Rotation.from_rotvec(G[f_idx, s_i]).as_matrix()
                body[:, (wr_j - 1) * 3 : wr_j * 3] = Rotation.from_matrix(np.swapaxes(g[el_j], -1, -2) @ G_up).as_rotvec().astype(np.float32)
            lh = H[f_idx, 0].reshape(N, 45).astype(np.float32) - mL
            rh = H[f_idx, 1].reshape(N, 45).astype(np.float32) - mR
            return run_smplx_verts(fk, root, body, lh, rh, jaw, np.zeros((N, 10), np.float32), betas)
        return _fn

    print("=" * 155)
    print("TICKET 17: SGNIFY 54-CAMERA VICON HAND & PERSPECTIVE RAY ABLATION (WiLoR vs HaMeR vs Consensus + Self-Calibrated R_ray)")
    print("=" * 155)
    for title, wd, hd, rr, w1 in (
        ("WiLoR K=1 (no R_ray)",             "hands1", "",       False, 1.0),
        ("WiLoR K=1 (+ self-cal R_ray)",     "hands1", "",       True,  1.0),
        ("WiLoR K=3 (+ self-cal R_ray)",     "hands3", "",       True,  1.0),
        ("HaMeR K=1 (no R_ray)",             "",       "hamer1", False, 1.0),
        ("HaMeR K=1 (+ self-cal R_ray)",     "",       "hamer1", True,  1.0),
        ("WiLoR K=3 + HaMeR (no R_ray)",     "hands3", "hamer1", False, 0.55),
        ("WiLoR K=3 + HaMeR (+ R_ray, 55/45)", "hands3", "hamer1", True, 0.55),
        ("WiLoR K=3 + HaMeR (+ R_ray, 40/60)", "hands3", "hamer1", True, 0.40),
    ):
        if (wd and not (SGNIFY_OBS / wd).exists()) or (hd and not (SGNIFY_OBS / hd).exists()):
            continue
        eval_predictions(fk, meta, cache, title, _make_fn(wd, hd, rr, w1))


def eval_sgnify_all_papers(pose_dirs):
    torch.set_num_threads(8)
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    fk = SMPLXJoints("cpu", load_stats=False)

    print("=" * 155)
    print("TABLE 1 (UNIFIED SGNIFY 54-CAM VICON MESH BENCHMARK — ALL COMPETING PSEUDO-GT FAMILIES, 1,493 CENTRAL FRAMES)")
    print("  Published refs (TR-V2V mm): SMPLer-X UB=26.22 LH=12.81 RH=12.11 | BLANC MPVE UB=46.48 LH=9.17 RH=9.83 | SOKE UB=46.73 LH=10.55 RH=8.94")
    print("=" * 155)

    for pd in pose_dirs:
        p_root = OUT / "poses" / pd / "sgnify/val"
        if not p_root.exists():
            continue
        def _pred(sign, f_idx, pr=p_root):
            pf = pr / f"{sign}.pkl"
            if not pf.exists():
                return None
            d = pickle.load(open(pf, "rb"))
            fi = np.clip(f_idx, 0, len(d["smplx_body_pose"]) - 1)
            return run_smplx_verts(
                fk,
                np.asarray(d["smplx_root_pose"][fi], np.float32),
                np.asarray(d["smplx_body_pose"][fi], np.float32),
                np.asarray(d["smplx_lhand_pose"][fi], np.float32),
                np.asarray(d["smplx_rhand_pose"][fi], np.float32),
                np.asarray(d["smplx_jaw_pose"][fi], np.float32),
                np.asarray(d["smplx_expr"][fi, :10], np.float32),
                np.asarray(d["smplx_shape"][fi, :10], np.float32),
            )
        eval_predictions(fk, meta, cache, pd, _pred)


def eval_h2s_all_papers(pose_dirs):
    """Unified How2Sign Two-Camera Unseen 1-3 + Hands + Contact + 3D Mesh Interpenetration benchmark across ALL pipelines!"""
    from scipy.signal import butter, filtfilt

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    vid_map = {c["name"]: c["signer"] for c in names()}
    b_hp, a_hp = butter(2, 6.0 / 12.0, btype="high")

    with open(EVAL_DATA / "MANO_SMPLX_vertex_ids.pkl", "rb") as f:
        mano = pickle.load(f)
    lh_ids, rh_ids = np.asarray(mano["left_hand"]), np.asarray(mano["right_hand"])
    seg_dir = EVAL_DATA / "sgnify_part_segm_above_pelvis_joint"
    ub_ids = np.load(seg_dir / "upper_body.npy")
    ub_nh = np.load(seg_dir / "upper_body_minus_head.npy")
    head_ids = np.setdiff1d(ub_ids, ub_nh)
    vt = np.load(EVAL_DATA / "SMPLX_NEUTRAL.npz", allow_pickle=True)["v_template"]
    torso_ids = ub_nh[(np.abs(vt[ub_nh, 0]) < 0.19) & (~np.isin(ub_nh, lh_ids)) & (~np.isin(ub_nh, rh_ids))]

    print("=" * 155)
    print("TABLE 2 (UNIFIED HOW2SIGN TWO-CAMERA UNSEEN 1-3 + HANDS + CONTACT + 3D INTERPENETRATION BENCHMARK)")
    print("=" * 155)

    all_sources = [("NSA/SOKE (official)", "nsa")] + [(pd, pd) for pd in pose_dirs]
    tr_bank = {}

    for title, kind in all_sources:
        tr_unseen, hand_rows = [], []
        cf_errs, ch_errs, jits = [], [], []
        pen_h, pen_t, pen_hh = [], [], []
        n_clips = 0

        for c in names():
            cid = c["name"]
            if cid == BAD or how2sign_signer(cid) not in (1, 2, 3):
                continue
            pf = c["fit"] if kind == "nsa" else (OUT / "poses" / kind / "how2sign/val" / f"{cid}.pkl")
            if not pf.exists():
                continue
            d = pickle.load(open(pf, "rb"))
            n_clips += 1
            # Evaluate in native pose representation (including root & betas if actor-frame repro like SMPLer-X/BLANC/M3T/KEEPSIGN)
            J, Lh, Rh = joints_of(fk, d)
            X7 = J[:, SMPLX].astype(float)
            H = np.stack([Lh, Rh], 1)
            up = np.sign(np.median(J[:, 55, 1] - J[:, 9, 1]))
            H_cam = H * (np.array([1, 1, 1]) if up < 0 else np.array([1, -1, -1]))
            # If trunk_M is saved (canonical upright pose like ours_v3/v4), ALSO measure camera-frame palm accuracy!
            if "trunk_M" in d:
                M_inv = np.swapaxes(np.asarray(d["trunk_M"], float)[: len(H)], -1, -2)
                H_rel = H - H[:, :, :1]
                H_cam_unrot = np.einsum("tij,tskj->tski", M_inv, H_rel) * np.array([1, -1, -1])
                hand_rows.extend(compare_hands(cid, H_cam_unrot, np.arange(len(H))))
            else:
                hand_rows.extend(compare_hands(cid, H_cam, np.arange(len(H))))

            tr_unseen.extend(extract_detailed_tracks(cid, X7, np.arange(len(X7)))[0])

            f_ref, Y_ref, ok_ref = reference(cid)
            keep = f_ref[f_ref < len(X7)]
            if len(keep) >= 30 and ok_ref[: len(keep)].mean() >= 0.3:
                at = {int(v): i for i, v in enumerate(f_ref)}
                jr = np.array([at[int(v)] for v in keep])
                Yk, okk = Y_ref[jr], ok_ref[jr]
                Xa = lay(X7[keep], Yk, okk.astype(float))
                for wi in (4, 5):
                    mf = okk[:, wi] & okk[:, 6]
                    if mf.any():
                        dr = np.linalg.norm(Yk[mf, wi] - Yk[mf, 6], axis=-1) * 100.0
                        dp = np.linalg.norm(Xa[mf, wi] - Xa[mf, 6], axis=-1) * 100.0
                        if (dr < 18.0).any():
                            cf_errs.append(np.abs(dp[dr < 18.0] - dr[dr < 18.0]))
                mh = okk[:, 4] & okk[:, 5]
                if mh.any():
                    dr = np.linalg.norm(Yk[mh, 4] - Yk[mh, 5], axis=-1) * 100.0
                    dp = np.linalg.norm(Xa[mh, 4] - Xa[mh, 5], axis=-1) * 100.0
                    if (dr < 15.0).any():
                        ch_errs.append(np.abs(dp[dr < 15.0] - dr[dr < 15.0]))
                both = okk[:, :2].all(1) & okk[:, 4] & okk[:, 5]
                if both.sum() > 24:
                    wp = (Xa - Xa[:, :2].mean(1, keepdims=True))[:, 4:6] * 100.0
                    if len(wp) > 15:
                        jits.append(float(np.sqrt((filtfilt(b_hp, a_hp, wp, axis=0) ** 2).mean())))

            # 3D mesh interpenetration on first 30 unseen clips (stride=4 for speed)
            if n_clips <= 30:
                T_s = len(d["smplx_body_pose"])
                q = slice(0, T_s, 4)
                V = run_smplx_verts(
                    fk,
                    np.asarray(d["smplx_root_pose"][q], np.float32),
                    np.asarray(d["smplx_body_pose"][q], np.float32),
                    np.asarray(d["smplx_lhand_pose"][q], np.float32),
                    np.asarray(d["smplx_rhand_pose"][q], np.float32),
                    np.asarray(d["smplx_jaw_pose"][q], np.float32),
                    np.asarray(d["smplx_expr"][q, :10], np.float32),
                    np.asarray(d["smplx_shape"][q, :10], np.float32),
                )
                # Flip to upright if y-down
                if np.median(V[:, 9120, 1] - V[:, torso_ids, 1].mean(1)) < 0:
                    V = V * np.array([1.0, -1.0, -1.0], np.float32)
                hc = V[:, head_ids].mean(1, keepdims=True)
                lh_v, rh_v = V[:, lh_ids[::8]], V[:, rh_ids[::8]]
                dh = np.minimum(np.linalg.norm((lh_v - hc) / np.array([0.072, 0.095, 0.088]), axis=-1).min(1),
                                np.linalg.norm((rh_v - hc) / np.array([0.072, 0.095, 0.088]), axis=-1).min(1))
                pen_h.append(dh < 0.92)
                tc = V[:, torso_ids]
                tx0, tx1 = np.percentile(tc[..., 0], [8, 92], axis=1)
                ty0, ty1 = np.percentile(tc[..., 1], [5, 95], axis=1)
                tz1, tz0 = np.percentile(tc[..., 2], [95, 5], axis=1)
                in_t = np.zeros(len(V), bool)
                for hv in (lh_v, rh_v):
                    ins = (hv[..., 0] > tx0[:, None]) & (hv[..., 0] < tx1[:, None]) & \
                          (hv[..., 1] > ty0[:, None]) & (hv[..., 1] < ty1[:, None]) & \
                          (hv[..., 2] < tz1[:, None] - 0.025) & (hv[..., 2] > tz0[:, None] + 0.025)
                    in_t |= (ins.mean(1) > 0.08)
                pen_t.append(in_t)
                d_hh = np.linalg.norm(lh_v[:, :, None, :] - rh_v[:, None, :, :], axis=-1).min(-1)
                pen_hh.append((d_hh < 0.012).mean(1) > 0.15)

        if not tr_unseen:
            continue
        tr_bank[kind] = tr_unseen
        sw = summarize_tracks(tr_unseen, "wrist")
        se = summarize_tracks(tr_unseen, "elbow")
        sl = summarize_tracks([r for r in tr_unseen if r["side"] == "left_near"], "wrist")["depth"]
        sr = summarize_tracks([r for r in tr_unseen if r["side"] == "right_far"], "wrist")["depth"]
        xy = np.sqrt(0.5 * (sw["across"]["rmse"] ** 2 + sw["up"]["rmse"] ** 2))
        cf = float(np.median(np.concatenate(cf_errs))) if cf_errs else np.nan
        ch = float(np.median(np.concatenate(ch_errs))) if ch_errs else np.nan
        ph = 100.0 * np.concatenate(pen_h).mean() if pen_h else np.nan
        pt = 100.0 * np.concatenate(pen_t).mean() if pen_t else np.nan
        phh = 100.0 * np.concatenate(pen_hh).mean() if pen_hh else np.nan
        print(f"\n[{title}] ({n_clips} clips / {sw['n_tracks']}t)")
        print(f"  Body: wrist expl={sw['depth']['expl']:+.3f} (r={sw['depth']['r_med']:.2f}) [L={sl['expl']:+.3f} R={sr['expl']:+.3f}] | elbow={se['depth']['expl']:+.3f} | XY={xy:.2f}cm 3D={sw['err3d']:.2f}cm | Jit>6Hz={np.median(jits):.3f}cm")
        print(f"  Phys: Contact face/hand={cf:.2f}/{ch:.2f}cm | 3D Penetration Head/Chest/H-H = {ph:.2f}% / {pt:.2f}% / {phh:.2f}%")
        if hand_rows:
            score_hands(hand_rows, f"  Hands (camera-frame aligned) — {title}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sgnify_hands", "sgnify_all", "h2s_all"], required=True)
    p.add_argument("--dirs", nargs="*", default=[])
    args = p.parse_args()
    if args.mode == "sgnify_hands":
        eval_sgnify_hand_ablation()
    elif args.mode == "sgnify_all":
        eval_sgnify_all_papers(args.dirs)
    elif args.mode == "h2s_all":
        eval_h2s_all_papers(args.dirs)


if __name__ == "__main__":
    main()
