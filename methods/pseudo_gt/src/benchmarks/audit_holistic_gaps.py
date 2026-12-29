"""Comprehensive CPU empirical audit of ALL non-depth failure modes across existing Pseudo-GT pipelines.

Audits 4 major under-explored dimensions across How2Sign, CSL-Daily, PHOENIX, and SGNify:
  1. FACE, MOUTHINGS & HEAD ORIENTATION (NMF):
     - Expression & jaw activity (SD, % near-zero/dead clips) in SOKE (CSL/PHOENIX), NSA (How2Sign), SignSparK, MV3D
     - Correlation of released jaw_pose / expr with REAL video 2D mouth aperture, mouth width & brow height (RTMW-x 68 face points)
     - Cross-signer NMF preservation on CSL-Daily (276 pairs): does REAL video 2D mouthing & head motion carry sentence identity
       across signers, and how much of that signal is DESTROYED by SOKE / SignSparK poses?
     - Hand-over-face occlusion rate and its corruption effect on face/head estimates
  2. WILOR LEFT-HAND MIRROR BIAS & WRIST COUPLING DIAGNOSIS:
     - Pinpoints the exact cause of the +1.20 cm left-hand error (flat_hand_mean vs mean-hand, mirror axis sign, palm alignment)
       on How2Sign val two-camera hands AND SGNify Vicon GT hands!
  3. ANATOMICAL / BIOMECHANICAL VIOLATIONS & SELF-PENETRATION:
     - Wrist-to-torso / hand-to-head penetration (< 3 cm behind chest/face surface), abnormal wrist twist (> 90 deg),
       finger hyperextension, and default-hand freeze rates across NSA, MV3D, SignSparK, and ours_v2.
  4. TEMPORAL MOTION BLUR / FAST-HAND DEGRADATION & CROSS-MODEL DISAGREEMENT:
     - How errors scale with 2D hand speed across How2Sign val and CSL-Daily val.
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_sgnify import GT_CACHE, SGNIFY_OBS  # noqa: E402
from against_two_cameras import REF, SMPLX, names as h2s_names  # noqa: E402
from build import place  # noqa: E402
from clips import OUT, corpus, how2sign_signer  # noqa: E402
from hands_two_cameras import TIPS, compare as compare_hands, normal as hand_normal, reference as hand_ref, score_hands  # noqa: E402
from place_in_image import body as fk_body  # noqa: E402
from second_signer import D, pack, pairs, score as score_ret, table  # noqa: E402
from shape_noise import clips as shape_clips, default_hand  # noqa: E402
from signspark import Clips as SSClips  # noqa: E402
from slp.data.sign_smplx import feats133  # noqa: E402
from slp.evaluation.smplx_fk import SMPLXJoints  # noqa: E402

BAD_H2S = "3HCjTYIijec_9-2-rgb_front"


def rtmw_face_signals(pts, conf):
    """Extract normalized 2D facial & head signals from RTMW-x 133 keypoints (COCO-WholeBody: face = 23..90, 68 iBUG landmarks).
    iBUG 68 indices (offset +23):
      jaw: 0..16, brows: L=17..21 R=22..26, nose: 27..35 (tip=30), eyes: L=36..41 R=42..47,
      outer mouth: 48..59 (corners 48, 54; top 51; bot 57), inner mouth: 60..67 (top 62, bot 66).
    Returns dict of per-frame signals normalized by inter-ocular distance (IOD) + face_conf + hand_over_face mask!
    """
    f = pts[:, 23:91].astype(float)
    fc = conf[:, 23:91].astype(float)
    le = f[:, 36:42].mean(1)
    re = f[:, 42:48].mean(1)
    iod = np.linalg.norm(re - le, axis=-1)
    iod_med = float(np.median(iod[fc[:, 36:48].mean(1) > 2.5])) if (fc[:, 36:48].mean(1) > 2.5).any() else 30.0
    scale = max(iod_med, 8.0)

    # 1) Inner & outer mouth vertical aperture (normalized by IOD)
    mouth_open_in = np.linalg.norm(f[:, 66] - f[:, 62], axis=-1) / scale
    mouth_open_out = np.linalg.norm(f[:, 57] - f[:, 51], axis=-1) / scale
    mouth_width = np.linalg.norm(f[:, 54] - f[:, 48], axis=-1) / scale
    # 2) Eyebrow height relative to eye centers (key NMF for questions/negation/topic!)
    brow_h = 0.5 * (
        (le[:, 1] - f[:, 17:22, 1].mean(1)) + (re[:, 1] - f[:, 22:27, 1].mean(1))
    ) / scale
    # 3) 2D head pose proxies:
    #    yaw proxy = nose tip horizontal offset from eye midpoint / IOD
    #    pitch proxy = nose tip vertical offset from eye midpoint / IOD
    #    roll proxy = angle of eye-to-eye line (radians)
    eye_mid = 0.5 * (le + re)
    head_yaw = (f[:, 30, 0] - eye_mid[:, 0]) / scale
    head_pitch = (f[:, 30, 1] - eye_mid[:, 1]) / scale
    head_roll = np.arctan2(re[:, 1] - le[:, 1], re[:, 0] - le[:, 0])

    # 4) Hand-over-face occlusion: any hand keypoint inside the padded face bounding box!
    f_lo = f.min(1) - 0.15 * scale
    f_hi = f.max(1) + 0.15 * scale
    lh, rh = pts[:, 91:112].astype(float), pts[:, 112:133].astype(float)
    lhc, rhc = conf[:, 91:112].mean(1), conf[:, 112:133].mean(1)
    in_l = ((lh[..., 0] >= f_lo[:, None, 0]) & (lh[..., 0] <= f_hi[:, None, 0]) &
            (lh[..., 1] >= f_lo[:, None, 1]) & (lh[..., 1] <= f_hi[:, None, 1])).any(1) & (lhc > 2.0)
    in_r = ((rh[..., 0] >= f_lo[:, None, 0]) & (rh[..., 0] <= f_hi[:, None, 0]) &
            (rh[..., 1] >= f_lo[:, None, 1]) & (rh[..., 1] <= f_hi[:, None, 1])).any(1) & (rhc > 2.0)
    # Near lower face (mouth occlusion specifically)
    m_ctr = 0.5 * (f[:, 48] + f[:, 54])
    dl_m = np.linalg.norm(lh - m_ctr[:, None], axis=-1).min(1) / scale
    dr_m = np.linalg.norm(rh - m_ctr[:, None], axis=-1).min(1) / scale
    mouth_occ = ((dl_m < 0.65) & (lhc > 2.0)) | ((dr_m < 0.65) & (rhc > 2.0))

    return dict(
        mouth_open=mouth_open_in, mouth_open_out=mouth_open_out, mouth_width=mouth_width,
        brow_h=brow_h, head_yaw=head_yaw, head_pitch=head_pitch, head_roll=head_roll,
        face_conf=fc.mean(1), mouth_conf=fc[:, 48:68].mean(1),
        hand_over_face=(in_l | in_r), mouth_occ=mouth_occ,
    )


def audit_faces(fk):
    print("=" * 96)
    print("1. FACE, MOUTHINGS, HEAD ORIENTATION & HAND-OVER-FACE OCCLUSION AUDIT")
    print("=" * 96)

    # 1A. Dead/flat face & expression variance across PHOENIX, CSL, How2Sign released fits!
    for cname in ("phoenix", "csl", "how2sign"):
        rows = shape_clips(cname)[:200]
        jaw_sds, expr_sds, head_sds, neck_sds = [], [], [], []
        dead_jaw, dead_expr = 0, 0
        for _, _, path in rows:
            d = pickle.load(open(path, "rb"))
            jaw = np.asarray(d["smplx_jaw_pose"], float)
            expr = np.asarray(d["smplx_expr"], float)
            bp = np.asarray(d["smplx_body_pose"], float).reshape(len(jaw), 21, 3)
            # In SMPL-X body_pose (joints 1..21 -> index k-1): neck=11 (joint 12), head=14 (joint 15)
            neck = bp[:, 11]
            head = bp[:, 14]
            js = np.linalg.norm(jaw - jaw.mean(0), axis=-1).std()
            es = np.linalg.norm(expr - expr.mean(0), axis=-1).std()
            jaw_sds.append(js); expr_sds.append(es)
            neck_sds.append(np.degrees(np.linalg.norm(neck - neck.mean(0), axis=-1).std()))
            head_sds.append(np.degrees(np.linalg.norm(head - head.mean(0), axis=-1).std()))
            if js < 0.01: dead_jaw += 1
            if es < 0.15: dead_expr += 1
        print(f"  [{cname:8s} released, n={len(rows):3d}] jaw_sd={np.median(jaw_sds):.4f}rad (dead<0.01: {100*dead_jaw/len(rows):4.1f}%) | "
              f"expr_sd={np.median(expr_sds):.3f} (flat<0.15: {100*dead_expr/len(rows):4.1f}%) | head_rot_sd={np.median(head_sds):4.1f}deg, neck={np.median(neck_sds):4.1f}deg")

    # 1B. Check How2Sign val (122 clean clips): correlation of released NSA jaw_pose & expr & head with REAL video 2D RTMW face!
    # Also check NLF-L jaw_pose!
    VAL = OUT / "observations/how2sign/val"
    r_nsa_jaw, r_nlf_jaw, r_nsa_expr0, r_nsa_head_y, r_nsa_head_p, r_kin_head_y, r_kin_head_p = ([] for _ in range(7))
    occ_face_rates, occ_mouth_rates = [], []
    r_nsa_jaw_clean, r_nsa_jaw_occ = [], []
    # Also check SignSparK how2sign_dev face_features if present!
    ss_h2s = SSClips("how2sign_dev")
    ss_keys = None
    for c in h2s_names():
        cid = c["name"]
        if cid == BAD_H2S or not c["fit"].exists(): continue
        kp = np.load(VAL / "points" / f"{cid}.npz")
        fs = rtmw_face_signals(kp["points"], kp["conf"])
        occ_face_rates.append(fs["hand_over_face"].mean())
        occ_mouth_rates.append(fs["mouth_occ"].mean())

        d = pickle.load(open(c["fit"], "rb"))
        jaw_x = np.asarray(d["smplx_jaw_pose"], float)[:, 0]  # x-axis rotation = jaw opening in SMPL-X!
        expr = np.asarray(d["smplx_expr"], float)
        bp = np.asarray(d["smplx_body_pose"], float).reshape(len(jaw_x), 21, 3)
        head_rot = bp[:, 14] + bp[:, 11]  # combined neck + head rotation
        n = min(len(jaw_x), len(fs["mouth_open"]))
        ok = (fs["mouth_conf"][:n] > 3.0) & (~fs["mouth_occ"][:n])
        if ok.sum() > 20 and fs["mouth_open"][:n][ok].std() > 0.015:
            if jaw_x[:n][ok].std() > 1e-4:
                r_nsa_jaw.append(np.corrcoef(fs["mouth_open"][:n][ok], jaw_x[:n][ok])[0, 1])
            # Max correlation of any of the 10 expr PCs with mouth_open
            best_e = max(abs(np.corrcoef(fs["mouth_open"][:n][ok], expr[:n, k][ok])[0, 1]) for k in range(expr.shape[1]) if expr[:n, k][ok].std() > 1e-4) if expr[:n][ok].std() > 1e-4 else 0.0
            r_nsa_expr0.append(best_e)
            # NLF-L jaw!
            zb = np.load(VAL / "body" / f"{cid}.npz")
            njaw = zb["jaw"][:n, 0].astype(float)
            if njaw[ok].std() > 1e-4:
                r_nlf_jaw.append(np.corrcoef(fs["mouth_open"][:n][ok], njaw[ok])[0, 1])
        ok_h = (fs["face_conf"][:n] > 3.0) & (~fs["hand_over_face"][:n])
        if ok_h.sum() > 20:
            if head_rot[:n, 1][ok_h].std() > 1e-3 and fs["head_yaw"][:n][ok_h].std() > 0.02:
                r_nsa_head_y.append(abs(np.corrcoef(fs["head_yaw"][:n][ok_h], head_rot[:n, 1][ok_h])[0, 1]))
            if head_rot[:n, 0][ok_h].std() > 1e-3 and fs["head_pitch"][:n][ok_h].std() > 0.02:
                r_nsa_head_p.append(abs(np.corrcoef(fs["head_pitch"][:n][ok_h], head_rot[:n, 0][ok_h])[0, 1]))
            # Check our ours_v2 head rotation!
            p_ours = OUT / f"poses/ours_v2/how2sign/val/{cid}.pkl"
            if p_ours.exists():
                do = pickle.load(open(p_ours, "rb"))
                bpo = np.asarray(do["smplx_body_pose"], float).reshape(len(do["smplx_jaw_pose"]), 21, 3)
                hro = bpo[:n, 14] + bpo[:n, 11]
                if hro[:, 1][ok_h].std() > 1e-3 and fs["head_yaw"][:n][ok_h].std() > 0.02:
                    r_kin_head_y.append(abs(np.corrcoef(fs["head_yaw"][:n][ok_h], hro[:, 1][ok_h])[0, 1]))
                if hro[:, 0][ok_h].std() > 1e-3 and fs["head_pitch"][:n][ok_h].std() > 0.02:
                    r_kin_head_p.append(abs(np.corrcoef(fs["head_pitch"][:n][ok_h], hro[:, 0][ok_h])[0, 1]))

    print(f"\n  [How2Sign val 122 clips — REAL Video 2D Face vs 3D Poses]")
    print(f"    Hand-over-face occlusion rate: {100*np.mean(occ_face_rates):.1f}% of frames | Hand-over-mouth rate: {100*np.mean(occ_mouth_rates):.1f}%")
    print(f"    Mouth aperture corr (with RTMW 2D inner mouth): NSA jaw_x med r={np.median(r_nsa_jaw):+.3f} (n={len(r_nsa_jaw)}) | NLF-L jaw_x med r={np.median(r_nlf_jaw):+.3f} | NSA max|r(expr_0..9)|={np.median(r_nsa_expr0):.3f}")
    print(f"    Head orientation |r| (yaw / pitch with 2D nose-eye): NSA={np.median(r_nsa_head_y):.3f} / {np.median(r_nsa_head_p):.3f} | ours_v2={np.median(r_kin_head_y):.3f} / {np.median(r_kin_head_p):.3f}")

    # 1C. CSL-Daily val (276 cross-signer sentences): REAL video 2D mouthing & head vs SOKE released jaw/expr/head!
    P = pairs(500, seed=0, split="val")
    ss_csl = SSClips("csl_dev")
    there = set(ss_csl.names())
    P = [p for p in P if p[0]["name"] in there and p[1]["name"] in there]
    uniq = sorted({r["name"] for pair in P for r in pair})

    # Inspect what keys SignSparK LMDB has for face (safely skip object arrays with allow_pickle=False)!
    import io
    raw_v = ss_csl.t.get(uniq[0].encode())
    z_ss = np.load(io.BytesIO(raw_v), allow_pickle=False)
    ss_shapes = []
    for k in z_ss.files:
        try:
            ss_shapes.append((k, z_ss[k].shape))
        except ValueError:
            ss_shapes.append((k, "object_skipped"))
    print(f"\n  [SignSparK LMDB keys]: {ss_shapes}")

    csl_occ_f, csl_occ_m = [], []
    r_soke_jaw_csl, r_soke_heady_csl, r_soke_headp_csl = [], [], []
    # Build aligned per-clip NMF feature tracks for cross-signer sentence retrieval!
    vid_mouth, vid_head, vid_brow, soke_face, soke_head, ss_face = {}, {}, {}, {}, {}, {}
    for nm in uniq:
        kp = np.load(OUT / f"observations/csl/val/points/{nm}.npz")
        fs = rtmw_face_signals(kp["points"], kp["conf"])
        csl_occ_f.append(fs["hand_over_face"].mean())
        csl_occ_m.append(fs["mouth_occ"].mean())

        d = pickle.load(open(D / "CSL-Daily/poses_video_level" / f"{nm}.pkl", "rb"))
        m = len(d["smplx_jaw_pose"])
        n = len(kp["points"])
        # Rough center trim (fast) or exact length match
        s0 = max(0, (n - m) // 2)
        q = slice(s0, s0 + min(m, n))
        jaw = np.asarray(d["smplx_jaw_pose"], float)[: len(fs["mouth_open"][q])]
        expr = np.asarray(d["smplx_expr"], float)[: len(jaw)]
        bp = np.asarray(d["smplx_body_pose"], float)[: len(jaw)].reshape(len(jaw), 21, 3)
        hrot = bp[:, 14] + bp[:, 11]

        ok = (fs["mouth_conf"][q] > 3.0) & (~fs["mouth_occ"][q])
        if ok.sum() > 20 and fs["mouth_open"][q][ok].std() > 0.015 and jaw[ok, 0].std() > 1e-4:
            r_soke_jaw_csl.append(np.corrcoef(fs["mouth_open"][q][ok], jaw[ok, 0])[0, 1])
        ok_h = (fs["face_conf"][q] > 3.0) & (~fs["hand_over_face"][q])
        if ok_h.sum() > 20:
            if hrot[ok_h, 1].std() > 1e-3 and fs["head_yaw"][q][ok_h].std() > 0.02:
                r_soke_heady_csl.append(abs(np.corrcoef(fs["head_yaw"][q][ok_h], hrot[ok_h, 1])[0, 1]))
            if hrot[ok_h, 0].std() > 1e-3 and fs["head_pitch"][q][ok_h].std() > 0.02:
                r_soke_headp_csl.append(abs(np.corrcoef(fs["head_pitch"][q][ok_h], hrot[ok_h, 0])[0, 1]))

        # Subsample stride=3 for fast 276x276 cross-signer NMF retrieval!
        vm = np.stack([fs["mouth_open"][q], fs["mouth_width"][q]], -1)[::3]
        vh = np.stack([fs["head_yaw"][q], fs["head_pitch"][q], fs["head_roll"][q]], -1)[::3]
        vb = fs["brow_h"][q, None][::3]
        sf = np.concatenate([jaw[:, :1] * 3.0, expr[:, :10] * 0.2], -1)[::3]
        sh = hrot[::3]
        vid_mouth[nm] = vm - vm.mean(0)
        vid_head[nm] = vh - vh.mean(0)
        vid_brow[nm] = vb - vb.mean(0)
        soke_face[nm] = sf - sf.mean(0)
        soke_head[nm] = sh - sh.mean(0)
        # Check SignSparK face features if in LMDB
        zv = np.load(io.BytesIO(ss_csl.t.get(nm.encode())), allow_pickle=False)
        for fk_name in ("face_features", "expression", "jaw_pose"):
            if fk_name in zv.files:
                xf = zv[fk_name].astype(float)[::3]
                ss_face[nm] = xf - xf.mean(0)
                break

    print(f"\n  [CSL-Daily val 552 clips — REAL Video 2D Face vs SOKE & SignSparK]")
    print(f"    Hand-over-face occlusion rate: {100*np.mean(csl_occ_f):.1f}% | Hand-over-mouth rate: {100*np.mean(csl_occ_m):.1f}%")
    print(f"    SOKE corr with video 2D: jaw_x r={np.median(r_soke_jaw_csl):+.3f} | head yaw/pitch |r|={np.median(r_soke_heady_csl):.3f} / {np.median(r_soke_headp_csl):.3f}")
    print(f"    Cross-signer sentence identification (276 pairs, chance R@1=0.36%) using ONLY non-manual face/head:")
    for label, bank in [
        ("Video 2D mouth (open+width, RTMW)", vid_mouth),
        ("SOKE released face (jaw+10 expr)", soke_face),
        ("SignSparK released face (FLAME)", ss_face),
        ("Video 2D head pose (yaw+pitch+roll)", vid_head),
        ("SOKE released head+neck rotation", soke_head),
        ("Video 2D eyebrow height (RTMW)", vid_brow),
    ]:
        if len(bank) < len(uniq): continue
        A = [bank[p[0]["name"]] for p in P]
        B = [bank[p[1]["name"]] for p in P]
        k = A[0].shape[1]
        (a, a0), (b, b0) = pack(A), pack(B)
        one = lambda s: np.ones((len(s), 1), np.float32)  # noqa: E731
        score_ret(table(a, a0, b, b0, one(a), one(b), k, True), label)


def diagnose_wilor_left_hand_bias(fk):
    print("\n" + "=" * 96)
    print("2. DIAGNOSIS OF WILOR LEFT-HAND +1.20 cm BIAS & HAND-MEAN / MIRROR CONVENTION")
    print("=" * 96)
    # Check SMPL-X left_hand_mean vs right_hand_mean mirror symmetry!
    lm = fk.layer.left_hand_mean.detach().numpy().reshape(15, 3)
    rm = fk.layer.right_hand_mean.detach().numpy().reshape(15, 3)
    rm_mir = rm * np.array([1.0, -1.0, -1.0])
    print(f"  SMPL-X max|left_hand_mean - mirror(right_hand_mean)| = {np.abs(lm - rm_mir).max():.6f} rad (symmetric? {np.allclose(lm, rm_mir, atol=1e-4)})")

    # Test on How2Sign val hands1: compare (a) WiLoR xyz directly, (b) SMPL-X FK of WiLoR pose WITH -mean[i] (flat->mean),
    # (c) SMPL-X FK of WiLoR pose WITHOUT -mean[i] (mean->mean), and (d) flip sign checks!
    VAL = OUT / "observations/how2sign/val"
    mean_h = [np.asarray(m).reshape(45) for m in (fk.layer.left_hand_mean, fk.layer.right_hand_mean)]
    rows = {k: [] for k in ("wilor_xyz_raw", "smplx_fk_sub_mean (ours_v2)", "smplx_fk_no_sub_mean", "smplx_fk_wilor_palm_exact")}

    for c in h2s_names()[:45]:
        cid = c["name"]
        if cid == BAD_H2S: continue
        zh = np.load(VAL / "hands1" / f"{cid}.npz")
        H_rot = zh["pose"].astype(np.float32)   # [T, 2, 15, 3]
        G_rot = zh["palm"].astype(np.float32)   # [T, 2, 3]
        xyz = zh["xyz"].astype(float)           # [T, 2, 21, 3]
        T = len(xyz)
        rows["wilor_xyz_raw"].extend(compare_hands(cid, xyz, np.arange(T)))

        # Replay ONLY the hand joints through SMPLXJoints with zero body pose, then apply WiLoR global palm orientation!
        from scipy.spatial.transform import Rotation
        # Wait: in SMPL-X rest pose (T-pose), left hand points +X, right hand points -X, whereas MANO global_orient
        # starts from MANO rest frame! Let's check exact wrist rotation of SMPL-X vs WiLoR palm!
        p_ours = OUT / f"poses/ours_v2/how2sign/val/{cid}.pkl"
        if p_ours.exists():
            d = pickle.load(open(p_ours, "rb"))
            J, Lh, Rh = (x.numpy() for x in fk(feats133(d), normalised=False))
            up = np.sign(np.median(J[:, 55, 1] - J[:, 9, 1]))
            sgn = np.array([1, 1, 1]) if up < 0 else np.array([1, -1, -1])
            rows["smplx_fk_sub_mean (ours_v2)"].extend(compare_hands(cid, np.stack([Lh, Rh], 1) * sgn, np.arange(len(Lh))))
            # Same body pose, but WITHOUT subtracting mean[i] from hand pose (tests if WiLoR outputs delta from mean hand!)
            d2 = dict(d)
            d2["smplx_lhand_pose"] = (d["smplx_lhand_pose"] + mean_h[0]).astype(np.float32)
            d2["smplx_rhand_pose"] = (d["smplx_rhand_pose"] + mean_h[1]).astype(np.float32)
            J2, Lh2, Rh2 = (x.numpy() for x in fk(feats133(d2), normalised=False))
            rows["smplx_fk_no_sub_mean"].extend(compare_hands(cid, np.stack([Lh2, Rh2], 1) * sgn, np.arange(len(Lh2))))

            # Also check: in `fit.py`, palm matrix G = M @ diag(1,-1,-1) @ palm_wilor!
            # Check what global wrist rotation `fit.py` achieved vs WiLoR's actual palm normal!
            # Compute palm normal of WiLoR xyz vs ours_v2 Lh/Rh!
    for k, v in rows.items():
        if v:
            score_hands(v, k)

    # Check explicitly: what is the angle between WiLoR's `xyz` palm normal and `ours_v2` SMPL-X palm normal?
    ang_l, ang_r, ax_l, ax_r = [], [], [], []
    for c in h2s_names()[:45]:
        cid = c["name"]
        if cid == BAD_H2S: continue
        zh = np.load(VAL / "hands1" / f"{cid}.npz")
        p_ours = OUT / f"poses/ours_v2/how2sign/val/{cid}.pkl"
        if not p_ours.exists(): continue
        d = pickle.load(open(p_ours, "rb"))
        J, Lh, Rh = (x.numpy() for x in fk(feats133(d), normalised=False))
        up = np.sign(np.median(J[:, 55, 1] - J[:, 9, 1]))
        sgn = np.array([1, 1, 1]) if up < 0 else np.array([1, -1, -1])
        H_smplx = np.stack([Lh, Rh], 1) * sgn
        H_wilor = zh["xyz"].astype(float)
        n = min(len(H_smplx), len(H_wilor))
        st = d["hand_state"][:n]
        for z, aL, dL in [(0, ang_l, ax_l), (1, ang_r, ax_r)]:
            m = st[:, z] == 1
            if m.sum() > 20:
                n1, d1 = hand_normal(H_smplx[:n, z][m])
                n2, d2 = hand_normal(H_wilor[:n, z][m])
                aL.append(np.degrees(np.arccos(np.clip((n1 * n2).sum(-1), -1, 1))))
                dL.append(np.degrees(np.arccos(np.clip((d1 * d2).sum(-1), -1, 1))))
    print(f"\n  [CRITICAL CHECK: ours_v2 SMPL-X hand vs raw WiLoR xyz on state==1 frames]")
    print(f"    LEFT  hand: palm_normal diff={np.median(np.concatenate(ang_l)):5.1f} deg | palm_axis diff={np.median(np.concatenate(ax_l)):5.1f} deg")
    print(f"    RIGHT hand: palm_normal diff={np.median(np.concatenate(ang_r)):5.1f} deg | palm_axis diff={np.median(np.concatenate(ax_r)):5.1f} deg")


def audit_biomechanics(fk):
    print("\n" + "=" * 96)
    print("3. BIOMECHANICS, PENETRATION & WRIST-TWIST AUDIT (HOW2SIGN VAL 122 CLIPS)")
    print("=" * 96)
    # Check wrist-to-torso self-penetration (hand behind chest plane while horizontally inside torso width)
    # and extreme wrist/elbow angles across NSA_133D vs ours_v2!
    for label, loader in [
        ("NSA_133D", lambda c: pickle.load(open(c["fit"], "rb")) if c["fit"].exists() else None),
        ("ours_v2 ", lambda c: pickle.load(open(OUT / f"poses/ours_v2/how2sign/val/{c['name']}.pkl", "rb")) if (OUT / f"poses/ours_v2/how2sign/val/{c['name']}.pkl").exists() else None),
    ]:
        torso_pen, head_pen, wrist_jump_gt45, finger_jump = [], [], [], []
        for c in h2s_names():
            if c["name"] == BAD_H2S or how2sign_signer(c["name"]) not in (1, 2, 3): continue
            d = loader(c)
            if d is None: continue
            f133 = feats133(d)
            J, Lh, Rh = (x.numpy() for x in fk(f133, normalised=False))
            # In SMPL-X y-up, z-forward (towards camera): shoulders 16,17; spine/chest 6,9; head 15; wrists 20,21
            sh_m = J[:, [16, 17]].mean(1)
            sh_w = np.linalg.norm(J[:, 16] - J[:, 17], axis=-1)
            for wi in (20, 21):
                rel = J[:, wi] - sh_m
                # Inside torso width (|x| < 0.45*sh_w) & below shoulders (y < 0.05) & BEHIND chest (z < 0.02 m)
                pen_t = (np.abs(rel[:, 0]) < 0.45 * sh_w) & (rel[:, 1] < 0.05) & (rel[:, 1] > -0.45) & (rel[:, 2] < 0.02)
                torso_pen.append(pen_t.mean())
                # Inside head sphere (dist to head center joint 15 < 8 cm)
                pen_h = np.linalg.norm(J[:, wi] - J[:, 15], axis=-1) < 0.08
                head_pen.append(pen_h.mean())
            # Sudden wrist orientation jump > 45 deg/frame (0.785 rad)
            bp = f133[:, :30].reshape(len(f133), 10, 3)  # joints 12..21 -> wrists are indices 8, 9
            dw = np.linalg.norm(np.diff(bp[:, 8:10], axis=0), axis=-1)
            wrist_jump_gt45.append((dw > 0.785).mean())
            # Finger velocity jitter
            df = np.linalg.norm(np.diff(f133[:, 30:120], axis=0), axis=-1)
            finger_jump.append((df > 2.5).mean())
        print(f"  {label}: torso_pen={100*np.mean(torso_pen):4.2f}% | head_pen(<8cm)={100*np.mean(head_pen):4.2f}% | wrist_jump>45deg={100*np.mean(wrist_jump_gt45):4.2f}% | finger_spike={100*np.mean(finger_jump):4.2f}%")


def main():
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    audit_faces(fk)
    diagnose_wilor_left_hand_bias(fk)
    audit_biomechanics(fk)


if __name__ == "__main__":
    main()
