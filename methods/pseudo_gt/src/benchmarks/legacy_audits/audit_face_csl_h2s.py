"""Comprehensive Ticket 12 Face, Mouthing & Head NMF Evaluation on How2Sign val (122 clips) + CSL-Daily val (552 clips / 276 cross-signer pairs). (CPU)

Directly benchmarks `fit_face.py` (with & without 2D+3D hand-over-face occlusion gating) against:
  - How2Sign val: NSA released, NLF-L raw, ours_v2
  - CSL-Daily val (276 cross-signer pairs, chance R@1=0.36%): SOKE released face, SignSparK FLAME 56D, Video 2D RTMW mouth
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import io
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_two_cameras import names as h2s_names  # noqa: E402
from build import place  # noqa: E402
from clips import OUT  # noqa: E402
from fit_face import FastSMPLXFace, L_EYE, R_EYE, fit_face_clip  # noqa: E402
from place_in_image import body as joints_of  # noqa: E402
from second_signer import D, pack, pairs, score as score_ret, table  # noqa: E402
from signspark import Clips as SSClips  # noqa: E402
from slp.evaluation.smplx_fk import SMPLXJoints  # noqa: E402


def csl_cross_signer_id(A, B, label):
    k = A[0].shape[1]
    (a, a0), (b, b0) = pack(A), pack(B)
    one = lambda s: np.ones((len(s), 1), np.float32)  # noqa: E731
    score_ret(table(a, a0, b, b0, one(a), one(b), k, True), label)


def eval_how2sign_face(fm, fk, save_cache=True):
    print("=" * 110)
    print("1. HOW2SIGN VAL (122 CLIPS) — MOUTHING, HEAD YAW/PITCH & REAL OCCLUSION STABILITY")
    print("=" * 110)
    t0 = time.time()
    cache_dir = OUT / "observations/how2sign/val/face_v3"
    if save_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)

    stats = {k: dict(m=[], yaw=[], pitch=[], occ_jit=[]) for k in ("NSA", "ours_v3_ungated", "ours_v3_gated")}
    n_done = 0
    for c in h2s_names():
        cid = c["name"]
        kp_f = OUT / "observations/how2sign/val/points" / f"{cid}.npz"
        kf_f = OUT / "observations/how2sign/val/kinv2_no_phys_w" / f"{cid}.npz"
        if not kp_f.exists() or not kf_f.exists() or not c["fit"].exists():
            continue
        kp = np.load(kp_f)
        kf = np.load(kf_f)
        rel = pickle.load(open(c["fit"], "rb"))
        pts, conf = kp["points"], kp["conf"]
        b3 = kf["points"][:, :11]
        T = min(len(pts), len(b3), len(rel["smplx_jaw_pose"]))
        if T < 25:
            continue
        pts, conf, b3 = pts[:T], conf[:T], b3[:T]

        # Run gated & ungated face solver
        cf = cache_dir / f"{cid}.npz"
        if cf.exists():
            z = np.load(cf)
            res_g = {k: z[k] for k in z.files}
        else:
            res_g = fit_face_clip(fm, pts, conf, body3d=b3, fps=24.0, use_occ_gate=True)
            if save_cache:
                np.savez_compressed(cf, **{k: v for k, v in res_g.items() if k != "occ_mask"})
        res_u = fit_face_clip(fm, pts, conf, body3d=b3, fps=24.0, use_occ_gate=False)

        # 2D ground-truth video face observables
        f51 = pts[:, 40:91]
        iod = np.maximum(np.linalg.norm(f51[:, R_EYE].mean(1) - f51[:, L_EYE].mean(1), axis=-1), 1.0)
        m2d = np.linalg.norm(f51[:, 45] - f51[:, 49], axis=-1) / iod
        em = 0.5 * (f51[:, R_EYE].mean(1) + f51[:, L_EYE].mean(1))
        yaw2d = (f51[:, 13, 0] - em[:, 0]) / iod
        pitch2d = (f51[:, 13, 1] - em[:, 1]) / iod

        unocc = res_g["face_occ"][:, 1] < 0.15
        occ_hi = res_g["face_occ"][:, 1] > 0.35

        def _score_one(tag, jaw, expr, head_rv):
            with torch.no_grad():
                L3 = fm(torch.from_numpy(head_rv.astype(np.float32)), torch.from_numpy(jaw.astype(np.float32)), torch.from_numpy(expr.astype(np.float32))).numpy()
            m3d = np.linalg.norm(L3[:, 45] - L3[:, 49], axis=-1) * 1000.0
            if unocc.sum() > 20 and m2d[unocc].std() > 1e-3 and m3d[unocc].std() > 1e-3:
                stats[tag]["m"].append(float(np.corrcoef(m3d[unocc], m2d[unocc])[0, 1]))
            if unocc.sum() > 20 and yaw2d[unocc].std() > 1e-3 and head_rv[unocc, 1].std() > 1e-4:
                stats[tag]["yaw"].append(abs(float(np.corrcoef(head_rv[unocc, 1], yaw2d[unocc])[0, 1])))
            if unocc.sum() > 20 and pitch2d[unocc].std() > 1e-3 and head_rv[unocc, 0].std() > 1e-4:
                stats[tag]["pitch"].append(abs(float(np.corrcoef(head_rv[unocc, 0], pitch2d[unocc])[0, 1])))
            # Acceleration jitter of 3D mouth opening specifically during REAL hand-over-mouth occlusion frames!
            if occ_hi.sum() >= 3 and len(m3d) > 4:
                acc = np.abs(m3d[2:] - 2 * m3d[1:-1] + m3d[:-2])
                om = occ_hi[1:-1]
                if om.any():
                    stats[tag]["occ_jit"].append(float(acc[om].mean()))

        bp_nsa = np.asarray(rel["smplx_body_pose"][:T], np.float32).reshape(T, 21, 3)
        head_nsa = bp_nsa[:, 11] + bp_nsa[:, 14]  # neck (joint 12 = idx 11) + head (joint 15 = idx 14)
        _score_one("NSA", np.asarray(rel["smplx_jaw_pose"][:T], np.float32), np.asarray(rel["smplx_expr"][:T], np.float32), head_nsa)
        _score_one("ours_v3_ungated", res_u["jaw_pose"], res_u["expr"], res_u["head_cam_rv"])
        _score_one("ours_v3_gated", res_g["jaw_pose"], res_g["expr"], res_g["head_cam_rv"])
        n_done += 1

    print(f"Evaluated {n_done} How2Sign val clips in {time.time() - t0:.1f}s:")
    for tag, d in stats.items():
        print(
            f"  {tag:18s} | mouth_open r={np.median(d['m']):+.3f} (mean {np.mean(d['m']):+.3f}, n={len(d['m'])}) "
            f"| head yaw/pitch |r|={np.median(d['yaw']):.3f} / {np.median(d['pitch']):.3f} "
            f"| real-occ mouth accel jitter={np.mean(d['occ_jit']):.2f} mm/f^2 (n={len(d['occ_jit'])})"
        )


def eval_csl_face(fm, fk):
    print("\n" + "=" * 110)
    print("2. CSL-DAILY VAL (552 CLIPS / 276 CROSS-SIGNER SENTENCE PAIRS) — ZERO-SHOT CHINESE NMF BENCHMARK")
    print("=" * 110)
    t0 = time.time()
    ss_csl = SSClips("csl_dev")
    there = set(ss_csl.names())
    obs = OUT / "observations/csl/val"
    cache_dir = obs / "face_v3"
    cache_dir.mkdir(parents=True, exist_ok=True)

    P = pairs(500, seed=0, split="val")
    P = [
        p for p in P
        if p[0]["name"] in there and p[1]["name"] in there
        and (obs / "points" / f"{p[0]['name']}.npz").exists()
        and (obs / "points" / f"{p[1]['name']}.npz").exists()
        and (obs / "kinv2_no_phys_w" / f"{p[0]['name']}.npz").exists()
        and (obs / "kinv2_no_phys_w" / f"{p[1]['name']}.npz").exists()
    ]
    print(f"Found {len(P)} matched CSL-Daily cross-signer pairs ({2 * len(P)} clips)", flush=True)

    m_soke, m_v3 = [], []
    y_soke, p_soke, y_v3, p_v3 = [], [], [], []
    seq = {k: [] for k in ("vid_2d_mouth", "soke_face", "ss_face", "v3_face_3d", "v3_mouth_3d", "soke_head", "v3_head", "v3_face_head")}

    def _fit_or_load(r):
        nm = r["name"]
        kp = np.load(obs / "points" / f"{nm}.npz")
        kf = np.load(obs / "kinv2_no_phys_w" / f"{nm}.npz")
        rel = pickle.load(open(D / "CSL-Daily/poses_video_level" / f"{nm}.pkl", "rb"))
        pts, conf = kp["points"], kp["conf"]
        b3 = kf["points"][:, :11]
        n = min(len(pts), len(b3))
        m = min(len(rel["smplx_root_pose"]), n)
        a0 = 0
        if m < n:
            J = joints_of(fk, rel)[0]
            sign = np.sign(np.median(J[:, 16:18, 1].mean(1) - J[:, 55, 1]))
            y_rel = sign * (J[:, [18, 19, 20, 21], 1] - J[:, 16:18, 1].mean(1, keepdims=True))
            _, a0 = place(y_rel, pts[:n], conf[:n])
        q = slice(a0, a0 + m)
        pts_q, conf_q, b3_q = pts[q], conf[q], b3[q]
        cf = cache_dir / f"{nm}.npz"
        if cf.exists():
            z = np.load(cf)
            if len(z["jaw_pose"]) == m:
                res = {k: z[k] for k in z.files}
            else:
                res = fit_face_clip(fm, pts_q, conf_q, body3d=b3_q, fps=30.0, use_occ_gate=True)
                np.savez_compressed(cf, **{k: v for k, v in res.items() if k != "occ_mask"})
        else:
            res = fit_face_clip(fm, pts_q, conf_q, body3d=b3_q, fps=30.0, use_occ_gate=True)
            np.savez_compressed(cf, **{k: v for k, v in res.items() if k != "occ_mask"})

        f51 = pts_q[:, 40:91]
        iod = np.maximum(np.linalg.norm(f51[:, R_EYE].mean(1) - f51[:, L_EYE].mean(1), axis=-1), 1.0)
        m2d = np.linalg.norm(f51[:, 45] - f51[:, 49], axis=-1) / iod
        w2d = np.linalg.norm(f51[:, 31] - f51[:, 37], axis=-1) / iod
        em = 0.5 * (f51[:, R_EYE].mean(1) + f51[:, L_EYE].mean(1))
        yaw2d = (f51[:, 13, 0] - em[:, 0]) / iod
        pitch2d = (f51[:, 13, 1] - em[:, 1]) / iod

        with torch.no_grad():
            L3_v3 = fm(torch.from_numpy(res["head_cam_rv"]), torch.from_numpy(res["jaw_pose"]), torch.from_numpy(res["expr"])).numpy()
            bp_s = np.asarray(rel["smplx_body_pose"][:m], np.float32).reshape(m, 21, 3)
            head_s = bp_s[:, 11] + bp_s[:, 14]
            jaw_s = np.asarray(rel["smplx_jaw_pose"][:m], np.float32)
            expr_s = np.asarray(rel["smplx_expr"][:m], np.float32)
            L3_s = fm(torch.from_numpy(head_s), torch.from_numpy(jaw_s), torch.from_numpy(expr_s)).numpy()

        m3d_v3 = np.linalg.norm(L3_v3[:, 45] - L3_v3[:, 49], axis=-1) / fm.iod_3d
        w3d_v3 = np.linalg.norm(L3_v3[:, 31] - L3_v3[:, 37], axis=-1) / fm.iod_3d
        m3d_s = np.linalg.norm(L3_s[:, 45] - L3_s[:, 49], axis=-1) / fm.iod_3d

        unocc = res["face_occ"][:, 1] < 0.15
        if unocc.sum() > 15 and m2d[unocc].std() > 1e-3:
            if m3d_v3[unocc].std() > 1e-4:
                m_v3.append(float(np.corrcoef(m3d_v3[unocc], m2d[unocc])[0, 1]))
            if m3d_s[unocc].std() > 1e-4:
                m_soke.append(float(np.corrcoef(m3d_s[unocc], m2d[unocc])[0, 1]))
            if yaw2d[unocc].std() > 1e-3:
                y_v3.append(abs(float(np.corrcoef(res["head_cam_rv"][unocc, 1], yaw2d[unocc])[0, 1])))
                y_soke.append(abs(float(np.corrcoef(head_s[unocc, 1], yaw2d[unocc])[0, 1])))
            if pitch2d[unocc].std() > 1e-3:
                p_v3.append(abs(float(np.corrcoef(res["head_cam_rv"][unocc, 0], pitch2d[unocc])[0, 1])))
                p_soke.append(abs(float(np.corrcoef(head_s[unocc, 0], pitch2d[unocc])[0, 1])))

        st = slice(0, None, 3)
        zv = np.load(io.BytesIO(ss_csl.t.get(nm.encode())), allow_pickle=False)
        ss_f = zv["face_features"].astype(np.float32)
        ctr = lambda x: (x - x.mean(0, keepdims=True)).astype(np.float32)
        return dict(
            vid_2d_mouth=ctr(np.stack([m2d, w2d], 1)[st]),
            soke_face=ctr(np.concatenate([jaw_s[:, :1] * 3.0, expr_s * 0.2], 1)[st]),
            ss_face=ctr(ss_f[st]),
            v3_face_3d=ctr(np.concatenate([res["jaw_pose"][:, :1] * 3.0, res["expr"] * 0.2], 1)[st]),
            v3_mouth_3d=ctr(np.stack([m3d_v3, w3d_v3], 1)[st]),
            soke_head=ctr(head_s[st]),
            v3_head=ctr(res["head_cam_rv"][st]),
            v3_face_head=ctr(np.concatenate([res["head_cam_rv"] * 2.0, res["jaw_pose"][:, :1] * 3.0, res["expr"] * 0.15], 1)[st]),
        )

    A_map = {k: [] for k in seq}
    B_map = {k: [] for k in seq}
    for i, (ra, rb) in enumerate(P, 1):
        fa = _fit_or_load(ra)
        fb = _fit_or_load(rb)
        for k in seq:
            A_map[k].append(fa[k])
            B_map[k].append(fb[k])
        if i % 50 == 0 or i == len(P):
            print(f"  processed {i}/{len(P)} CSL pairs ({time.time()-t0:.1f}s)", flush=True)

    print(f"\nCSL-Daily Video-2D Alignment ({len(m_v3)} clips, unoccluded frames):")
    print(f"  SOKE released   | mouth_open r={np.median(m_soke):+.3f} | head yaw/pitch |r|={np.median(y_soke):.3f} / {np.median(p_soke):.3f}")
    print(f"  Ours fit_face   | mouth_open r={np.median(m_v3):+.3f} | head yaw/pitch |r|={np.median(y_v3):.3f} / {np.median(p_v3):.3f}")

    print(f"\nCSL-Daily Cross-Signer Non-Manual Sentence ID ({len(P)} pairs, chance R@1={100/len(P):.2f}%):")
    for k, title in (
        ("vid_2d_mouth", "Video 2D mouth (open+width, RTMW)"),
        ("soke_face",    "SOKE released 3D face (jaw+10 expr)"),
        ("ss_face",      "SignSparK released 3D face (FLAME 56D)"),
        ("v3_mouth_3d",  "Ours v3 3D mouth (SMPL-X open+width)"),
        ("v3_face_3d",   "Ours v3 3D face (SMPL-X jaw+10 expr)"),
        ("soke_head",    "SOKE released head+neck rotation"),
        ("v3_head",      "Ours v3 head+neck rotation (51-lmk)"),
        ("v3_face_head", "Ours v3 holistic face+head NMF"),
    ):
        csl_cross_signer_id(A_map[k], B_map[k], title)


def main():
    torch.set_num_threads(8)
    fm = FastSMPLXFace(device="cpu")
    fk = SMPLXJoints("cpu", load_stats=False)
    eval_how2sign_face(fm, fk)
    eval_csl_face(fm, fk)


if __name__ == "__main__":
    main()
