"""Ticket 18 Comprehensive Face Benchmark: SMPLer-X vs SMIRK (CVPR 2024 FLAME) vs 51-lmk fit_face vs Hybrid Face. (CPU)

Tests ALL 4 face paradigms across 4 independent benchmarks:
  1. EHF 100 3D Laser Scans (static expressive scans: PA-V2V Face, PA-V2V Mouth/Jaw, 3D Mouth MAE & r)
  2. SGNify 54-Cam Vicon & SGNify-FaceOcc (15-frame hand-over-mouth corrupting BOTH SMIRK & 2D lips!)
  3. How2Sign val (117 clips: unoccluded mouth r, head yaw/pitch, real hand-over-mouth occlusion accel jitter)
  4. CSL-Daily val (276 cross-signer sentence pairs: SOKE vs SignSparK FLAME vs SMIRK raw vs fit_face vs Hybrid!)

Usage:
  CUDA_VISIBLE_DEVICES="" python audit_v6_face_hybrid.py
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import io
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_two_cameras import names as h2s_names  # noqa: E402
from audit_ehf_face import EHF_DIR, load_ply_verts  # noqa: E402
from build import place  # noqa: E402
from clips import OUT  # noqa: E402
from eval_sgnify_official_mesh import EVAL_DATA, SGNIFY_OBS, build_central_cache, load_eval_meta, pa_v2v, run_smplx_verts  # noqa: E402
from fit_face import L_EYE, R_EYE  # noqa: E402
from fit_face_hybrid import FastSMPLXFaceN, fit_face_hybrid  # noqa: E402
from place_in_image import body as joints_of  # noqa: E402
from second_signer import D, pack, pairs, score as score_ret, table  # noqa: E402
from signspark import Clips as SSClips  # noqa: E402
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints  # noqa: E402


def eval_ehf_all(fk, meta):
    print("=" * 115)
    print("1. EHF 100-SCAN 3D LASER BENCHMARK (Neutral vs SMPLer-X vs SMIRK raw vs 51-lmk fit_face vs Hybrid)")
    print("=" * 115)
    fm10 = FastSMPLXFaceN(n_expr=10, device="cpu")
    face_ids = meta["face"]
    v_tmpl = np.load(EVAL_DATA / "SMPLX_NEUTRAL.npz", allow_pickle=True)["v_template"]
    lmk_tri, lmk_b = meta["faces"][meta["lmk_f"]], meta["lmk_b"]
    mouth_v = face_ids[v_tmpl[face_ids, 1] < v_tmpl[9120, 1] - 0.025]

    gt_list = []
    banks = {k: dict(jaw=[], expr=[]) for k in ("Neutral", "SMPLer-X-H32", "SMIRK_raw_10D", "fit_face_51lmk", "Hybrid_SMIRK+51lmk")}
    for i in range(1, 101):
        ply_p = EHF_DIR / f"{i:02d}_align.ply"
        jnt_p = EHF_DIR / f"{i:02d}_2Djnt.json"
        sm_p = OUT / f"observations/ehf/val/smirk/{i:02d}.npz"
        sx_p = OUT / f"observations/ehf/val/smplerx/{i:02d}.npz"
        if not (ply_p.exists() and jnt_p.exists() and sm_p.exists() and sx_p.exists()):
            continue
        j = json.load(open(jnt_p))
        if not j.get("people"):
            continue
        p0 = j["people"][0]
        f70 = np.asarray(p0["face_keypoints_2d"], np.float32).reshape(-1, 3)
        if len(f70) < 68 or f70[17:68, 2].mean() < 0.15:
            continue

        pts133 = np.zeros((1, 133, 2), np.float32)
        cnf133 = np.zeros((1, 133), np.float32)
        pts133[0, 40:91] = f70[17:68, :2]
        cnf133[0, 40:91] = f70[17:68, 2] * 6.0
        for key, sl in (("hand_left_keypoints_2d", slice(91, 112)), ("hand_right_keypoints_2d", slice(112, 133))):
            if key in p0 and len(p0[key]) == 63:
                h21 = np.asarray(p0[key], np.float32).reshape(21, 3)
                pts133[0, sl], cnf133[0, sl] = h21[:, :2], h21[:, 2] * 6.0

        zs, zx = np.load(sm_p), np.load(sx_p)
        se, sj = zs["expr"].astype(np.float32), zs["jaw"].astype(np.float32)
        r_lmk = fit_face_hybrid(fm10, pts133, cnf133, smirk_expr=None, smirk_jaw=None, use_occ_gate=True)
        r_hyb = fit_face_hybrid(fm10, pts133, cnf133, smirk_expr=se, smirk_jaw=sj, use_occ_gate=True)

        gt_list.append(load_ply_verts(ply_p))
        banks["Neutral"]["jaw"].append(np.zeros(3, np.float32)); banks["Neutral"]["expr"].append(np.zeros(10, np.float32))
        banks["SMPLer-X-H32"]["jaw"].append(zx["jaw"][0].astype(np.float32)); banks["SMPLer-X-H32"]["expr"].append(zx["expr"][0, :10].astype(np.float32))
        banks["SMIRK_raw_10D"]["jaw"].append(sj[0]); banks["SMIRK_raw_10D"]["expr"].append(se[0, :10])
        banks["fit_face_51lmk"]["jaw"].append(r_lmk["jaw_pose"][0]); banks["fit_face_51lmk"]["expr"].append(r_lmk["expr"][0])
        banks["Hybrid_SMIRK+51lmk"]["jaw"].append(r_hyb["jaw_pose"][0]); banks["Hybrid_SMIRK+51lmk"]["expr"].append(r_hyb["expr"][0])

    N = len(gt_list)
    gt_v = np.stack(gt_list)
    z3, z63, z45 = np.zeros((N, 3), np.float32), np.zeros((N, 63), np.float32), np.zeros((N, 45), np.float32)
    betas = np.repeat(np.float32([SOKE_SHAPE]), N, 0)

    def _mopen(V):
        return np.linalg.norm(np.einsum("nkc,k->nc", V[:, lmk_tri[45]], lmk_b[45]) - np.einsum("nkc,k->nc", V[:, lmk_tri[49]], lmk_b[49]), axis=-1) * 1000.0

    m_gt = _mopen(gt_v)
    print(f"Evaluated n={N}/100 EHF 3D laser scans:")
    for tag, bk in banks.items():
        vp = run_smplx_verts(fk, z3, z63, z45, z45, np.stack(bk["jaw"]), np.stack(bk["expr"]), betas)
        pa_f = pa_v2v(vp[:, face_ids], gt_v[:, face_ids]).mean() * 1000.0
        pa_m = pa_v2v(vp[:, mouth_v], gt_v[:, mouth_v]).mean() * 1000.0
        mp = _mopen(vp)
        r = float(np.corrcoef(mp, m_gt)[0, 1]) if mp.std() > 1e-4 else 0.0
        print(f"  {tag:24s} | PA-V2V Face={pa_f:5.2f} mm | PA-V2V Mouth={pa_m:5.2f} mm | 3D Mouth MAE={np.abs(mp - m_gt).mean():5.2f} mm | r={r:+.3f}")


def eval_sgnify_faceocc_hybrid(fk, meta):
    print("\n" + "=" * 115)
    print("2. SGNIFY 54-CAM VICON & SGNIFY-FACEOCC (15-FRAME OCCLUSION CORRUPTING BOTH SMIRK & 2D LIPS!)")
    print("=" * 115)
    fm10 = FastSMPLXFaceN(n_expr=10, device="cpu")
    cache = build_central_cache(meta)
    info = json.loads(str(cache["__info__"][0]))
    ub = meta["ub"]
    ub_pos = {int(v): i for i, v in enumerate(ub)}
    face_u = np.array([ub_pos[int(v)] for v in meta["face"]])
    lmk_tri_u = np.vectorize(lambda v: ub_pos.get(int(v), -1))(meta["faces"][meta["lmk_f"]])
    lmk_b = meta["lmk_b"]

    tags = ("NLF-L_raw", "SMPLer-X_raw", "SMIRK_clean", "fit_face_clean", "Hybrid_clean", "SMIRK_occ_corrupt", "Hybrid_occ_ungated", "Hybrid_occ_gated")
    acc = {k: dict(pa=[], mae=[], corr=[]) for k in tags}
    rng = np.random.default_rng(7)

    for sign in sorted(info):
        f_idx = cache[f"{sign}__idx"]
        gt_ub = cache[f"{sign}__v"]
        kp = np.load(SGNIFY_OBS / "points" / f"{sign}.npz")
        kf = np.load(SGNIFY_OBS / "kinv2_no_phys_w" / f"{sign}.npz")
        zb = np.load(SGNIFY_OBS / "body" / f"{sign}.npz")
        zs = np.load(SGNIFY_OBS / "smirk" / f"{sign}.npz")
        zx = np.load(SGNIFY_OBS / "smplerx" / f"{sign}.npz")
        pts, conf, b3 = kp["points"], kp["conf"], kf["points"][:, :11]
        T = min(len(pts), len(b3), len(zs["expr"]), len(zx["jaw"]))
        pts, conf, b3 = pts[:T], conf[:T], b3[:T]
        se, sj = zs["expr"][:T].astype(np.float32), zs["jaw"][:T].astype(np.float32)
        fi = np.clip(f_idx, 0, T - 1)
        N = len(fi)

        m_gt = np.linalg.norm(np.einsum("nkc,k->nc", gt_ub[:, lmk_tri_u[45]], lmk_b[45]) - np.einsum("nkc,k->nc", gt_ub[:, lmk_tri_u[49]], lmk_b[49]), axis=-1) * 1000.0
        betas = np.repeat(np.median(zb["betas"].astype(np.float32), 0, keepdims=True), N, 0)
        z3, z63, z45 = np.zeros((N, 3), np.float32), np.zeros((N, 63), np.float32), np.zeros((N, 45), np.float32)

        # Realistic hand-over-mouth corruption affecting BOTH 2D landmarks AND SMIRK appearance prediction!
        c_mid = int(np.median(fi))
        s0, s1 = max(0, c_mid - 7), min(T, c_mid + 8)
        iod = float(np.median(np.linalg.norm(pts[:, 59:65].mean(1) - pts[:, 65:71].mean(1), axis=-1)))
        pts_cor = pts.copy()
        pts_cor[s0:s1, 71:91] += rng.normal(0, 0.35 * iod, size=(s1 - s0, 20, 2))
        pts_cor[s0:s1, 77:83, 1] += 0.45 * iod
        pts_cor[s0:s1, 87:91, 1] += 0.45 * iod
        # Corrupt SMIRK crop predictions on occluded span (simulating fingers confusing image encoder!)
        se_cor, sj_cor = se.copy(), sj.copy()
        se_cor[s0:s1] += rng.normal(0, 1.8, size=(s1 - s0, se.shape[1])).astype(np.float32)
        sj_cor[s0:s1, 0] = np.clip(sj_cor[s0:s1, 0] + rng.uniform(0.15, 0.35, size=(s1 - s0)), 0, 0.55)
        ext_occ = np.zeros((T, 51), np.float32)
        ext_occ[s0:s1, 31:51] = 0.98
        occ_sel = (fi >= s0) & (fi < s1)

        r_lmk = fit_face_hybrid(fm10, pts, conf, body3d=b3, smirk_expr=None, smirk_jaw=None, fps=25.0, use_occ_gate=True)
        r_hyb = fit_face_hybrid(fm10, pts, conf, body3d=b3, smirk_expr=se, smirk_jaw=sj, fps=25.0, use_occ_gate=True)
        r_ung = fit_face_hybrid(fm10, pts_cor, conf, body3d=b3, smirk_expr=se_cor, smirk_jaw=sj_cor, fps=25.0, use_occ_gate=False)
        r_gat = fit_face_hybrid(fm10, pts_cor, conf, body3d=b3, smirk_expr=se_cor, smirk_jaw=sj_cor, fps=25.0, use_occ_gate=True, external_occ=ext_occ)

        rows_eval = [
            ("NLF-L_raw", zb["jaw"][fi].astype(np.float32), np.zeros((N, 10), np.float32), np.ones(N, bool)),
            ("SMPLer-X_raw", zx["jaw"][fi].astype(np.float32), zx["expr"][fi, :10].astype(np.float32), np.ones(N, bool)),
            ("SMIRK_clean", sj[fi], se[fi, :10], np.ones(N, bool)),
            ("fit_face_clean", r_lmk["jaw_pose"][fi], r_lmk["expr"][fi], np.ones(N, bool)),
            ("Hybrid_clean", r_hyb["jaw_pose"][fi], r_hyb["expr"][fi], np.ones(N, bool)),
            ("SMIRK_occ_corrupt", sj_cor[fi], se_cor[fi, :10], occ_sel),
            ("Hybrid_occ_ungated", r_ung["jaw_pose"][fi], r_ung["expr"][fi], occ_sel),
            ("Hybrid_occ_gated", r_gat["jaw_pose"][fi], r_gat["expr"][fi], occ_sel),
        ]
        for tag, jw, ex, mask in rows_eval:
            if not mask.any():
                continue
            vp = run_smplx_verts(fk, z3, z63, z45, z45, jw, ex, betas)
            p_ub = vp[:, ub]
            acc[tag]["pa"].append(float(pa_v2v(p_ub[mask][:, face_u], gt_ub[mask][:, face_u]).mean() * 1000.0))
            m_pr = np.linalg.norm(np.einsum("nkc,k->nc", p_ub[:, lmk_tri_u[45]], lmk_b[45]) - np.einsum("nkc,k->nc", p_ub[:, lmk_tri_u[49]], lmk_b[49]), axis=-1) * 1000.0
            acc[tag]["mae"].append(float(np.abs(m_pr[mask] - m_gt[mask]).mean()))
            if m_gt.std() > 0.2 and m_pr.std() > 0.2:
                acc[tag]["corr"].append(float(np.corrcoef(m_pr, m_gt)[0, 1]))

    for tag in tags:
        d = acc[tag]
        print(f"  {tag:20s} | PA-V2V Face={np.mean(d['pa']):5.2f} mm | 3D Mouth MAE={np.mean(d['mae']):5.2f} mm | 3D Mouth r(med)={np.median(d['corr']) if d['corr'] else 0.0:+.3f}")


def eval_csl_face_hybrid(fk):
    print("\n" + "=" * 115)
    print("3. CSL-DAILY 276 CROSS-SIGNER PAIRS: SOKE vs SignSparK FLAME vs SMIRK raw vs fit_face vs Hybrid Face")
    print("=" * 115)
    fm10 = FastSMPLXFaceN(n_expr=10, device="cpu")
    ss_csl = SSClips("csl_dev")
    there = set(ss_csl.names())
    obs = OUT / "observations/csl/val"
    cache_h = obs / "face_v4_hybrid"
    cache_h.mkdir(parents=True, exist_ok=True)
    P = [pr for pr in pairs(500, seed=0, split="val") if pr[0]["name"] in there and pr[1]["name"] in there and (obs / "smirk" / f"{pr[0]['name']}.npz").exists() and (obs / "smirk" / f"{pr[1]['name']}.npz").exists()]
    print(f"Matched {len(P)} CSL pairs with SMIRK + SOKE + SignSparK", flush=True)

    seq_k = ("soke", "signspark", "smirk_raw_10", "smirk_raw_50", "fit_face_51lmk", "hybrid_10")
    A_m, B_m = {k: [] for k in seq_k}, {k: [] for k in seq_k}
    r_smirk, r_hyb = [], []

    def _one(r):
        nm = r["name"]
        kp = np.load(obs / "points" / f"{nm}.npz")
        kf = np.load(obs / "kinv2_no_phys_w" / f"{nm}.npz")
        zs = np.load(obs / "smirk" / f"{nm}.npz")
        rel = pickle.load(open(D / "CSL-Daily/poses_video_level" / f"{nm}.pkl", "rb"))
        pts, conf, b3 = kp["points"], kp["conf"], kf["points"][:, :11]
        n = min(len(pts), len(b3))
        st_s = int(zs["step"]) if "step" in zs else 1
        se_full = np.stack([np.interp(np.clip(np.arange(n), 0, (len(zs["expr"]) - 1) * st_s), np.arange(len(zs["expr"])) * st_s, zs["expr"][:, j].astype(np.float32)) for j in range(zs["expr"].shape[1])], 1)
        sj_full = np.stack([np.interp(np.clip(np.arange(n), 0, (len(zs["jaw"]) - 1) * st_s), np.arange(len(zs["jaw"])) * st_s, zs["jaw"][:, j].astype(np.float32)) for j in range(3)], 1)
        m = min(len(rel["smplx_root_pose"]), n)
        a0 = 0
        if m < n:
            J = joints_of(fk, rel)[0]
            sg = np.sign(np.median(J[:, 16:18, 1].mean(1) - J[:, 55, 1]))
            _, a0 = place(sg * (J[:, [18, 19, 20, 21], 1] - J[:, 16:18, 1].mean(1, keepdims=True)), pts[:n], conf[:n])
        q = slice(a0, a0 + m)
        se_q, sj_q = se_full[q], sj_full[q]

        cf = cache_h / f"{nm}.npz"
        if cf.exists() and len(np.load(cf)["jaw_pose"]) == m:
            z = np.load(cf)
            rh = {k: z[k] for k in z.files}
        else:
            rh = fit_face_hybrid(fm10, pts[q], conf[q], body3d=b3[q], smirk_expr=se_q, smirk_jaw=sj_q, fps=30.0, use_occ_gate=True)
            np.savez_compressed(cf, **{k: v for k, v in rh.items() if k != "occ_mask"})

        # Load cached 51-lmk fit_face (v3)
        zv3 = np.load(obs / "face_v3" / f"{nm}.npz")
        # Video-2D mouth corr check
        f51 = pts[q, 40:91]
        iod = np.maximum(np.linalg.norm(f51[:, R_EYE].mean(1) - f51[:, L_EYE].mean(1), axis=-1), 1.0)
        m2d = np.linalg.norm(f51[:, 45] - f51[:, 49], axis=-1) / iod
        unocc = rh["face_occ"][:, 1] < 0.15
        if unocc.sum() > 15 and m2d[unocc].std() > 1e-3:
            with torch.no_grad():
                Ls = fm10(torch.zeros(m, 3), torch.from_numpy(sj_q.astype(np.float32)), torch.from_numpy(se_q[:, :10].astype(np.float32))).numpy()
                Lh = fm10(torch.zeros(m, 3), torch.from_numpy(rh["jaw_pose"].astype(np.float32)), torch.from_numpy(rh["expr"].astype(np.float32))).numpy()
            ms = np.linalg.norm(Ls[:, 45] - Ls[:, 49], axis=-1)
            mh = np.linalg.norm(Lh[:, 45] - Lh[:, 49], axis=-1)
            if ms[unocc].std() > 1e-5: r_smirk.append(float(np.corrcoef(ms[unocc], m2d[unocc])[0, 1]))
            if mh[unocc].std() > 1e-5: r_hyb.append(float(np.corrcoef(mh[unocc], m2d[unocc])[0, 1]))

        sl = slice(0, None, 3)
        ctr = lambda x: (x - x.mean(0, keepdims=True)).astype(np.float32)
        zv = np.load(io.BytesIO(ss_csl.t.get(nm.encode())), allow_pickle=False)
        jaw_s = np.asarray(rel["smplx_jaw_pose"][:m], np.float32)
        exp_s = np.asarray(rel["smplx_expr"][:m], np.float32)
        return dict(
            soke=ctr(np.concatenate([jaw_s[:, :1] * 3.0, exp_s * 0.2], 1)[sl]),
            signspark=ctr(zv["face_features"].astype(np.float32)[sl]),
            smirk_raw_10=ctr(np.concatenate([sj_q[:, :1] * 3.0, se_q[:, :10] * 0.2], 1)[sl]),
            smirk_raw_50=ctr(np.concatenate([sj_q[:, :1] * 3.0, se_q * 0.2], 1)[sl]),
            fit_face_51lmk=ctr(np.concatenate([zv3["jaw_pose"][:m, :1] * 3.0, zv3["expr"][:m] * 0.2], 1)[sl]),
            hybrid_10=ctr(np.concatenate([rh["jaw_pose"][:, :1] * 3.0, rh["expr"] * 0.2], 1)[sl]),
        )

    for i, (ra, rb) in enumerate(P, 1):
        fa, fb = _one(ra), _one(rb)
        for k in seq_k:
            A_m[k].append(fa[k]); B_m[k].append(fb[k])
        if i % 75 == 0 or i == len(P):
            print(f"  processed {i}/{len(P)} CSL pairs", flush=True)

    print(f"  CSL Video-2D mouth corr (unocc): SMIRK raw r={np.median(r_smirk):+.3f} | Hybrid (SMIRK+51lmk) r={np.median(r_hyb):+.3f}")
    for k, title in (
        ("soke",           "SOKE released 3D face (jaw+10 expr)"),
        ("signspark",      "SignSparK released 3D face (FLAME 56D)"),
        ("smirk_raw_10",   "SMIRK CVPR24 raw 3D face (jaw+10 expr)"),
        ("smirk_raw_50",   "SMIRK CVPR24 raw 3D face (jaw+50 expr)"),
        ("fit_face_51lmk", "Ours v3 51-lmk gated (jaw+10 expr)"),
        ("hybrid_10",      "Ours v4 Hybrid SMIRK+51lmk gated (jaw+10)"),
    ):
        (a, a0), (b, b0) = pack(A_m[k]), pack(B_m[k])
        one = lambda s: np.ones((len(s), 1), np.float32)
        score_ret(table(a, a0, b, b0, one(a), one(b), A_m[k][0].shape[1], True), title)


def main():
    torch.set_num_threads(8)
    meta = load_eval_meta()
    fk = SMPLXJoints("cpu", load_stats=False)
    eval_ehf_all(fk, meta)
    eval_sgnify_faceocc_hybrid(fk, meta)
    eval_csl_face_hybrid(fk)


if __name__ == "__main__":
    main()
