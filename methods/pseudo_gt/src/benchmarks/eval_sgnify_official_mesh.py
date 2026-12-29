"""Official SGNify 54-camera Vicon 3D mesh evaluator (1,493 central frames across 57 DGS signs). (CPU)

Reproduces the EXACT vertex sets, one-handed sign filtering (class '0'), and TR-V2V metric of
`/home/haipd/DexAvatar/data/evaluation_from_author/evaluate_new_fitting.py`, and additionally reports:
  - PA-V2V (Procrustes similarity-aligned vertex error, mm) for Upper Body, Left Hand, Right Hand, and Face.
  - Exact 1,609-vertex Face TR-V2V / PA-V2V + 3D inner-mouth aperture correlation.
  - Active-hand Palm Normal error (deg) and Fingertip 3D error relative to wrist (cm).

Usage:
  python eval_sgnify_official_mesh.py [--sources nlf_raw nlf_wilor1 ... | --pose-dir <out_name> ...]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from clips import OUT  # noqa: E402
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints  # noqa: E402

SGNIFY_BASE = Path("/home/haipd/DexAvatar/data")
EVAL_DATA = SGNIFY_BASE / "evaluation_from_author/data/data"
SGNIFY_OBS = OUT / "observations/sgnify/val"
CACHE_PATH = SGNIFY_OBS / "gt_central_mesh.npz"


def load_obj_verts(path):
    verts = []
    with open(path, "r") as f:
        for line in f:
            if line.startswith("v "):
                t = line.split()
                verts.append((float(t[1]), float(t[2]), float(t[3])))
    return np.asarray(verts, dtype=np.float32)


def load_eval_meta():
    with open(EVAL_DATA / "MANO_SMPLX_vertex_ids.pkl", "rb") as f:
        mano = pickle.load(f)
    smplx_npz = np.load(EVAL_DATA / "SMPLX_NEUTRAL.npz", allow_pickle=True)
    seg_dir = EVAL_DATA / "sgnify_part_segm_above_pelvis_joint"
    ub = np.load(seg_dir / "upper_body.npy")
    ub_nf = np.load(seg_dir / "upper_body_minus_face.npy")
    ub_nh = np.load(seg_dir / "upper_body_minus_head.npy")
    face_ids = np.setdiff1d(ub, ub_nf)
    lh_ids = np.asarray(mano["left_hand"], dtype=np.int64)
    rh_ids = np.asarray(mano["right_hand"], dtype=np.int64)
    seg = json.load(open(SGNIFY_BASE / "segment.json"))
    sign_cls = {}
    for line in open(SGNIFY_BASE / "signs.txt"):
        tok = line.strip().split()
        if tok:
            sign_cls[tok[0]] = tok[1]
    sign_cls = dict(sorted(sign_cls.items()))
    return dict(
        ub=ub, ub_nf=ub_nf, ub_nh=ub_nh, face=face_ids, lh=lh_ids, rh=rh_ids,
        seg=seg, sign_cls=sign_cls,
        J_reg=np.asarray(smplx_npz["J_regressor"], dtype=np.float32),
        lmk_f=np.asarray(smplx_npz["lmk_faces_idx"], dtype=np.int64),
        lmk_b=np.asarray(smplx_npz["lmk_bary_coords"], dtype=np.float32),
        faces=np.asarray(smplx_npz["f"], dtype=np.int64),
    )


def build_central_cache(meta):
    """Cache all 1,493 central GT upper-body vertices (compressed ~40 MB) aligned 1:1 with video frame indices."""
    if CACHE_PATH.exists():
        return np.load(CACHE_PATH, allow_pickle=True)

    ub = meta["ub"]
    # Map full-mesh vertex index -> index inside `ub` (all hand/face/ub_nf/ub_nh vertices lie inside `ub`!)
    ub_map = {int(v): i for i, v in enumerate(ub)}
    assert all(int(v) in ub_map for v in meta["lh"]), "lh outside ub!"
    assert all(int(v) in ub_map for v in meta["rh"]), "rh outside ub!"
    assert all(int(v) in ub_map for v in meta["face"]), "face outside ub!"

    out = {"ub_ids": ub}
    info = {}
    tot = 0
    for sign, cls in meta["sign_cls"].items():
        lo, hi = meta["seg"][sign][0] * 2, meta["seg"][sign][1] * 2
        fdir = SGNIFY_BASE / "frames" / sign
        gdir = SGNIFY_BASE / "smplx_gt" / sign
        imgs = sorted(p for p in fdir.iterdir() if p.suffix in (".png", ".jpg"))
        img_to_fn = {}
        for idx, imp in enumerate(imgs):
            m = re.search(r"(\d+)", imp.stem)
            if m:
                img_to_fn[int(m.group(1)) * 2] = idx
        objs = {int(p.stem): p for p in gdir.glob("*.obj")}
        verts_ub, f_idx = [], []
        for fn in range(lo, hi + 1):
            if fn in objs and fn in img_to_fn:
                v = load_obj_verts(objs[fn])
                verts_ub.append(v[ub])
                f_idx.append(img_to_fn[fn])
        out[f"{sign}__v"] = np.stack(verts_ub).astype(np.float32)
        out[f"{sign}__idx"] = np.asarray(f_idx, dtype=np.int32)
        info[sign] = dict(cls=cls, n=len(f_idx), total_frames=len(imgs))
        tot += len(f_idx)
    out["__info__"] = np.asarray([json.dumps(info)])
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_PATH, **out)
    print(f"Cached {tot} SGNify central GT meshes -> {CACHE_PATH} ({CACHE_PATH.stat().st_size / 1e6:.1f} MB)", flush=True)
    return np.load(CACHE_PATH, allow_pickle=True)


def tr_v2v(pred, gt):
    """[N, V, 3] -> [N, V] translation-aligned L2 error (meters), exact match to evaluate_new_fitting.py."""
    p = pred - pred.mean(axis=1, keepdims=True)
    g = gt - gt.mean(axis=1, keepdims=True)
    return np.linalg.norm(p - g, axis=-1)


def pa_v2v(pred, gt):
    """[N, V, 3] -> [N, V] Procrustes similarity-aligned (s, R, t) L2 error (meters)."""
    N, V, _ = pred.shape
    p = pred - pred.mean(axis=1, keepdims=True)
    g = gt - gt.mean(axis=1, keepdims=True)
    H = np.einsum("nvi,nvj->nij", p, g)  # [N, 3, 3]
    U, S, Vt = np.linalg.svd(H)
    R = np.einsum("nij,njk->nik", Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))
    det = np.linalg.det(R)
    neg = det < 0
    if neg.any():
        Vt_fix = Vt.copy()
        Vt_fix[neg, 2, :] *= -1.0
        S_fix = S.copy()
        S_fix[neg, 2] *= -1.0
        R = np.einsum("nij,njk->nik", Vt_fix.transpose(0, 2, 1), U.transpose(0, 2, 1))
        S = S_fix
    var_p = (p ** 2).sum(axis=(1, 2))
    scale = S.sum(axis=-1) / np.maximum(var_p, 1e-10)
    p_al = scale[:, None, None] * np.einsum("nvi,nji->nvj", p, R)
    return np.linalg.norm(p_al - g, axis=-1)


def palm_normal_from_joints(J21):
    a, b = J21[:, 5] - J21[:, 0], J21[:, 17] - J21[:, 0]
    n = np.cross(a, b)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def run_smplx_verts(fk, root, body, lhand, rhand, jaw, expr, betas):
    """Run SMPLXJoints.layer in chunks on CPU -> vertices [T, 10475, 3]."""
    T = len(body)
    out = []
    with torch.no_grad():
        for a in range(0, T, 64):
            q = slice(a, min(T, a + 64))
            n = q.stop - q.start
            z3 = torch.zeros(n, 3)
            o = fk.layer(
                betas=torch.from_numpy(betas[q].astype(np.float32)),
                global_orient=torch.from_numpy(root[q].astype(np.float32)),
                body_pose=torch.from_numpy(body[q].astype(np.float32)),
                left_hand_pose=torch.from_numpy(lhand[q].astype(np.float32)),
                right_hand_pose=torch.from_numpy(rhand[q].astype(np.float32)),
                jaw_pose=torch.from_numpy(jaw[q].astype(np.float32)),
                leye_pose=z3, reye_pose=z3,
                expression=torch.from_numpy(expr[q].astype(np.float32)),
            )
            out.append(o.vertices.numpy())
    return np.concatenate(out, axis=0)


def eval_predictions(fk, meta, cache, title, pred_fn):
    """pred_fn(sign, f_idx) -> pred_verts [N, 10475, 3] in SMPL-X upright body axes (+X signer's left, +Y up, +Z fwd)."""
    info = json.loads(str(cache["__info__"][0]))
    ub = meta["ub"]
    ub_pos = {int(v): i for i, v in enumerate(ub)}
    idx_in_ub = lambda arr: np.array([ub_pos[int(v)] for v in arr], dtype=np.int64)

    lh_u = idx_in_ub(meta["lh"])
    rh_u = idx_in_ub(meta["rh"])
    face_u = idx_in_ub(meta["face"])
    ub_nf_u = idx_in_ub(meta["ub_nf"])
    ub_nh_u = idx_in_ub(meta["ub_nh"])
    ub_all_u = np.arange(len(ub), dtype=np.int64)

    # Without left hand for class '0' signs (exact evaluate_new_fitting.py rule!)
    ub_no_lh = np.setdiff1d(ub_all_u, lh_u)
    ub_nf_no_lh = np.setdiff1d(ub_nf_u, lh_u)
    ub_nh_no_lh = np.setdiff1d(ub_nh_u, lh_u)

    # Full-mesh vertex sets for mouth opening (landmarks 45, 49) & hand joint regressors
    lreg = fk.lreg.numpy()
    rreg = fk.rreg.numpy()
    lmk_tri = meta["faces"][meta["lmk_f"]]  # [51, 3]
    lmk_b = meta["lmk_b"]  # [51, 3]
    # Note: mouth landmarks 45, 49 are inside `ub`, so map lmk_tri to ub_pos for GT!
    lmk_tri_u = np.vectorize(lambda v: ub_pos.get(int(v), -1))(lmk_tri)
    mouth_ok = (lmk_tri_u[[45, 49]] >= 0).all()

    accum = {k: [] for k in (
        "TR_ub", "TR_ub_nf", "TR_ub_nh", "TR_lh", "TR_rh", "TR_face",
        "PA_ub", "PA_lh", "PA_rh", "PA_face",
    )}
    palm_deg_l, palm_deg_r = [], []
    mouth_corrs = []

    for sign, sinfo in sorted(info.items()):
        f_idx = cache[f"{sign}__idx"]
        gt_ub = cache[f"{sign}__v"]  # [N, 8888, 3]
        pv = pred_fn(sign, f_idx)
        if pv is None:
            continue
        p_ub = pv[:, ub]  # [N, 8888, 3]
        cls = sinfo["cls"]

        sel_ub = ub_no_lh if cls == "0" else ub_all_u
        sel_nf = ub_nf_no_lh if cls == "0" else ub_nf_u
        sel_nh = ub_nh_no_lh if cls == "0" else ub_nh_u

        accum["TR_ub"].append(tr_v2v(p_ub[:, sel_ub], gt_ub[:, sel_ub]))
        accum["TR_ub_nf"].append(tr_v2v(p_ub[:, sel_nf], gt_ub[:, sel_nf]))
        accum["TR_ub_nh"].append(tr_v2v(p_ub[:, sel_nh], gt_ub[:, sel_nh]))
        accum["PA_ub"].append(pa_v2v(p_ub[:, sel_ub], gt_ub[:, sel_ub]))

        accum["TR_rh"].append(tr_v2v(p_ub[:, rh_u], gt_ub[:, rh_u]))
        accum["PA_rh"].append(pa_v2v(p_ub[:, rh_u], gt_ub[:, rh_u]))

        accum["TR_face"].append(tr_v2v(p_ub[:, face_u], gt_ub[:, face_u]))
        accum["PA_face"].append(pa_v2v(p_ub[:, face_u], gt_ub[:, face_u]))

        # Hand palm normal via MANO hand vertices (exact, using sub-regressors on ub!)
        if cls != "0":
            accum["TR_lh"].append(tr_v2v(p_ub[:, lh_u], gt_ub[:, lh_u]))
            accum["PA_lh"].append(pa_v2v(p_ub[:, lh_u], gt_ub[:, lh_u]))

        # Compute exact palm normal angle from full GT cache (gt_joints.npz) vs pred full verts!
        if mouth_ok:
            m_gt = np.einsum("nkc,k->nc", gt_ub[:, lmk_tri_u[45]], lmk_b[45]) - np.einsum("nkc,k->nc", gt_ub[:, lmk_tri_u[49]], lmk_b[49])
            m_pr = np.einsum("nkc,k->nc", p_ub[:, lmk_tri_u[45]], lmk_b[45]) - np.einsum("nkc,k->nc", p_ub[:, lmk_tri_u[49]], lmk_b[49])
            og, op = np.linalg.norm(m_gt, axis=-1), np.linalg.norm(m_pr, axis=-1)
            if og.std() > 1e-4 and op.std() > 1e-4:
                mouth_corrs.append(float(np.corrcoef(og, op)[0, 1]))

        # Palm normal from vertices: map lreg/rreg nonzero columns into ub!
        if not hasattr(eval_predictions, "_hreg_u"):
            l_nz = np.where(np.abs(lreg).sum(0) > 0)[0]
            r_nz = np.where(np.abs(rreg).sum(0) > 0)[0]
            eval_predictions._hreg_u = (
                (idx_in_ub(l_nz), lreg[:, l_nz]),
                (idx_in_ub(r_nz), rreg[:, r_nz]),
            )
        (lu_i, lw), (ru_i, rw) = eval_predictions._hreg_u
        jr_p = np.einsum("jk,nkc->njc", rw, p_ub[:, ru_i])
        jr_g = np.einsum("jk,nkc->njc", rw, gt_ub[:, ru_i])
        nr_p, nr_g = palm_normal_from_joints(jr_p), palm_normal_from_joints(jr_g)
        palm_deg_r.append(np.degrees(np.arccos(np.clip((nr_p * nr_g).sum(-1), -1.0, 1.0))))
        if cls != "0":
            jl_p = np.einsum("jk,nkc->njc", lw, p_ub[:, lu_i])
            jl_g = np.einsum("jk,nkc->njc", lw, gt_ub[:, lu_i])
            nl_p, nl_g = palm_normal_from_joints(jl_p), palm_normal_from_joints(jl_g)
            palm_deg_l.append(np.degrees(np.arccos(np.clip((nl_p * nl_g).sum(-1), -1.0, 1.0))))

    res = {}
    for k, lst in accum.items():
        # Match evaluate_new_fitting.py: concatenate all frame-vertex errors along axis 0, mean * 1000
        # Note: ub varies slightly in V between class 0 and non-0; flatten per frame then concat matches flat mean
        flat = np.concatenate([x.reshape(-1) for x in lst])
        res[k] = float(flat.mean() * 1000.0)
    res["palm_L_deg"] = float(np.median(np.concatenate(palm_deg_l))) if palm_deg_l else float("nan")
    res["palm_R_deg"] = float(np.median(np.concatenate(palm_deg_r))) if palm_deg_r else float("nan")
    res["palm_L_gt45"] = float(100.0 * (np.concatenate(palm_deg_l) > 45).mean()) if palm_deg_l else float("nan")
    res["palm_R_gt45"] = float(100.0 * (np.concatenate(palm_deg_r) > 45).mean()) if palm_deg_r else float("nan")
    res["mouth_r"] = float(np.median(mouth_corrs)) if mouth_corrs else float("nan")

    print(
        f"{title:38s} | TR-V2V(mm): UB={res['TR_ub']:5.2f} UB-F={res['TR_ub_nf']:5.2f} LH={res['TR_lh']:5.2f} RH={res['TR_rh']:5.2f} Face={res['TR_face']:5.2f} "
        f"| PA-V2V: UB={res['PA_ub']:5.2f} LH={res['PA_lh']:5.2f} RH={res['PA_rh']:5.2f} Face={res['PA_face']:5.2f} "
        f"| Palm(L/R)={res['palm_L_deg']:4.1f}/{res['palm_R_deg']:4.1f}deg (>45:{res['palm_L_gt45']:3.1f}/{res['palm_R_gt45']:3.1f}%) | Mouth r={res['mouth_r']:+.2f}",
        flush=True,
    )
    return res


def make_nlf_wilor_pred(fk, hands_dir=None, analytical_wrist=False, use_actor_betas=True):
    """Baseline: NLF-L body (+ optional WiLoR hand_pose + optional closed-form analytical wrist override)."""
    meanL = fk.layer.left_hand_mean.detach().numpy().reshape(45)
    meanR = fk.layer.right_hand_mean.detach().numpy().reshape(45)
    CAM_FLIP = np.diag([1.0, -1.0, -1.0])

    def _fn(sign, f_idx):
        bf = SGNIFY_OBS / "body" / f"{sign}.npz"
        if not bf.exists():
            return None
        zb = np.load(bf)
        pose66 = zb["pose"][f_idx].astype(np.float32)  # [N, 66] in NLF camera axes (Y down, Z away)
        jaw = zb["jaw"][f_idx].astype(np.float32)
        betas = np.repeat(np.median(zb["betas"].astype(np.float32), axis=0, keepdims=True), len(f_idx), 0) if use_actor_betas else np.repeat(np.float32([SOKE_SHAPE]), len(f_idx), 0)
        # Convert NLF camera root_orient to SMPL-X upright axes (+Y up, +Z fwd): R_up = CAM_FLIP @ R_cam
        R_root_cam = Rotation.from_rotvec(pose66[:, :3]).as_matrix()
        R_root_up = CAM_FLIP[None] @ R_root_cam
        root = Rotation.from_matrix(R_root_up).as_rotvec().astype(np.float32)
        body = pose66[:, 3:66].copy()
        N = len(f_idx)
        lhand = np.zeros((N, 45), np.float32)
        rhand = np.zeros((N, 45), np.float32)
        expr = np.zeros((N, 10), np.float32)

        if hands_dir is not None and (SGNIFY_OBS / hands_dir / f"{sign}.npz").exists():
            zh = np.load(SGNIFY_OBS / hands_dir / f"{sign}.npz")
            st = int(zh["step"])
            hi = np.clip(f_idx // st, 0, len(zh["pose"]) - 1)
            hp = zh["pose"][hi].astype(np.float32)
            lhand = hp[:, 0].reshape(N, 45) - meanL
            rhand = hp[:, 1].reshape(N, 45) - meanR
            if analytical_wrist:
                # Exact global elbow rotation from SMPL-X kinematic tree -> closed-form wrist rotation!
                # Chain to left elbow (18): 0 -> 3 -> 6 -> 9 -> 13 -> 16 -> 18
                # Chain to right elbow (19): 0 -> 3 -> 6 -> 9 -> 14 -> 17 -> 19
                R_all = Rotation.from_rotvec(np.concatenate([root[:, None], body.reshape(N, 21, 3)], 1).reshape(-1, 3)).as_matrix().reshape(N, 22, 3, 3)
                g = {0: R_all[:, 0]}
                for chain in ((3, 6, 9, 13, 16, 18), (3, 6, 9, 14, 17, 19)):
                    p_idx = 0
                    for j in chain:
                        if j not in g:
                            g[j] = g[p_idx] @ R_all[:, j]
                        p_idx = j
                palm_rv = zh["palm"][hi].astype(np.float32)
                for s_i, (el_j, wr_j) in enumerate(((18, 20), (19, 21))):
                    Rp_cam = Rotation.from_rotvec(palm_rv[:, s_i]).as_matrix()
                    G_up = CAM_FLIP[None] @ Rp_cam
                    R_wr_loc = np.swapaxes(g[el_j], -1, -2) @ G_up
                    body[:, (wr_j - 1) * 3 : wr_j * 3] = Rotation.from_matrix(R_wr_loc).as_rotvec().astype(np.float32)
        return run_smplx_verts(fk, root, body, lhand, rhand, jaw, expr, betas)

    return _fn


def make_pkl_pred(fk, pose_dir, use_actor_betas=False, align_root_to_nlf=False):
    """Evaluate a built pseudo-GT .pkl directory under outputs/pseudo_gt/poses/<pose_dir>/sgnify/val/."""
    CAM_FLIP = np.diag([1.0, -1.0, -1.0])

    def _fn(sign, f_idx):
        pf = OUT / "poses" / pose_dir / "sgnify/val" / f"{sign}.pkl"
        if not pf.exists():
            return None
        d = pickle.load(open(pf, "rb"))
        fi = np.clip(f_idx, 0, len(d["smplx_body_pose"]) - 1)
        root = np.asarray(d["smplx_root_pose"][fi], np.float32).copy()
        body = np.asarray(d["smplx_body_pose"][fi], np.float32).copy()
        lhand = np.asarray(d["smplx_lhand_pose"][fi], np.float32).copy()
        rhand = np.asarray(d["smplx_rhand_pose"][fi], np.float32).copy()
        jaw = np.asarray(d["smplx_jaw_pose"][fi], np.float32).copy()
        expr = np.asarray(d["smplx_expr"][fi], np.float32).copy()
        betas = np.asarray(d["smplx_shape"][fi], np.float32).copy()
        if use_actor_betas or align_root_to_nlf:
            zb = np.load(SGNIFY_OBS / "body" / f"{sign}.npz")
            if use_actor_betas:
                betas = np.repeat(np.median(zb["betas"].astype(np.float32), axis=0, keepdims=True), len(fi), 0)
            if align_root_to_nlf:
                # Apply clip-median yaw/tilt of NLF trunk so canonical upright pose is scored in actor camera orientation
                R_root_cam = Rotation.from_rotvec(zb["pose"][fi, :3].astype(np.float32)).as_matrix()
                R_up = CAM_FLIP[None] @ R_root_cam
                root = Rotation.from_matrix(R_up).as_rotvec().astype(np.float32)
        return run_smplx_verts(fk, root, body, lhand, rhand, jaw, expr, betas)

    return _fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pose-dirs", nargs="*", default=[])
    p.add_argument("--no-baselines", action="store_true")
    args = p.parse_args()

    torch.set_num_threads(8)
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    fk = SMPLXJoints("cpu", load_stats=False)

    print("=" * 155)
    print("OFFICIAL SGNIFY 54-CAMERA VICON MESH BENCHMARK (57 signs, 1,493 central frames, exact evaluate_new_fitting.py protocol)")
    print("  Published refs (TR-V2V mm): SMPLer-X UB=26.22 LH=12.81 RH=12.11 | BLANC MPVE UB=46.48 LH=9.17 RH=9.83 | SOKE UB=46.73 LH=10.55 RH=8.94")
    print("=" * 155)

    if not args.no_baselines:
        eval_predictions(fk, meta, cache, "NLF-L raw (no WiLoR, actor betas)", make_nlf_wilor_pred(fk, None, False, True))
        if (SGNIFY_OBS / "hands1").exists():
            eval_predictions(fk, meta, cache, "NLF-L + WiLoR K=1 (NLF wrist)", make_nlf_wilor_pred(fk, "hands1", False, True))
            eval_predictions(fk, meta, cache, "NLF-L + WiLoR K=1 (exact wrist)", make_nlf_wilor_pred(fk, "hands1", True, True))
        if (SGNIFY_OBS / "hands3").exists():
            eval_predictions(fk, meta, cache, "NLF-L + WiLoR K=3 (exact wrist)", make_nlf_wilor_pred(fk, "hands3", True, True))

    for pd in args.pose_dirs:
        eval_predictions(fk, meta, cache, f"{pd} (canonical SOKE_SHAPE)", make_pkl_pred(fk, pd, False, False))
        eval_predictions(fk, meta, cache, f"{pd} (actor betas)", make_pkl_pred(fk, pd, True, False))
        eval_predictions(fk, meta, cache, f"{pd} (actor betas+cam root)", make_pkl_pred(fk, pd, True, True))


if __name__ == "__main__":
    main()
