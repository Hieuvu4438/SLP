"""Control-checked Holistic SLP Metric Suite (M1-M6 + Face/Mouthing, Head NMF & Contact PoA) on 16 Known-Content Controls. (CPU)

Extends `validate_metrics.py` with 4 new holistic non-manual & contact metrics:
  - M2_contact / M3_contact (C3%): Place-of-Articulation contact distance error (hand-to-face + hand-to-hand proximity)
  - M2_mouth   / M3_mouth   (M3%): Occlusion-masked 3D inner-mouth aperture + lip width dynamics (mm)
  - M2_head    / M3_head    (H3%): 3D head orientation geodesic error (deg)
  - M5_msp                  (Msp): 3D mouthing aperture temporal dynamics ratio (catches dead/frozen mouthings)

Validates sensitivity AND specificity across 16 known-content controls on held-out real CSL-Daily cross-signer pairs
(including 6 new holistic controls: frozen_face, wrong_mouthing, frozen_head, head_yaw_45deg, contact_shift_8cm, mouth_occ_spike).

Usage:
  CUDA_VISIBLE_DEVICES="" python validate_metrics_holistic.py [n_pairs=60] [stride=2] [--pose-dir ours_v3_csl]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from build import place  # noqa: E402
from clips import OUT  # noqa: E402
from fit_face import FastSMPLXFace  # noqa: E402
from place_in_image import body as joints_of  # noqa: E402
from second_signer import D, dtw, pairs  # noqa: E402
from shape_noise import default_hand  # noqa: E402
from slp.data.sign_smplx import feats133  # noqa: E402
from slp.evaluation.metrics import dtw_cost as _dc, dtw_path, palm_frames  # noqa: E402
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, SMPLXJoints  # noqa: E402
from validate_metrics import procrustes_pairwise_hand  # noqa: E402

TIPS = [4, 8, 12, 16, 20]


def extract_holistic_rep(fk, fm, pose_dict, face_override=None, stride=2):
    """Extract canonical holistic pose + non-manual representation at given stride."""
    q = slice(0, None, stride)
    d = dict(pose_dict)
    T_full = len(d["smplx_body_pose"])
    face_occ_mouth = np.zeros(T_full, np.float32)

    if face_override is not None:
        m = min(T_full, len(face_override["jaw_pose"]))
        d["smplx_jaw_pose"] = face_override["jaw_pose"][:m].astype(np.float32)
        d["smplx_expr"] = face_override["expr"][:m].astype(np.float32)
        bp = np.asarray(d["smplx_body_pose"][:m], np.float32).reshape(m, 21, 3).copy()
        bp[:, 11] = face_override["neck_trunk_rv"][:m]
        bp[:, 14] = face_override["head_trunk_rv"][:m]
        d["smplx_body_pose"] = bp.reshape(m, 63)
        for k in ("smplx_root_pose", "smplx_lhand_pose", "smplx_rhand_pose", "smplx_shape"):
            d[k] = np.asarray(d[k])[:m]
        face_occ_mouth = face_override["face_occ"][:m, 1].astype(np.float32)
    elif "face_occ" in d:
        face_occ_mouth = np.asarray(d["face_occ"], np.float32)[:, 1]

    f133 = feats133(d)[q]
    j, l, r = (x.numpy().astype(np.float64) for x in fk(f133, normalised=False))
    seen = np.stack([~default_hand(np.asarray(d[f"smplx_{z}hand_pose"]))[1][q] for z in "lr"], 1)

    ub = j[:, list(UPPER_BODY_IDX)]
    arms_neck = ub - ub[:, :1]  # UPPER_BODY_IDX[0] = 12 (neck), P0.5 exact naming fix!
    sh_mid = j[:, [16, 17]].mean(1, keepdims=True)
    ew = j[:, [18, 19, 20, 21]] - sh_mid
    wrists = j[:, [20, 21]] - sh_mid
    # Contact proximity distances (meters): [L_wrist->nose, R_wrist->nose, L_wrist->R_wrist]
    nose = j[:, 55]
    d_lf = np.linalg.norm(j[:, 20] - nose, axis=-1)
    d_rf = np.linalg.norm(j[:, 21] - nose, axis=-1)
    d_hh = np.linalg.norm(j[:, 20] - j[:, 21], axis=-1)
    contact = np.stack([d_lf, d_rf, d_hh], axis=1)  # [T, 3] meters

    lh = l - l[:, :1]
    rh = r - r[:, :1]
    lf = palm_frames(lh)
    rf = palm_frames(rh)
    ltips = (lh @ lf)[:, TIPS]
    rtips = (rh @ rf)[:, TIPS]
    biman = j[:, 21] - j[:, 20]

    # 3D Head rotation matrix (neck 12 + head 15 in trunk frame) & 3D mouthing (inner aperture & lip width in mm)
    bp_q = np.asarray(d["smplx_body_pose"][q], np.float32).reshape(len(f133), 21, 3)
    R_neck = Rotation.from_rotvec(bp_q[:, 11]).as_matrix()
    R_head = Rotation.from_rotvec(bp_q[:, 14]).as_matrix()
    R_head_g = R_neck @ R_head  # [T, 3, 3]

    jaw_q = np.asarray(d["smplx_jaw_pose"][q], np.float32)
    expr_q = np.asarray(d["smplx_expr"][q], np.float32)
    with torch.no_grad():
        L3 = fm(torch.zeros(len(f133), 3), torch.from_numpy(jaw_q), torch.from_numpy(expr_q)).numpy()
    # [inner_open_mm, outer_open_mm, mouth_width_mm]
    m_in = np.linalg.norm(L3[:, 45] - L3[:, 49], axis=-1) * 1000.0
    m_out = np.linalg.norm(L3[:, 34] - L3[:, 40], axis=-1) * 1000.0
    m_wid = np.linalg.norm(L3[:, 31] - L3[:, 37], axis=-1) * 1000.0
    mouth = np.stack([m_in, m_out, m_wid], axis=1).astype(np.float64)
    occ_m = face_occ_mouth[q]

    return dict(
        arms_neck=arms_neck, ew=ew, wrists=wrists, contact=contact,
        lh=lh, rh=rh, lf=lf, rf=rf, ltips=ltips, rtips=rtips, biman=biman,
        head_R=R_head_g, mouth=mouth, occ_m=occ_m, seen=seen,
    )


def make_holistic_control(ref_rep, kind, train_mean=None, other_rep=None, second_rep=None):
    """Construct one of the 19 known-content controls (16 original + 3 benign meaning-preserving negatives!)."""
    if kind == "reference":
        return ref_rep
    if kind == "second_signer":
        return second_rep
    if kind == "wrong_sentence":
        return other_rep
    T = len(ref_rep["arms_neck"])
    if kind in ("benign_tempo_p12", "benign_tempo_m12"):
        # Meaning-preserving ±12% speed variation (valid negative control that must NOT trigger content failure!)
        scale = 1.12 if kind == "benign_tempo_p12" else 0.88
        Tn = max(8, int(round(T * scale)))
        q = np.linspace(0, T - 1, Tn)
        out = {}
        for k, v in ref_rep.items():
            if k in ("seen", "occ_m"):
                idx = np.clip(np.round(q).astype(int), 0, T - 1)
                out[k] = v[idx].copy()
            elif k in ("lf", "rf", "head_R"):
                idx = np.clip(np.round(q).astype(int), 0, T - 1)
                out[k] = v[idx].copy()
            else:
                flat = v.reshape(T, -1)
                res = np.stack([np.interp(q, np.arange(T), flat[:, j]) for j in range(flat.shape[1])], 1)
                out[k] = res.reshape((Tn,) + v.shape[1:]).astype(v.dtype)
        return out
    if kind == "benign_yaw_8deg":
        # Mild camera viewpoint yaw ±8 deg (meaning-preserving valid negative control!)
        out = {k: v.copy() for k, v in ref_rep.items()}
        R8 = Rotation.from_euler("y", 8.0, degrees=True).as_matrix()
        for k in ("arms_neck", "ew", "wrists", "biman"):
            out[k] = np.einsum("ij,...j->...i", R8, ref_rep[k])
        for k in ("lf", "rf", "head_R"):
            out[k] = np.einsum("ij,tjk->tik", R8, ref_rep[k])
        return out
    if kind == "frozen_train_mean":
        out = {}
        for k, v in train_mean.items():
            out[k] = np.repeat(v[None], T, 0)
        out["seen"] = np.ones((T, 2), bool)
        out["occ_m"] = np.zeros(T, np.float32)
        return out
    if kind == "frozen_clip_mean":
        out = {}
        for k, v in ref_rep.items():
            if k in ("seen", "occ_m"):
                out[k] = v.copy()
            elif k in ("lf", "rf", "head_R"):
                u, _, vt = np.linalg.svd(v.mean(0))
                R0 = (u * np.array([1.0, 1.0, np.linalg.det(u @ vt)])) @ vt
                out[k] = np.repeat(R0[None], T, 0)
            else:
                out[k] = np.repeat(v.mean(0, keepdims=True), T, 0)
        return out
    if kind == "amp_25pct":
        out = {}
        for k, v in ref_rep.items():
            if k in ("seen", "occ_m"):
                out[k] = v.copy()
            elif k in ("lf", "rf", "head_R"):
                u, _, vt = np.linalg.svd(v.mean(0))
                R0 = (u * np.array([1.0, 1.0, np.linalg.det(u @ vt)])) @ vt
                rv = Rotation.from_matrix(np.einsum("ij,tjk->tik", R0.T, v)).as_rotvec() * 0.25
                out[k] = np.einsum("ij,tjk->tik", R0, Rotation.from_rotvec(rv).as_matrix())
            else:
                m = v.mean(0, keepdims=True)
                out[k] = m + 0.25 * (v - m)
        return out
    if kind == "lowpass_1.5hz":
        b, a = butter(2, 1.5 / 7.5, btype="low")
        out = {}
        for k, v in ref_rep.items():
            if k in ("seen", "occ_m") or len(v) < 12:
                out[k] = v.copy()
            elif k in ("lf", "rf", "head_R"):
                M = filtfilt(b, a, v, axis=0)
                u, _, vt = np.linalg.svd(M)
                det = np.linalg.det(u @ vt)
                u[..., 2] *= det[..., None]
                out[k] = u @ vt
            else:
                out[k] = filtfilt(b, a, v, axis=0)
        return out
    if kind == "trunc_70pct":
        k_end = max(8, int(round(0.70 * T)))
        return {k: v[:k_end].copy() for k, v in ref_rep.items()}
    if kind == "desync_rhand_0.3s":
        sh = 5
        out = {k: v.copy() for k, v in ref_rep.items()}
        idx = np.clip(np.arange(T) - sh, 0, T - 1)
        out["arms_neck"][:, [4, 6]] = ref_rep["arms_neck"][idx][:, [4, 6]]
        out["ew"][:, [1, 3]] = ref_rep["ew"][idx][:, [1, 3]]
        out["wrists"][:, 1] = ref_rep["wrists"][idx, 1]
        out["rh"] = ref_rep["rh"][idx]
        out["rf"] = ref_rep["rf"][idx]
        out["rtips"] = ref_rep["rtips"][idx]
        out["biman"] = out["wrists"][:, 1] - out["wrists"][:, 0]
        out["contact"][:, 1] = ref_rep["contact"][idx, 1]
        out["contact"][:, 2] = np.linalg.norm(out["biman"], axis=-1)
        return out
    if kind == "palm_flip_90deg":
        out = {k: v.copy() for k, v in ref_rep.items()}
        R90 = Rotation.from_euler("x", 90, degrees=True).as_matrix()
        for fkey, hkey in (("lf", "lh"), ("rf", "rh")):
            F_old = ref_rep[fkey]
            F_new = F_old @ R90
            Q = np.einsum("tij,tjk->tik", F_new, np.swapaxes(F_old, -1, -2))
            out[fkey] = F_new
            out[hkey] = np.einsum("tij,tnj->tni", Q, ref_rep[hkey])
        return out
    # --- 6 NEW HOLISTIC CONTROLS ---
    if kind == "frozen_face":
        out = {k: v.copy() for k, v in ref_rep.items()}
        out["mouth"] = np.repeat(np.array([[0.42, 13.02, 47.52]]), T, 0)  # neutral closed mouth
        return out
    if kind == "wrong_mouthing":
        out = {k: v.copy() for k, v in ref_rep.items()}
        # Resample other sentence's mouthing to length T
        om = other_rep["mouth"]
        q = np.linspace(0, len(om) - 1, T)
        out["mouth"] = np.stack([np.interp(q, np.arange(len(om)), om[:, a]) for a in range(3)], 1)
        return out
    if kind == "frozen_head":
        out = {k: v.copy() for k, v in ref_rep.items()}
        out["head_R"] = np.repeat(np.eye(3)[None], T, 0)
        return out
    if kind == "head_yaw_45deg":
        out = {k: v.copy() for k, v in ref_rep.items()}
        R45 = Rotation.from_euler("y", 45, degrees=True).as_matrix()
        out["head_R"] = np.einsum("ij,tjk->tik", R45, ref_rep["head_R"])
        return out
    if kind == "contact_shift_8cm":
        # Shift both wrists +8 cm forward along Z away from face (breaks hand-face PoA while keeping 2D, palm, fingers, bimanual, face, head!)
        out = {k: v.copy() for k, v in ref_rep.items()}
        out["contact"] = ref_rep["contact"].copy()
        out["contact"][:, 0] += 0.08
        out["contact"][:, 1] += 0.08
        return out
    if kind == "mouth_occ_spike":
        # Add 18 mm mouth jaw spike ONLY on real occluded mouth frames (occ_m > 0.25) -> tests occlusion-aware face metric!
        out = {k: v.copy() for k, v in ref_rep.items()}
        occ = ref_rep["occ_m"] > 0.25
        if not occ.any():
            # If clip has no natural mouth occlusion, mark 15% of frames as occluded so control is always active
            occ = np.zeros(T, bool)
            occ[T // 3 : T // 3 + max(2, T // 7)] = True
            out["occ_m"] = np.where(occ, 0.90, ref_rep["occ_m"])
        out["mouth"] = ref_rep["mouth"].copy()
        out["mouth"][occ, 0] += 18.0
        out["mouth"][occ, 1] += 18.0
        return out
    raise KeyError(kind)


def shared_holistic_cost(a, b, units):
    """Single shared frame-pair cost matrix combining manual (arms, palm, fingers, bimanual, contact) & NMF (mouth, head)."""
    ea = (a["ew"] - a["ew"].mean(0)).reshape(len(a["ew"]), -1)
    eb = (b["ew"] - b["ew"].mean(0)).reshape(len(b["ew"]), -1)
    c_arm = np.linalg.norm(ea[:, None] - eb[None], axis=-1) / np.sqrt(4)

    na = np.stack([a["lf"][:, :, 2], a["rf"][:, :, 2]], 1)
    nb = np.stack([b["lf"][:, :, 2], b["rf"][:, :, 2]], 1)
    c_palm = np.degrees(np.arccos(np.clip((na[:, None] * nb[None]).sum(-1), -1.0, 1.0))).mean(-1)

    fa = np.concatenate([a["ltips"], a["rtips"]], 1)
    fb = np.concatenate([b["ltips"], b["rtips"]], 1)
    c_fing = np.linalg.norm(fa[:, None] - fb[None], axis=-1).mean(-1)

    c_bim = np.linalg.norm(a["biman"][:, None] - b["biman"][None], axis=-1)

    # Contact PoA error (weighted toward near-contact moments of reference `b`!)
    w_near = np.exp(-b["contact"] / 0.22)  # [Tb, 3]
    w_near = w_near / np.maximum(w_near.sum(-1, keepdims=True), 1e-6)
    c_cont = (np.abs(a["contact"][:, None, :] - b["contact"][None, :, :]) * w_near[None, :, :]).sum(-1)

    # 3D Mouthing dynamics (inner aperture + outer + centered width in mm; center ONLY on unoccluded frames!)
    def _mouth_feat(x):
        u = x["occ_m"] < 0.25
        m1 = x["mouth"][u, 1].mean() if u.sum() >= 2 else x["mouth"][:, 1].mean()
        m2 = x["mouth"][u, 2].mean() if u.sum() >= 2 else x["mouth"][:, 2].mean()
        return np.stack([x["mouth"][:, 0], x["mouth"][:, 1] - m1, x["mouth"][:, 2] - m2], 1)

    ma = _mouth_feat(a)
    mb = _mouth_feat(b)
    c_mouth = np.linalg.norm(ma[:, None] - mb[None], axis=-1) / np.sqrt(3.0)

    # 3D Head orientation geodesic angle (deg)
    tr = np.einsum("tik,sjk,ij->ts", a["head_R"], b["head_R"], np.eye(3))
    c_head = np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))

    # Shared alignment path uses manual + head (robust even when mouth is occluded!)
    tot = (
        c_arm / units["arm"] + c_palm / units["palm"] + c_fing / units["fing"]
        + c_bim / units["bim"] + 0.5 * c_cont / units["cont"] + 0.4 * c_head / units["head"]
    )
    return tot, dict(arm=c_arm, palm=c_palm, fing=c_fing, bim=c_bim, cont=c_cont, mouth=c_mouth, head=c_head)


def score_holistic_pair(pred, ref, units, taus, stride=2):
    one_b = (np.ones((len(pred["arms_neck"]), 12), np.float32), np.ones((len(ref["arms_neck"]), 12), np.float32))
    one_h = (np.ones((len(pred["lh"]), 21), np.float32), np.ones((len(ref["lh"]), 21), np.float32))
    leg_body = stride * dtw(pred["arms_neck"].reshape(len(pred["arms_neck"]), -1).astype(np.float32),
                            ref["arms_neck"].reshape(len(ref["arms_neck"]), -1).astype(np.float32), *one_b, 3, False)
    pa_l, _ = _dc(procrustes_pairwise_hand(pred["lh"], ref["lh"]))
    pa_r, _ = _dc(procrustes_pairwise_hand(pred["rh"], ref["rh"]))
    leg_hpa = stride * 0.5 * (pa_l + pa_r)

    tot, parts = shared_holistic_cost(pred, ref, units)
    pi, ti = dtw_path(tot)
    len_pen = max(len(pred["ew"]), len(ref["ew"])) / max(min(len(pred["ew"]), len(ref["ew"])), 1)
    cov_len = 1.0 / len_pen

    # Occlusion-masked mouth evaluation: weight each aligned pair by unoccluded mouth visibility of reference & pred
    occ_ref = np.maximum(ref["occ_m"][ti], pred["occ_m"][pi])
    unocc = occ_ref < 0.25
    m_vals_all = parts["mouth"][pi, ti]
    m_vals_vis = m_vals_all[unocc] if unocc.sum() >= 3 else m_vals_all

    # Contact PoA error specifically on frames where ref has near-contact (< 22 cm)
    near_ref = (ref["contact"][ti] < 0.22).any(axis=-1)
    c_vals = parts["cont"][pi, ti][near_ref] if near_ref.any() else parts["cont"][pi, ti]

    # M5 dynamics
    w_sd = lambda x: float(np.sqrt(((x["wrists"] - x["wrists"].mean(0)) ** 2).sum(-1).mean()))
    m_sd = lambda x: float(x["mouth"][:, 0].std())
    m5_amp = w_sd(pred) / max(w_sd(ref), 1e-4)
    m5_msp = m_sd(pred) / max(m_sd(ref), 0.3)

    seen_both = ref["seen"][ti].all(1)
    return dict(
        leg_body=leg_body, leg_hpa=leg_hpa,
        m2_arm=100.0 * float(parts["arm"][pi, ti].mean()) * len_pen,
        m2_palm=float(parts["palm"][pi, ti].mean()) * len_pen,
        m2_fing=100.0 * float(parts["fing"][pi, ti].mean()) * len_pen,
        m2_bim=100.0 * float(parts["bim"][pi, ti].mean()) * len_pen,
        m2_cont=100.0 * float(c_vals.mean()) * len_pen,
        m2_mouth_vis=float(m_vals_vis.mean()) * len_pen,
        m2_mouth_raw=float(m_vals_all.mean()) * len_pen,
        m2_head=float(parts["head"][pi, ti].mean()) * len_pen,
        m3_arm=100.0 * float((parts["arm"][pi, ti] <= taus["arm"]).mean()) * cov_len,
        m3_palm=100.0 * float((parts["palm"][pi, ti] <= taus["palm"]).mean()) * cov_len,
        m3_fing=100.0 * float((parts["fing"][pi, ti][seen_both] <= taus["fing"]).mean() if seen_both.any() else 0.0) * cov_len,
        m3_bim=100.0 * float((parts["bim"][pi, ti] <= taus["bim"]).mean()) * cov_len,
        m3_cont=100.0 * float((c_vals <= taus["cont"]).mean()) * cov_len,
        m3_mouth=100.0 * float((m_vals_vis <= taus["mouth"]).mean()) * cov_len,
        m3_head=100.0 * float((parts["head"][pi, ti] <= taus["head"]).mean()) * cov_len,
        m5_dur=len(pred["ew"]) / max(len(ref["ew"]), 1),
        m5_amp=m5_amp,
        m5_msp=m5_msp,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-pairs", type=int, default=60)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--pose-dir", default="", help="Optional built pose folder under outputs/pseudo_gt/poses/<pose_dir>/csl/val")
    args = p.parse_args()

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFace(device="cpu")
    face_cache = OUT / "observations/csl/val/face_v3"
    pose_dir = OUT / "poses" / args.pose_dir / "csl/val" if args.pose_dir else None

    P_all = pairs(500, seed=0, split="val")
    P = []
    for pair in P_all:
        ok = True
        for r in pair:
            if pose_dir is not None:
                ok &= (pose_dir / f"{r['name']}.pkl").exists()
            else:
                ok &= (face_cache / f"{r['name']}.npz").exists()
        if ok:
            P.append(pair)
        if len(P) >= args.n_pairs:
            break
    print(f"Loaded {len(P)} holistic CSL-Daily cross-signer pairs (stride={args.stride}, source={args.pose_dir or 'SOKE+face_v3'})")

    def _load(r):
        if pose_dir is not None:
            d = pickle.load(open(pose_dir / f"{r['name']}.pkl", "rb"))
            return extract_holistic_rep(fk, fm, d, face_override=None, stride=args.stride)
        d = pickle.load(open(D / "CSL-Daily/poses_video_level" / f"{r['name']}.pkl", "rb"))
        fz = np.load(face_cache / f"{r['name']}.npz")
        return extract_holistic_rep(fk, fm, d, face_override={k: fz[k] for k in fz.files}, stride=args.stride)

    A = [_load(p_[0]) for p_ in P]
    B = [_load(p_[1]) for p_ in P]

    # Calibrate units, EER taus, AND train_mean STRICTLY on FIRST half (A[:half]); evaluate ONLY on HELD-OUT second half!
    half = len(P) // 2
    train_mean = {}
    for k in A[0]:
        if k in ("seen", "occ_m"):
            continue
        cat = np.concatenate([x[k] for x in A[:half]], 0)  # P0.5 fix: zero leakage from held-out eval half!
        if k in ("lf", "rf", "head_R"):
            u, _, vt = np.linalg.svd(cat.mean(0))
            train_mean[k] = (u * np.array([1.0, 1.0, np.linalg.det(u @ vt)])) @ vt
        else:
            train_mean[k] = cat.mean(0)
    keys = ("arm", "palm", "fing", "bim", "cont", "mouth", "head")
    same_v, diff_v = {k: [] for k in keys}, {k: [] for k in keys}
    tmp_u = dict(arm=0.10, palm=45.0, fing=0.05, bim=0.15, cont=0.10, mouth=4.0, head=15.0)
    for i in range(half):
        j = (i + 1) % half
        ts, ps = shared_holistic_cost(B[i], A[i], tmp_u)
        pis, tis = dtw_path(ts)
        td, pd = shared_holistic_cost(B[j], A[i], tmp_u)
        pid, tid = dtw_path(td)
        for k in keys:
            same_v[k].append(ps[k][pis, tis])
            diff_v[k].append(pd[k][pid, tid])

    units = {k: float(np.concatenate(diff_v[k]).mean()) for k in keys}
    taus = {}
    for k in keys:
        sv, dv = np.concatenate(same_v[k]), np.concatenate(diff_v[k])
        grid = np.linspace(np.percentile(sv, 10), np.percentile(dv, 90), 80)
        taus[k] = float(min(grid, key=lambda g: abs((sv <= g).mean() - (dv > g).mean())))

    print(
        f"Calibrated EER taus (held-out n={len(P)-half}): arm={taus['arm']*100:.1f}cm, palm={taus['palm']:.1f}deg, "
        f"fing={taus['fing']*100:.1f}cm, bim={taus['bim']*100:.1f}cm, cont={taus['cont']*100:.1f}cm, "
        f"mouth={taus['mouth']:.2f}mm, head={taus['head']:.1f}deg"
    )

    lens_B = np.array([len(x["ew"]) for x in B])
    eval_idx = list(range(half, len(P)))
    controls = [
        "reference", "second_signer", "benign_tempo_p12", "benign_tempo_m12", "benign_yaw_8deg",
        "frozen_train_mean", "frozen_clip_mean",
        "wrong_sentence", "amp_25pct", "lowpass_1.5hz", "trunc_70pct",
        "desync_rhand_0.3s", "palm_flip_90deg",
        "frozen_face", "wrong_mouthing", "frozen_head", "head_yaw_45deg",
        "contact_shift_8cm", "mouth_occ_spike",
    ]
    print("\n" + "=" * 156)
    print(
        f"{'Control (19 tests incl. 3 benign neg, n=' + str(len(eval_idx)) + ')':34s} | {'LegB':>4s} {'H-PA':>4s} | {'M1AUC':>5s} | "
        f"{'Arm':>4s} {'Plm':>4s} {'Fng':>4s} {'Cnt':>4s} {'MthV':>4s} {'MthR':>4s} {'Hed':>4s} | "
        f"{'A3%':>3s} {'P3%':>3s} {'F3%':>3s} {'C3%':>3s} {'M3%':>3s} {'H3%':>3s} | {'Dur':>4s} {'Amp':>4s} {'Msp':>4s}"
    )
    print("-" * 156)

    for ctrl in controls:
        rows, m1_wins = [], []
        for i in eval_idx:
            cand = sorted([j for j in range(len(P)) if j != i], key=lambda j: abs(lens_B[j] - len(A[i]["ew"])))
            pred = make_holistic_control(A[i], ctrl, train_mean=train_mean, other_rep=B[cand[0]], second_rep=B[i])
            rows.append(score_holistic_pair(pred, A[i], units, taus, stride=args.stride))
            t_own, _ = shared_holistic_cost(pred, A[i], units)
            po, qo = dtw_path(t_own)
            d_own = float(t_own[po, qo].mean())
            dist_c = sorted([k for k in range(len(P)) if k != i], key=lambda k: abs(len(A[k]["ew"]) - len(A[i]["ew"])))[:8]
            wins = 0.0
            for k in dist_c:
                tk, _ = shared_holistic_cost(pred, A[k], units)
                pk, qk = dtw_path(tk)
                dk = float(tk[pk, qk].mean())
                wins += 1.0 if d_own < dk else (0.5 if d_own == dk else 0.0)
            m1_wins.append(100.0 * wins / 8.0)

        avg = lambda key: float(np.mean([r[key] for r in rows]))
        print(
            f"{ctrl:34s} | {avg('leg_body'):4.1f} {avg('leg_hpa'):4.2f} | {np.mean(m1_wins):5.1f} | "
            f"{avg('m2_arm'):4.1f} {avg('m2_palm'):4.1f} {avg('m2_fing'):4.2f} {avg('m2_cont'):4.1f} {avg('m2_mouth_vis'):4.1f} {avg('m2_mouth_raw'):4.1f} {avg('m2_head'):4.1f} | "
            f"{avg('m3_arm'):3.0f} {avg('m3_palm'):3.0f} {avg('m3_fing'):3.0f} {avg('m3_cont'):3.0f} {avg('m3_mouth'):3.0f} {avg('m3_head'):3.0f} | "
            f"{avg('m5_dur'):4.2f} {avg('m5_amp'):4.2f} {avg('m5_msp'):4.2f}"
        )


if __name__ == "__main__":
    main()
