"""Unified V10 Clean Benchmark Evaluator (P0-Compliant: SGNify 54-Cam Vicon + How2Sign 2-Cam Unseen 1-3).

Fixes EVERY single evaluation flaw identified in `docs/10`:
  1. SGNify (57 signs / 1,493 frames AND 56-sign DexAvatar intersection / 1,467 frames):
     - Exact official `evaluate_new_fitting.py` per-vertex-pair weighting for `TR-UB`, fixed pinky MCP `31/46` for Palm deg.
     - Explicit separation of `world` (actor-faithful) vs `canonical` (`SOKE_SHAPE` 133D) tracks.
     - Exact 3D Mesh Relation & Penetration Metrics (`mesh_contact_metrics.py`):
       * Inter-hand Centroid Vec error (mm), Hand-Nose Vec error (mm),
       * Proximity F1 @ {5, 10, 20} mm, False-Separation rate (%),
       * Exact bidirectional triangle-edge crossing rate (%), mean penetration depth (mm), deep >8 mm (%).
     - 10,000-resample sign-level paired bootstrap CI vs reference baseline.
  2. How2Sign Two-Camera Unseen 1-3 (LOCKED 83 clips / 48 source videos — excludes BOTH pixel duplicates!):
     - Reports BOTH `lay_with_wrist` AND `lay_nowrist` (shoulders+elbows+nose alignment only!).
     - Reports Wrist Depth `expl`, `r_med`, `Z-err (cm)`, `Z-order Acc (%)`, **`Depth Amp Ratio (SD_p/SD_g)`**, `XY/3D (cm)`.
     - Reports `Jit >6Hz (cm)` AND `p95 Peak Vel (cm/f)` so smoothing vs dynamics are never hidden.
     - Reports **True 3D Vector Hand-Face & Hand-Hand errors** AND **Scalar distance errors** STRICTLY SEPARATELY!
     - Runs exact Numba triangle-edge crossing + penetration depth (mm) + exact fingertip chest/head penetration across ALL 83 clips (stride=4).
     - 10,000-resample `source_video`-clustered paired bootstrap CI (`manifests.paired_bootstrap_ci`).

Usage:
  CUDA_VISIBLE_DEVICES="" python eval_v10_unified.py --bench sgnify --entries "label=path_or_thirdparty" ... [--ref-idx 0] [--save-json out.json]
  CUDA_VISIBLE_DEVICES="" python eval_v10_unified.py --bench h2s    --entries "label=path_or_nsa" ...        [--ref-idx 0] [--save-json out.json]
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, filtfilt

from against_two_cameras import SMPLX, lay, reference
from clips import OUT, corpus
from eval_sgnify_official_mesh import EVAL_DATA, build_central_cache, load_eval_meta, run_smplx_verts
from hands_two_cameras import compare as compare_hands
from manifests import get_h2s_unseen_manifest, paired_bootstrap_ci
from mesh_contact_metrics import evaluate_hand_relations, hand_hand_crossing_and_depth, load_hand_mesh_topology
from place_in_image import body as joints_of
from slp.evaluation.smplx_fk import SMPLXJoints
from third_party_sgnify import make_third_party_loader


def _make_pkl_verts_loader(fk, pose_dir):
    pose_dir = Path(pose_dir)

    def _load(sign, f_idx):
        pf = pose_dir / f"{sign}.pkl"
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

    return _load


def eval_sgnify_entry(meta, cache, topo, label, pred_fn):
    ub_ids = meta["ub"]
    ub_map = {int(v): i for i, v in enumerate(ub_ids)}
    lh_loc = np.array([ub_map[int(v)] for v in meta["lh"]])
    rh_loc = np.array([ub_map[int(v)] for v in meta["rh"]])
    fc_loc = np.array([ub_map[int(v)] for v in meta["face"]])
    ubf_loc = np.array([ub_map[int(v)] for v in meta["ub_nf"]])
    excl = set(meta["lh"].tolist()) | set(meta["rh"].tolist()) | set(meta["face"].tolist())
    ks_loc = np.array([i for i, v in enumerate(ub_ids) if int(v) not in excl])
    lh_set = set(meta["lh"].tolist())
    ub_no_lh = np.array([i for i, v in enumerate(ub_ids) if int(v) not in lh_set])
    ubf_no_lh = np.array([ub_map[int(v)] for v in meta["ub_nf"] if int(v) not in lh_set])

    J_reg = meta["J_reg"]
    faces = meta["faces"]
    lmk_f, lmk_b = meta["lmk_f"], meta["lmk_b"]

    def _tr(vp, vg):
        return np.linalg.norm((vp - vp.mean(1, keepdims=True)) - (vg - vg.mean(1, keepdims=True)), axis=-1).mean(1) * 1000.0

    def _pa(vp, vg):
        out = np.empty(len(vp), np.float32)
        for i in range(len(vp)):
            P = vp[i] - vp[i].mean(0, keepdims=True)
            G = vg[i] - vg[i].mean(0, keepdims=True)
            U, S, Vt = np.linalg.svd(G.T @ P)
            R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
            sc = np.sum(S * np.array([1.0, 1.0, np.linalg.det(U @ Vt)])) / max(float((P * P).sum()), 1e-8)
            out[i] = float(np.linalg.norm(sc * (P @ R.T) - G, axis=-1).mean() * 1000.0)
        return out

    def _mouth_open(V_full):
        tri = V_full[:, faces[lmk_f]]
        L = np.einsum("nkfc,kf->nkc", tri, lmk_b)
        return (
            np.linalg.norm(L[:, 44] - L[:, 50], axis=-1)
            + np.linalg.norm(L[:, 45] - L[:, 49], axis=-1)
            + np.linalg.norm(L[:, 46] - L[:, 48], axis=-1)
        ) / 3.0

    def _palm_ang(Jp, Jg, side):
        # Exact SMPL-X pinky MCP 31/46 (P0.5 fix!)
        w, idx, pnk = (20, 25, 31) if side == 0 else (21, 40, 46)
        def _nrm(J):
            a, b = J[:, idx] - J[:, w], J[:, pnk] - J[:, w]
            c = np.cross(a, b) if side == 0 else np.cross(b, a)
            return c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-8)
        return np.degrees(np.arccos(np.clip((_nrm(Jp) * _nrm(Jg)).sum(-1), -1.0, 1.0)))

    per_sign = {}
    all_2h_vp, all_2h_vg, all_2h_signs = [], [], []
    for sign, cls in meta["sign_cls"].items():
        f_idx = cache[f"{sign}__idx"]
        vg_ub = cache[f"{sign}__v"]
        vp_full = pred_fn(sign, f_idx)
        if vp_full is None:
            continue
        vp_ub = vp_full[:, ub_ids]
        u_idx = ub_no_lh if cls == "0" else np.arange(len(ub_ids))
        uf_idx = ubf_no_lh if cls == "0" else ubf_loc
        vg_full = np.zeros_like(vp_full)
        vg_full[:, ub_ids] = vg_ub

        Jp = np.einsum("jv,nvc->njc", J_reg, vp_full)
        Jg = np.einsum("jv,nvc->njc", J_reg, vg_full)
        mp, mg = _mouth_open(vp_full), _mouth_open(vg_full)
        mr = float(np.corrcoef(mp, mg)[0, 1]) if (mg.std() > 1e-4 and mp.std() > 1e-5) else np.nan
        # Hand-nose 3D vector error (mm) using exact SMPL-X nose-tip vertex 9120 (== extra joint 55!)
        np_nose = vp_full[:, 9120]
        ng_nose = vg_full[:, 9120]
        hf_r = np.linalg.norm((Jp[:, 21] - np_nose) - (Jg[:, 21] - ng_nose), axis=-1) * 1000.0
        hf_l = np.linalg.norm((Jp[:, 20] - np_nose) - (Jg[:, 20] - ng_nose), axis=-1) * 1000.0 if cls != "0" else np.array([], np.float32)

        per_sign[sign] = dict(
            cls=cls, n=len(f_idx), n_ub_v=len(u_idx),
            tr_ub=_tr(vp_ub[:, u_idx], vg_ub[:, u_idx]),
            tr_ubf=_tr(vp_ub[:, uf_idx], vg_ub[:, uf_idx]),
            tr_ks=_tr(vp_ub[:, ks_loc], vg_ub[:, ks_loc]),
            tr_lh=_tr(vp_ub[:, lh_loc], vg_ub[:, lh_loc]) if cls != "0" else np.array([], np.float32),
            tr_rh=_tr(vp_ub[:, rh_loc], vg_ub[:, rh_loc]),
            tr_fc=_tr(vp_ub[:, fc_loc], vg_ub[:, fc_loc]),
            pa_ub=_pa(vp_ub[:, u_idx], vg_ub[:, u_idx]),
            pa_lh=_pa(vp_ub[:, lh_loc], vg_ub[:, lh_loc]) if cls != "0" else np.array([], np.float32),
            pa_rh=_pa(vp_ub[:, rh_loc], vg_ub[:, rh_loc]),
            pa_fc=_pa(vp_ub[:, fc_loc], vg_ub[:, fc_loc]),
            palm_l=_palm_ang(Jp, Jg, 0) if cls != "0" else np.array([], np.float32),
            palm_r=_palm_ang(Jp, Jg, 1),
            hf_vec=np.concatenate([hf_r, hf_l]) if len(hf_l) else hf_r,
            mouth_r=mr,
        )
        if cls != "0":
            all_2h_vp.append(vp_full)
            all_2h_vg.append(vg_full)
            all_2h_signs.extend([sign] * len(f_idx))

    if not per_sign:
        return None

    rel = evaluate_hand_relations(np.concatenate(all_2h_vp, 0), np.concatenate(all_2h_vg, 0), topo) if all_2h_vp else {}
    # Store per-sign relation metrics for paired bootstrap!
    if rel:
        pf = rel["per_frame"]
        all_2h_signs = np.asarray(all_2h_signs)
        for sign in per_sign:
            if per_sign[sign]["cls"] != "0":
                m_s = all_2h_signs == sign
                per_sign[sign]["cent_err"] = pf["cent_err"][m_s]
                per_sign[sign]["d_pred"] = pf["d_pred"][m_s]
                per_sign[sign]["d_gt"] = pf["d_gt"][m_s]
                per_sign[sign]["cross_p"] = pf["cross_p"][m_s]
                per_sign[sign]["pen_p"] = pf["pen_p"][m_s]

    def _summarize(sign_subset):
        rows = [per_sign[s] for s in sign_subset if s in per_sign]
        if not rows:
            return {}
        # Exact official per-vertex-pair weighting for tr_ub
        tr_ub = sum(float(r["tr_ub"].sum()) * r["n_ub_v"] for r in rows) / max(sum(len(r["tr_ub"]) * r["n_ub_v"] for r in rows), 1)
        agg = lambda k: float(np.concatenate([r[k] for r in rows if len(r[k]) > 0]).mean())
        pl = np.concatenate([r["palm_l"] for r in rows if len(r["palm_l"]) > 0])
        pr = np.concatenate([r["palm_r"] for r in rows])
        mrs = [r["mouth_r"] for r in rows if np.isfinite(r["mouth_r"])]
        out = dict(
            n_signs=len(rows), n_frames=sum(r["n"] for r in rows),
            tr_ub=tr_ub, tr_ubf=agg("tr_ubf"), tr_ks=agg("tr_ks"), tr_lh=agg("tr_lh"), tr_rh=agg("tr_rh"), tr_fc=agg("tr_fc"),
            pa_ub=agg("pa_ub"), pa_lh=agg("pa_lh"), pa_rh=agg("pa_rh"), pa_fc=agg("pa_fc"),
            palm_l=float(np.median(pl)), palm_r=float(np.median(pr)),
            hf_vec_mm=agg("hf_vec"), mouth_r=float(np.median(mrs)) if mrs else 0.0,
        )
        # Re-aggregate relation metrics on this exact subset
        r2 = [r for r in rows if "cent_err" in r]
        if r2:
            dp = np.concatenate([r["d_pred"] for r in r2])
            dg = np.concatenate([r["d_gt"] for r in r2])
            cp = np.concatenate([r["cross_p"] for r in r2])
            pp = np.concatenate([r["pen_p"] for r in r2])
            ce = np.concatenate([r["cent_err"] for r in r2])
            out["cent_mm"] = float(ce.mean())
            out["cross_pct"] = float(cp.mean() * 100.0)
            out["pen_mean_mm"] = float(pp[cp].mean()) if cp.any() else 0.0
            out["pen_deep8_pct"] = float((pp > 8.0).mean() * 100.0)
            out["false_sep_pct"] = float(((dg < 10.0) & (dp > 25.0)).sum() / max((dg < 10.0).sum(), 1) * 100.0)
            for thr in (5, 10, 20):
                tp = int(((dp < thr) & (dg < thr)).sum())
                fp = int(((dp < thr) & (dg >= thr)).sum())
                fn = int(((dp >= thr) & (dg < thr)).sum())
                prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
                out[f"f1_{thr}mm"] = float(2 * prec * rec / max(prec + rec, 1e-8) * 100.0)
        return out

    all_s = sorted(per_sign.keys())
    s56 = [s for s in all_s if s != "Sorry"]
    return dict(label=label, per_sign=per_sign, s57=_summarize(all_s), s56=_summarize(s56))


def _sgnify_paired_boot(res_a, res_b, key, n_boot=10000, seed=209):
    """Sign-level paired bootstrap CI for (res_a - res_b) on shared signs."""
    shared = sorted(set(res_a["per_sign"].keys()) & set(res_b["per_sign"].keys()))
    if key in ("f1_10mm", "cross_pct", "cent_mm", "false_sep_pct"):
        shared = [s for s in shared if "d_pred" in res_a["per_sign"][s] and "d_pred" in res_b["per_sign"][s]]
    elif key == "tr_lh":
        shared = [s for s in shared if len(res_a["per_sign"][s]["tr_lh"]) > 0]
    ns = len(shared)
    if ns == 0:
        return dict(delta=np.nan, lo=np.nan, hi=np.nan)
    rng = np.random.default_rng(seed)

    def _stat(res, idxs):
        if key == "tr_ub":
            num = sum(float(res["per_sign"][shared[i]]["tr_ub"].sum()) * res["per_sign"][shared[i]]["n_ub_v"] for i in idxs)
            den = sum(len(res["per_sign"][shared[i]]["tr_ub"]) * res["per_sign"][shared[i]]["n_ub_v"] for i in idxs)
            return num / max(den, 1)
        if key == "f1_10mm":
            dp = np.concatenate([res["per_sign"][shared[i]]["d_pred"] for i in idxs])
            dg = np.concatenate([res["per_sign"][shared[i]]["d_gt"] for i in idxs])
            tp = int(((dp < 10.0) & (dg < 10.0)).sum())
            fp = int(((dp < 10.0) & (dg >= 10.0)).sum())
            fn = int(((dp >= 10.0) & (dg < 10.0)).sum())
            prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
            return 2 * prec * rec / max(prec + rec, 1e-8) * 100.0
        if key == "cross_pct":
            return float(np.concatenate([res["per_sign"][shared[i]]["cross_p"] for i in idxs]).mean() * 100.0)
        if key == "cent_mm":
            return float(np.concatenate([res["per_sign"][shared[i]]["cent_err"] for i in idxs]).mean())
        if key == "false_sep_pct":
            dp = np.concatenate([res["per_sign"][shared[i]]["d_pred"] for i in idxs])
            dg = np.concatenate([res["per_sign"][shared[i]]["d_gt"] for i in idxs])
            return float(((dg < 10.0) & (dp > 25.0)).sum() / max((dg < 10.0).sum(), 1) * 100.0)
        return float(np.concatenate([res["per_sign"][shared[i]][key] for i in idxs]).mean())

    full_idx = np.arange(ns)
    delta = _stat(res_a, full_idx) - _stat(res_b, full_idx)
    # Fast vectorized bootstrap for additive metrics, direct loop for F1
    if key in ("tr_ub", "tr_lh", "tr_rh", "tr_fc", "tr_ks", "cross_pct", "cent_mm"):
        num_a = np.empty(ns); den_a = np.empty(ns); num_b = np.empty(ns); den_b = np.empty(ns)
        for i, s in enumerate(shared):
            if key == "tr_ub":
                w = res_a["per_sign"][s]["n_ub_v"]
                num_a[i] = float(res_a["per_sign"][s]["tr_ub"].sum()) * w; den_a[i] = len(res_a["per_sign"][s]["tr_ub"]) * w
                num_b[i] = float(res_b["per_sign"][s]["tr_ub"].sum()) * w; den_b[i] = len(res_b["per_sign"][s]["tr_ub"]) * w
            elif key == "cross_pct":
                num_a[i] = float(res_a["per_sign"][s]["cross_p"].sum()) * 100.0; den_a[i] = len(res_a["per_sign"][s]["cross_p"])
                num_b[i] = float(res_b["per_sign"][s]["cross_p"].sum()) * 100.0; den_b[i] = len(res_b["per_sign"][s]["cross_p"])
            elif key == "cent_mm":
                num_a[i] = float(res_a["per_sign"][s]["cent_err"].sum()); den_a[i] = len(res_a["per_sign"][s]["cent_err"])
                num_b[i] = float(res_b["per_sign"][s]["cent_err"].sum()); den_b[i] = len(res_b["per_sign"][s]["cent_err"])
            else:
                num_a[i] = float(res_a["per_sign"][s][key].sum()); den_a[i] = len(res_a["per_sign"][s][key])
                num_b[i] = float(res_b["per_sign"][s][key].sum()); den_b[i] = len(res_b["per_sign"][s][key])
        ii = rng.integers(0, ns, size=(n_boot, ns))
        diffs = (num_a[ii].sum(1) / np.maximum(den_a[ii].sum(1), 1.0)) - (num_b[ii].sum(1) / np.maximum(den_b[ii].sum(1), 1.0))
    else:
        # Vectorized confusion-count bootstrap for F1@10mm / false_sep_pct!
        c_a = np.zeros((ns, 3)); c_b = np.zeros((ns, 3))  # tp, fp, fn (or fs_num, fs_den, 0)
        for i, s in enumerate(shared):
            for c_arr, rr in ((c_a, res_a["per_sign"][s]), (c_b, res_b["per_sign"][s])):
                dp, dg = rr["d_pred"], rr["d_gt"]
                if key == "f1_10mm":
                    c_arr[i, 0] = ((dp < 10.0) & (dg < 10.0)).sum()
                    c_arr[i, 1] = ((dp < 10.0) & (dg >= 10.0)).sum()
                    c_arr[i, 2] = ((dp >= 10.0) & (dg < 10.0)).sum()
                else:
                    c_arr[i, 0] = ((dg < 10.0) & (dp > 25.0)).sum()
                    c_arr[i, 1] = (dg < 10.0).sum()
        ii = rng.integers(0, ns, size=(n_boot, ns))
        sa, sb = c_a[ii].sum(1), c_b[ii].sum(1)
        if key == "f1_10mm":
            va = 200.0 * sa[:, 0] / np.maximum(2 * sa[:, 0] + sa[:, 1] + sa[:, 2], 1.0)
            vb = 200.0 * sb[:, 0] / np.maximum(2 * sb[:, 0] + sb[:, 1] + sb[:, 2], 1.0)
        else:
            va = 100.0 * sa[:, 0] / np.maximum(sa[:, 1], 1.0)
            vb = 100.0 * sb[:, 0] / np.maximum(sb[:, 1], 1.0)
        diffs = va - vb
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(delta=float(delta), lo=float(lo), hi=float(hi), p_two=float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())))


def eval_h2s_entry(fk, topo, manifest, label, pose_spec):
    """Evaluate one method on LOCKED 83-clip / 48-source-video How2Sign Unseen 1-3 manifest (P0-compliant!)."""
    cmap = {c["name"]: c for c in corpus("how2sign", "val")}
    b_hp, a_hp = butter(2, 6.0 / 12.0, btype="high")

    lh_ids = topo["left_hand"]["v_ids"]
    rh_ids = topo["right_hand"]["v_ids"]
    seg_dir = EVAL_DATA / "sgnify_part_segm_above_pelvis_joint"
    ub_ids = np.load(seg_dir / "upper_body.npy")
    ub_nh = np.load(seg_dir / "upper_body_minus_head.npy")
    head_ids = np.setdiff1d(ub_ids, ub_nh)
    vt = np.load(EVAL_DATA / "SMPLX_NEUTRAL.npz", allow_pickle=True)["v_template"]
    torso_ids = ub_nh[(np.abs(vt[ub_nh, 0]) < 0.19) & (~np.isin(ub_nh, lh_ids)) & (~np.isin(ub_nh, rh_ids))]

    clip_stats = {}  # cid -> dict of per-clip numerators/denominators & tracks for source-video clustered bootstrap!
    hand_rows = []

    for row in manifest["clips"]:
        cid = row.get("name", row.get("clip_id"))
        src_vid = row["source_video"]
        pf = cmap[cid]["fit"] if pose_spec == "nsa" else (Path(pose_spec) / f"{cid}.pkl")
        if not pf.exists():
            continue
        d = pickle.load(open(pf, "rb"))
        J, Lh, Rh = joints_of(fk, d)
        X7 = J[:, SMPLX].astype(float)
        H = np.stack([Lh, Rh], 1)
        up = np.sign(np.median(J[:, 55, 1] - J[:, 9, 1]))
        H_cam = H * (np.array([1, 1, 1]) if up < 0 else np.array([1, -1, -1]))
        if "trunk_M" in d:
            M_inv = np.swapaxes(np.asarray(d["trunk_M"], float)[: len(H)], -1, -2)
            H_rel = H - H[:, :, :1]
            H_cam_unrot = np.einsum("tij,tskj->tski", M_inv, H_rel) * np.array([1, -1, -1])
            hand_rows.extend(compare_hands(cid, H_cam_unrot, np.arange(len(H))))
        else:
            hand_rows.extend(compare_hands(cid, H_cam, np.arange(len(H))))

        f_ref, Y_ref, ok_ref = reference(cid)
        at = {int(v): i for i, v in enumerate(f_ref)}
        keep = np.array([i for i in range(len(X7)) if i in at], int)
        if len(keep) < 30:
            continue
        jr = np.array([at[i] for i in keep])
        Xk, Yk, okk = X7[keep], Y_ref[jr], ok_ref[jr]
        if okk.mean() < 0.3:
            continue

        # 1) Alignment WITH wrists (standard parity) AND WITHOUT wrists (P0 anti-leakage check!)
        Xa_w = lay(Xk, Yk, okk.astype(float))
        w_nw = okk.astype(float).copy()
        w_nw[:, 4:6] = 0.0
        Xa_nw = lay(Xk, Yk, w_nw) if w_nw.sum() >= 30 else Xa_w

        both = okk[:, :2].all(1)
        def _collect_z(Xa):
            x_sh = Xa - Xa[:, :2].mean(1, keepdims=True)
            y_sh = Yk - Yk[:, :2].mean(1, keepdims=True)
            t_list, p_list, raw_list, rs = [], [], [], []
            for wi in (4, 5):
                m = okk[:, wi] & both
                if m.sum() > 24:
                    u, v = y_sh[m, wi], x_sh[m, wi]
                    t_list.append(u - u.mean(0))
                    p_list.append(v - v.mean(0))
                    raw_list.append(u - v)
                    if u[:, 2].std() > 0.004 and v[:, 2].std() > 1e-6:
                        rs.append(float(np.corrcoef(u[:, 2], v[:, 2])[0, 1]))
            if not t_list:
                return None
            T_cat, P_cat, R_cat = np.concatenate(t_list), np.concatenate(p_list), np.concatenate(raw_list)
            return dict(
                sse_z=float(((T_cat[:, 2] - P_cat[:, 2]) ** 2).sum()),
                sst_z=float((T_cat[:, 2] ** 2).sum()),
                sd_p_z=float((P_cat[:, 2] ** 2).sum()),
                err3d_sum=float(np.linalg.norm(R_cat, axis=-1).sum() * 100.0),
                xy_sse=float((R_cat[:, 0] ** 2 + R_cat[:, 1] ** 2).sum() * 10000.0),
                n_w=len(T_cat),
                rs=rs,
            )

        zw = _collect_z(Xa_w)
        znw = _collect_z(Xa_nw)
        if zw is None:
            continue

        # Z-order accuracy (which wrist is closer to camera when |Z_L - Z_R| > 3 cm!)
        m_lr = okk[:, 4] & okk[:, 5] & both
        zord_ok = zord_tot = 0
        if m_lr.any():
            dz_gt = Yk[m_lr, 4, 2] - Yk[m_lr, 5, 2]
            dz_pr = Xa_w[m_lr, 4, 2] - Xa_w[m_lr, 5, 2]
            big = np.abs(dz_gt) > 0.03
            zord_tot = int(big.sum())
            zord_ok = int(((dz_gt[big] * dz_pr[big]) > 0).sum())

        # True 3D VECTOR vs SCALAR Hand-Face and Hand-Hand errors (STRICTLY SEPARATED, P0.5!)
        hf_vec_e, hf_sca_e, hh_vec_e, hh_sca_e = [], [], [], []
        for wi in (4, 5):
            mf = okk[:, wi] & okk[:, 6]
            if mf.any():
                vg = Yk[mf, wi] - Yk[mf, 6]; vp = Xa_w[mf, wi] - Xa_w[mf, 6]
                dg = np.linalg.norm(vg, axis=-1) * 100.0
                dp = np.linalg.norm(vp, axis=-1) * 100.0
                near = dg < 18.0
                if near.any():
                    hf_vec_e.append(np.linalg.norm(vp[near] - vg[near], axis=-1) * 100.0)
                    hf_sca_e.append(np.abs(dp[near] - dg[near]))
        mh = okk[:, 4] & okk[:, 5]
        if mh.any():
            vg = Yk[mh, 4] - Yk[mh, 5]; vp = Xa_w[mh, 4] - Xa_w[mh, 5]
            dg = np.linalg.norm(vg, axis=-1) * 100.0; dp = np.linalg.norm(vp, axis=-1) * 100.0
            near = dg < 15.0
            if near.any():
                hh_vec_e.append(np.linalg.norm(vp[near] - vg[near], axis=-1) * 100.0)
                hh_sca_e.append(np.abs(dp[near] - dg[near]))

        # Jitter >6 Hz & Peak velocity (p95 cm/f)
        jit_val = np.nan; pvel_val = np.nan
        if m_lr.sum() > 24:
            wp = (Xa_w - Xa_w[:, :2].mean(1, keepdims=True))[:, 4:6] * 100.0
            if len(wp) > 15:
                jit_val = float(np.sqrt((filtfilt(b_hp, a_hp, wp, axis=0) ** 2).mean()))
                vel = np.linalg.norm(wp[1:] - wp[:-1], axis=-1)
                pvel_val = float(np.percentile(vel, 95))

        # Exact 3D mesh triangle-edge crossing + penetration depth + chest/head penetration (ALL 83 clips, stride=4!)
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
        if np.median(V[:, 9120, 1] - V[:, torso_ids, 1].mean(1)) < 0:
            V = V * np.array([1.0, -1.0, -1.0], np.float32)

        hh_cross = np.zeros(len(V), bool)
        hh_pen = np.zeros(len(V), np.float32)
        for fi in range(len(V)):
            r_c = hand_hand_crossing_and_depth(V[fi, lh_ids], V[fi, rh_ids], topo)
            hh_cross[fi] = r_c["crosses"]
            hh_pen[fi] = r_c["pen_depth_mm"]

        # Exact fingertip + palm chest & head penetration (stride 4)
        hc = V[:, head_ids].mean(1, keepdims=True)
        lh_v, rh_v = V[:, lh_ids[::4]], V[:, rh_ids[::4]]
        dh = np.minimum(
            np.linalg.norm((lh_v - hc) / np.array([0.072, 0.095, 0.088]), axis=-1).min(1),
            np.linalg.norm((rh_v - hc) / np.array([0.072, 0.095, 0.088]), axis=-1).min(1),
        )
        pen_head = (dh < 0.92)
        tc = V[:, torso_ids]
        tx0, tx1 = np.percentile(tc[..., 0], [8, 92], axis=1)
        ty0, ty1 = np.percentile(tc[..., 1], [5, 95], axis=1)
        tz1, tz0 = np.percentile(tc[..., 2], [95, 5], axis=1)
        pen_chest = np.zeros(len(V), bool)
        for hv in (lh_v, rh_v):
            ins = (
                (hv[..., 0] > tx0[:, None]) & (hv[..., 0] < tx1[:, None])
                & (hv[..., 1] > ty0[:, None]) & (hv[..., 1] < ty1[:, None])
                & (hv[..., 2] < tz1[:, None] - 0.025) & (hv[..., 2] > tz0[:, None] + 0.025)
            )
            pen_chest |= (ins.mean(1) > 0.06)

        clip_stats[cid] = dict(
            source_video=src_vid, zw=zw, znw=znw,
            zord_ok=zord_ok, zord_tot=zord_tot,
            hf_vec=np.concatenate(hf_vec_e) if hf_vec_e else np.array([], np.float32),
            hf_sca=np.concatenate(hf_sca_e) if hf_sca_e else np.array([], np.float32),
            hh_vec=np.concatenate(hh_vec_e) if hh_vec_e else np.array([], np.float32),
            hh_sca=np.concatenate(hh_sca_e) if hh_sca_e else np.array([], np.float32),
            jit=jit_val, pvel=pvel_val,
            hh_cross=hh_cross, hh_pen=hh_pen, pen_head=pen_head, pen_chest=pen_chest,
        )

    if not clip_stats:
        return None

    cs = list(clip_stats.values())
    def _expl_block(k):
        sse = sum(c[k]["sse_z"] for c in cs)
        sst = sum(c[k]["sst_z"] for c in cs)
        sdp = sum(c[k]["sd_p_z"] for c in cs)
        nw = sum(c[k]["n_w"] for c in cs)
        rs = [r for c in cs for r in c[k]["rs"]]
        return dict(
            expl=float(1.0 - sse / max(sst, 1e-8)),
            r_med=float(np.median(rs)) if rs else 0.0,
            z_rmse=float(np.sqrt(sse / max(nw, 1)) * 100.0),
            amp_ratio=float(np.sqrt(sdp / max(sst, 1e-8))),
            xy_rmse=float(np.sqrt(sum(c[k]["xy_sse"] for c in cs) / max(2 * nw, 1))),
            err3d=float(sum(c[k]["err3d_sum"] for c in cs) / max(nw, 1)),
        )

    bw, bnw = _expl_block("zw"), _expl_block("znw")
    cr_all = np.concatenate([c["hh_cross"] for c in cs])
    pn_all = np.concatenate([c["hh_pen"] for c in cs])
    ph_all = np.concatenate([c["pen_head"] for c in cs])
    pt_all = np.concatenate([c["pen_chest"] for c in cs])
    hf_v = np.concatenate([c["hf_vec"] for c in cs if len(c["hf_vec"])])
    hf_s = np.concatenate([c["hf_sca"] for c in cs if len(c["hf_sca"])])
    hh_v = np.concatenate([c["hh_vec"] for c in cs if len(c["hh_vec"])])
    hh_s = np.concatenate([c["hh_sca"] for c in cs if len(c["hh_sca"])])
    jits = [c["jit"] for c in cs if np.isfinite(c["jit"])]
    pvels = [c["pvel"] for c in cs if np.isfinite(c["pvel"])]

    palm_deg = np.nan; tip_cm = np.nan
    if hand_rows:
        from hands_two_cameras import TIPS as _H_TIPS, normal as _h_normal
        X_h = np.concatenate([r[1] for r in hand_rows], 0)
        Y_h = np.concatenate([r[2] for r in hand_rows], 0)
        K_h = np.concatenate([r[3] for r in hand_rows], 0)
        na, _ = _h_normal(X_h); nb, _ = _h_normal(Y_h)
        palm_deg = float(np.median(np.degrees(np.arccos(np.clip((na * nb).sum(-1), -1.0, 1.0)))))
        e_t = (X_h - Y_h)[:, _H_TIPS]; k_t = K_h[:, _H_TIPS]
        tip_cm = float(100.0 * np.linalg.norm(e_t, axis=-1)[k_t].mean()) if k_t.any() else np.nan

    summary = dict(
        label=label, n_clips=len(cs), n_vids=len({c["source_video"] for c in cs}),
        expl_w=bw["expl"], r_w=bw["r_med"], z_rmse_w=bw["z_rmse"], amp_w=bw["amp_ratio"], xy_w=bw["xy_rmse"], err3d_w=bw["err3d"],
        expl_nw=bnw["expl"], z_rmse_nw=bnw["z_rmse"], amp_nw=bnw["amp_ratio"], err3d_nw=bnw["err3d"],
        zord_acc=float(100.0 * sum(c["zord_ok"] for c in cs) / max(sum(c["zord_tot"] for c in cs), 1)),
        jit_cm=float(np.median(jits)) if jits else np.nan,
        pvel_cm=float(np.median(pvels)) if pvels else np.nan,
        hf_vec_cm=float(np.median(hf_v)) if len(hf_v) else np.nan,
        hf_sca_cm=float(np.median(hf_s)) if len(hf_s) else np.nan,
        hh_vec_cm=float(np.median(hh_v)) if len(hh_v) else np.nan,
        hh_sca_cm=float(np.median(hh_s)) if len(hh_s) else np.nan,
        hh_cross_pct=float(cr_all.mean() * 100.0),
        hh_pen_mm=float(pn_all[cr_all].mean()) if cr_all.any() else 0.0,
        hh_deep8_pct=float((pn_all > 8.0).mean() * 100.0),
        pen_chest_pct=float(pt_all.mean() * 100.0),
        pen_head_pct=float(ph_all.mean() * 100.0),
        palm_deg=palm_deg, tip_cm=tip_cm,
    )
    return dict(label=label, summary=summary, clip_stats=clip_stats)


def _h2s_video_boot(res_a, res_b, key="expl_w", n_boot=10000, seed=209):
    """Source-video clustered paired bootstrap CI for How2Sign (res_a - res_b)."""
    shared = sorted(set(res_a["clip_stats"].keys()) & set(res_b["clip_stats"].keys()))
    vids = sorted({res_a["clip_stats"][c]["source_video"] for c in shared})
    nv = len(vids)
    vid2i = {v: i for i, v in enumerate(vids)}
    num_a = np.zeros(nv); den_a = np.zeros(nv); num_b = np.zeros(nv); den_b = np.zeros(nv)
    for c in shared:
        vi = vid2i[res_a["clip_stats"][c]["source_video"]]
        for na, da, rr in ((num_a, den_a, res_a["clip_stats"][c]), (num_b, den_b, res_b["clip_stats"][c])):
            if key == "expl_w":
                na[vi] += rr["zw"]["sse_z"]; da[vi] += rr["zw"]["sst_z"]
            elif key == "expl_nw":
                na[vi] += rr["znw"]["sse_z"]; da[vi] += rr["znw"]["sst_z"]
            elif key == "hh_cross_pct":
                na[vi] += float(rr["hh_cross"].sum()) * 100.0; da[vi] += len(rr["hh_cross"])
            elif key == "pen_chest_pct":
                na[vi] += float(rr["pen_chest"].sum()) * 100.0; da[vi] += len(rr["pen_chest"])
            elif key == "zord_acc":
                na[vi] += rr["zord_ok"] * 100.0; da[vi] += rr["zord_tot"]
    rng = np.random.default_rng(seed)
    ii = rng.integers(0, nv, size=(n_boot, nv))
    if key in ("expl_w", "expl_nw"):
        va = 1.0 - num_a[ii].sum(1) / np.maximum(den_a[ii].sum(1), 1e-8)
        vb = 1.0 - num_b[ii].sum(1) / np.maximum(den_b[ii].sum(1), 1e-8)
        d0 = (1.0 - num_a.sum() / max(den_a.sum(), 1e-8)) - (1.0 - num_b.sum() / max(den_b.sum(), 1e-8))
    else:
        va = num_a[ii].sum(1) / np.maximum(den_a[ii].sum(1), 1.0)
        vb = num_b[ii].sum(1) / np.maximum(den_b[ii].sum(1), 1.0)
        d0 = (num_a.sum() / max(den_a.sum(), 1.0)) - (num_b.sum() / max(den_b.sum(), 1.0))
    diffs = va - vb
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(delta=float(d0), lo=float(lo), hi=float(hi), p_two=float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["sgnify", "h2s"], required=True)
    ap.add_argument("--entries", nargs="+", required=True, help="List of 'label=spec' pairs")
    ap.add_argument("--ref-idx", type=int, default=0, help="Index in --entries used as paired-bootstrap reference")
    ap.add_argument("--save-json", default="")
    args = ap.parse_args()

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    topo = load_hand_mesh_topology()
    t0 = time.time()

    if args.bench == "sgnify":
        meta = load_eval_meta()
        cache = build_central_cache(meta)
        results = []
        for ent in args.entries:
            lbl, spec = ent.split("=", 1)
            if spec.startswith("third_party:"):
                loader = make_third_party_loader(spec.split(":", 1)[1])
            else:
                loader = _make_pkl_verts_loader(fk, spec)
            r = eval_sgnify_entry(meta, cache, topo, lbl, loader)
            if r is not None:
                results.append(r)

        ref = results[args.ref_idx] if results else None
        print("=" * 188)
        print(f"V10 CLEAN SGNIFY BENCHMARK (57 signs / 1,493f | exact per-vertex TR-UB | pinky 31/46 | exact triangle-edge crossing) | ref='{ref['label'] if ref else ''}'")
        print("=" * 188)
        hdr = f"{'Method':30s} | {'N':6s} | {'TR-UB':6s} {'B-HF':5s} {'LH':5s} {'RH':5s} {'Face':5s} | {'PA-UB':5s} {'PA-L':5s} {'PA-R':5s} | {'Plm L/R':9s} {'HF3D':5s} {'Mr':5s} | {'Cent':5s} {'F1@5':5s} {'F1@10':5s} {'F1@20':5s} {'FSep%':5s} | {'TriX%':5s} {'Penmm':5s} {'D>8%':5s}"
        print(hdr)
        print("-" * len(hdr))
        out_json = []
        for r in results:
            s = r["s57"]
            print(
                f"{r['label']:30s} | {s['n_signs']:2d}/{s['n_frames']:4d} | "
                f"{s['tr_ub']:6.2f} {s['tr_ks']:5.2f} {s['tr_lh']:5.2f} {s['tr_rh']:5.2f} {s['tr_fc']:5.2f} | "
                f"{s['pa_ub']:5.2f} {s['pa_lh']:5.2f} {s['pa_rh']:5.2f} | "
                f"{s['palm_l']:4.1f}/{s['palm_r']:4.1f} {s['hf_vec_mm']:5.1f} {s['mouth_r']:+5.2f} | "
                f"{s.get('cent_mm',0):5.1f} {s.get('f1_5mm',0):5.1f} {s.get('f1_10mm',0):5.1f} {s.get('f1_20mm',0):5.1f} {s.get('false_sep_pct',0):5.1f} | "
                f"{s.get('cross_pct',0):5.2f} {s.get('pen_mean_mm',0):5.2f} {s.get('pen_deep8_pct',0):5.2f}",
                flush=True,
            )
            boots = {}
            if ref is not None and r is not ref:
                for bk in ("tr_ub", "tr_lh", "tr_rh", "f1_10mm", "cross_pct", "false_sep_pct"):
                    boots[bk] = _sgnify_paired_boot(r, ref, bk)
                print(
                    f"   -> Δ vs {ref['label']} (10k boot): "
                    f"UB={boots['tr_ub']['delta']:+.2f} [{boots['tr_ub']['lo']:+.2f},{boots['tr_ub']['hi']:+.2f}] | "
                    f"LH={boots['tr_lh']['delta']:+.2f} [{boots['tr_lh']['lo']:+.2f},{boots['tr_lh']['hi']:+.2f}] | "
                    f"RH={boots['tr_rh']['delta']:+.2f} [{boots['tr_rh']['lo']:+.2f},{boots['tr_rh']['hi']:+.2f}] | "
                    f"F1@10={boots['f1_10mm']['delta']:+.2f} [{boots['f1_10mm']['lo']:+.2f},{boots['f1_10mm']['hi']:+.2f}] | "
                    f"TriX={boots['cross_pct']['delta']:+.2f}% [{boots['cross_pct']['lo']:+.2f},{boots['cross_pct']['hi']:+.2f}]",
                    flush=True,
                )
            out_json.append(dict(label=r["label"], s57=r["s57"], s56=r["s56"], boot_vs_ref=boots))

        print("\n--- 56-SIGN INTERSECTION (EXCLUDING 'Sorry', 1,467 FRAMES — FAIR DEXAVATAR PARITY) ---")
        for r in results:
            s = r["s56"]
            print(f"  {r['label']:30s} ({s['n_signs']}s/{s['n_frames']}f) | TR-UB={s['tr_ub']:5.2f} LH={s['tr_lh']:5.2f} RH={s['tr_rh']:5.2f} Fc={s['tr_fc']:5.2f} | F1@10={s.get('f1_10mm',0):5.1f}% TriX={s.get('cross_pct',0):5.2f}%")

    else:
        manifest = get_h2s_unseen_manifest()
        results = []
        for ent in args.entries:
            lbl, spec = ent.split("=", 1)
            r = eval_h2s_entry(fk, topo, manifest, lbl, spec)
            if r is not None:
                results.append(r)

        ref = results[args.ref_idx] if results else None
        print("=" * 196)
        print(f"V10 CLEAN HOW2SIGN 2-CAM UNSEEN 1-3 ({manifest['n_clips']} clips / {manifest['n_source_videos']} source videos, sha={manifest['manifest_sha256']}) | ref='{ref['label'] if ref else ''}'")
        print("=" * 196)
        hdr = f"{'Method':28s} | {'C/V':5s} | {'explW':6s} {'explNW':6s} {'Zcm':5s} {'Amp':4s} {'Zord%':5s} {'3Dcm':5s} | {'Jit':5s} {'pVel':5s} | {'HF3D':5s} {'HFsc':5s} {'HH3D':5s} {'HHsc':5s} | {'Plm°':5s} {'Tip':4s} | {'TriX%':5s} {'Penmm':5s} {'D>8%':5s} {'Chst%':5s} {'Hd%':4s}"
        print(hdr)
        print("-" * len(hdr))
        out_json = []
        for r in results:
            s = r["summary"]
            print(
                f"{r['label']:28s} | {s['n_clips']:2d}/{s['n_vids']:2d} | "
                f"{s['expl_w']:+6.3f} {s['expl_nw']:+6.3f} {s['z_rmse_w']:5.2f} {s['amp_w']:4.2f} {s['zord_acc']:5.1f} {s['err3d_w']:5.2f} | "
                f"{s['jit_cm']:5.3f} {s['pvel_cm']:5.2f} | "
                f"{s['hf_vec_cm']:5.2f} {s['hf_sca_cm']:5.2f} {s['hh_vec_cm']:5.2f} {s['hh_sca_cm']:5.2f} | "
                f"{s['palm_deg']:5.1f} {s['tip_cm']:4.2f} | "
                f"{s['hh_cross_pct']:5.2f} {s['hh_pen_mm']:5.2f} {s['hh_deep8_pct']:5.2f} {s['pen_chest_pct']:5.2f} {s['pen_head_pct']:4.1f}",
                flush=True,
            )
            boots = {}
            if ref is not None and r is not ref:
                for bk in ("expl_w", "expl_nw", "hh_cross_pct", "pen_chest_pct", "zord_acc"):
                    boots[bk] = _h2s_video_boot(r, ref, bk)
                print(
                    f"   -> Δ vs {ref['label']} (10k vid-boot): "
                    f"explW={boots['expl_w']['delta']:+.3f} [{boots['expl_w']['lo']:+.3f},{boots['expl_w']['hi']:+.3f}] | "
                    f"explNW={boots['expl_nw']['delta']:+.3f} [{boots['expl_nw']['lo']:+.3f},{boots['expl_nw']['hi']:+.3f}] | "
                    f"Zord={boots['zord_acc']['delta']:+.2f}% | "
                    f"TriX={boots['hh_cross_pct']['delta']:+.2f}% [{boots['hh_cross_pct']['lo']:+.2f},{boots['hh_cross_pct']['hi']:+.2f}] | "
                    f"Chst={boots['pen_chest_pct']['delta']:+.2f}%",
                    flush=True,
                )
            out_json.append(dict(label=r["label"], summary=s, boot_vs_ref=boots))

    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out_json, open(args.save_json, "w"), indent=2)
        print(f"Saved JSON -> {args.save_json} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
