"""Unified Fairplay Master Benchmark Suite (Vòng 7 — Tables 1 & 2 across 13+ Systems).

Runs strictly apples-to-apples, single-protocol evaluations across:
  - Table 1 (SGNify 54-Cam Vicon, 1,493 central frames, 13 systems):
      Official disk exports (`PIXIE`, `FrankMocap`, `PyMAF-X`, `OSX-L`, `DexAvatar` 1,467f) +
      Faithful reproductions (`SMPLer-X`, `BLANC Eq.11-12`, `M3T/LaCRoS Eq.0.C`, `KEEPSIGN Eq.12-14+SG`) +
      Ours (`ours_v2`, `ours_v3`, `signgeofit_v5_canon`, `signgeofit_v5_world`),
      reporting BOTH Official SGNify TR-V2V/PA-V2V/Palm/Mouth-r AND KEEPSIGN Body(no H/F) + 2,000-resample sign bootstrap SE!
  - Table 2 (How2Sign 2-Cam Unseen 1-3, 84 clips / 127 tracks + 4,099 hand frames + True 3D Contact + True Mesh Penetration):
      `NSA/SOKE (official)`, `SMPLer-X`, `BLANC (fair Eq.11-12)`, `M3T/LaCRoS`, `KEEPSIGN (fair Eq.12-14+SG)`,
      `ours_v2`, `ours_v3`, `ours_v4`, `signgeofit_v5`.

Usage:
  CUDA_VISIBLE_DEVICES="" python audit_v7_master_benchmark.py [--table 1|2|all]
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import pickle
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from against_two_cameras import SMPLX, lay, names as h2s_names, reference
from audit_v6_full_benchmark import eval_h2s_all_papers
from clips import OUT
from eval_sgnify_official_mesh import build_central_cache, load_eval_meta, run_smplx_verts
from slp.data.sign_smplx import feats133
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints
from third_party_sgnify import eval_with_bootstrap, make_third_party_loader


def _pred_pkl_dir(fk, pose_dir):
    def _fn(sign, f_idx):
        p = OUT / "poses" / pose_dir / "sgnify/val" / f"{sign}.pkl"
        if not p.exists():
            return None
        d = pickle.load(open(p, "rb"))
        fi = np.clip(f_idx, 0, len(d["smplx_body_pose"]) - 1)
        N = len(fi)
        betas = np.asarray(d["smplx_shape"][fi, :10], np.float32) if "smplx_shape" in d else np.repeat(np.float32([SOKE_SHAPE[:10]]), N, 0)
        return run_smplx_verts(
            fk,
            np.asarray(d["smplx_root_pose"][fi], np.float32),
            np.asarray(d["smplx_body_pose"][fi], np.float32).reshape(N, 63),
            np.asarray(d["smplx_lhand_pose"][fi], np.float32).reshape(N, 45),
            np.asarray(d["smplx_rhand_pose"][fi], np.float32).reshape(N, 45),
            np.asarray(d.get("smplx_jaw_pose", np.zeros((N, 3)))[fi], np.float32).reshape(N, 3),
            np.asarray(d.get("smplx_expr", np.zeros((N, 10)))[fi, :10], np.float32).reshape(N, 10),
            betas,
        )
    return _fn


def run_table1_sgnify(fk):
    print("=" * 165)
    print("TABLE 1 (UNIFIED FAIRPLAY SGNIFY 54-CAM VICON MESH BENCHMARK — 13 SYSTEMS, 1,493 CENTRAL FRAMES, 2,000-RESAMPLE BOOTSTRAP SE)")
    print("  Columns: TR-V2V(mm) [UB=official upper body, B-HF=KEEPSIGN body minus hands/face, LH, RH, Fc=Face] | PA-V2V | Palm L/R (>45%) | 3D Mouth r")
    print("=" * 165)
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    # 1. Official third-party disk exports (5 published systems!)
    for name, lbl in (
        ("pixie", "PIXIE (official)"),
        ("frankmocap", "FrankMocap (official)"),
        ("pymafx", "PyMAF-X (official)"),
        ("osx", "OSX-L (official)"),
        ("dexavatar", "DexAvatar WACV26 (official*)"),
    ):
        eval_with_bootstrap(meta, cache, lbl, make_third_party_loader(name))
    # 2. Faithful competing paper reproductions (4 systems)
    for folder, lbl in (
        ("smplerx", "SMPLer-X-H32 (repro)"),
        ("blanc_repro", "BLANC Eq.11-12 (repro)"),
        ("m3t_repro", "M3T/LaCRoS Eq.0C (repro)"),
        ("keepsign_repro", "KEEPSIGN Eq.12-14+SG (repro)"),
    ):
        eval_with_bootstrap(meta, cache, lbl, _pred_pkl_dir(fk, folder))
    # 3. Our progression & final SignGeoFit v5 (4 variants)
    for folder, lbl in (
        ("ours_v2_sgn", "Ours v2 (canonical, soft)"),
        ("ours_v3_k3", "Ours v3 (canonical, ST)"),
        ("signgeofit_v5_canon", "SignGeoFit v5 (canonical)"),
        ("signgeofit_v5_world", "SignGeoFit v5 (world)"),
    ):
        eval_with_bootstrap(meta, cache, lbl, _pred_pkl_dir(fk, folder))


def run_table2_how2sign(fk):
    pose_dirs = ["smplerx", "blanc_repro", "m3t_repro", "keepsign_repro", "ours_v2", "ours_v3", "ours_v4", "signgeofit_v5"]
    eval_h2s_all_papers(pose_dirs)
    # Append TRUE 3D Hand-to-Face vector accuracy (`||(wrist-nose)_pred - (wrist-nose)_GT||` on <25cm near-face frames)
    print("\n--- TRUE 3D HAND-TO-FACE VECTOR ACCURACY (How2Sign 2-Cam GT, near-face < 25cm frames) ---")
    CAM = np.array([1.0, -1.0, -1.0], np.float32)
    c_list = h2s_names()[:84]
    for label, folder in [("NSA/SOKE (official)", None)] + [(d, d) for d in pose_dirs]:
        errs = []
        for c in c_list:
            nm = c["name"]
            p = c["fit"] if folder is None else (OUT / "poses" / folder / "how2sign/val" / f"{nm}.pkl")
            if not p.exists():
                continue
            d = pickle.load(open(p, "rb"))
            J, _, _ = (x.numpy() for x in fk(feats133(d), normalised=False))
            X7 = J[:, SMPLX]
            f_ref, Y_ref, ok_ref = reference(nm)
            vt = [i for i, t in enumerate(f_ref) if t < len(X7)]
            if len(vt) < 10:
                continue
            Yb = Y_ref[vt] * CAM; ok = ok_ref[vt].astype(bool)
            Xa = lay(X7[f_ref[vt]].astype(float), Yb.astype(float), ok.astype(float))
            for wi in (4, 5):
                dg = np.linalg.norm(Yb[:, wi] - Yb[:, 6], axis=-1)
                mf = (dg < 0.25) & ok[:, wi] & ok[:, 6]
                if mf.any():
                    errs.append(np.linalg.norm((Xa[mf, wi] - Xa[mf, 6]) - (Yb[mf, wi] - Yb[mf, 6]), axis=-1) * 100.0)
        if errs:
            a = np.concatenate(errs)
            print(f"  {label:24s} | True 3D Hand-Face Vector Error = {a.mean():.2f} cm (median {np.median(a):.2f} cm, n={len(a)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", choices=["1", "2", "all"], default="all")
    args = ap.parse_args()
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    if args.table in ("1", "all"):
        run_table1_sgnify(fk)
    if args.table in ("2", "all"):
        run_table2_how2sign(fk)


if __name__ == "__main__":
    main()
