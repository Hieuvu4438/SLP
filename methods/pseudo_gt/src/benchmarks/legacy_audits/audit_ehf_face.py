"""Official EHF (Expressive Hands and Faces, 100 3D scans) 3D Face Benchmark for fit_face.py. (CPU)

Evaluates our 144-vertex SMPL-X 51-landmark face solver directly on EHF's 100 expert-curated 3D SMPL-X scan
alignments (`*_align.ply`) using EHF's provided 2D OpenPose landmarks (`*_2Djnt.json`), reporting:
  - PA-V2V Face (mm, standard 1,609 SMPL-X face vertices; published refs: SMPLify-X 5.2, OSX 4.8, PIXIE 4.6 mm)
  - PA-V2V Mouth/Jaw region (mm)
  - 3D Inner-Mouth Aperture MAE (mm) and Pearson r across all 100 expressive scans
  - Neutral-face baseline (jaw=0, expr=0) vs Ours (`fit_face.py`, with & without NMF relative loss)
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from eval_sgnify_official_mesh import EVAL_DATA, load_eval_meta, pa_v2v, run_smplx_verts  # noqa: E402
from fit_face import FastSMPLXFace, fit_face_clip  # noqa: E402
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints  # noqa: E402

EHF_DIR = Path("/home/haipd/DexAvatar/data/EHF/EHF")


def load_ply_verts(path):
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if line.strip() == b"end_header":
                break
        data = np.frombuffer(f.read(10475 * 3 * 4), dtype="<f4").reshape(10475, 3)
    return data.copy()


def main():
    torch.set_num_threads(8)
    meta = load_eval_meta()
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFace(device="cpu")
    face_ids = meta["face"]
    # Mouth-area face vertices (lower face around lips/jaw: y < nose_tip_y - 0.025 in template)
    v_tmpl = np.load(EVAL_DATA / "SMPLX_NEUTRAL.npz", allow_pickle=True)["v_template"]
    lmk_tri = meta["faces"][meta["lmk_f"]]
    lmk_b = meta["lmk_b"]
    mouth_v = face_ids[v_tmpl[face_ids, 1] < v_tmpl[9120, 1] - 0.025]

    gt_list, neutral_jaw, neutral_expr = [], [], []
    fit_jaw, fit_expr, fit_head = [], [], []
    t0 = time.time()
    valid_ids = []

    for i in range(1, 101):
        ply_p = EHF_DIR / f"{i:02d}_align.ply"
        jnt_p = EHF_DIR / f"{i:02d}_2Djnt.json"
        if not ply_p.exists() or not jnt_p.exists():
            continue
        j = json.load(open(jnt_p))
        if not j.get("people"):
            continue
        p0 = j["people"][0]
        f70 = np.asarray(p0["face_keypoints_2d"], dtype=np.float32).reshape(-1, 3)
        if len(f70) < 68 or f70[17:68, 2].mean() < 0.15:
            continue
        # Convert OpenPose conf [0, 1] -> RTMW-like scale [0, 6] expected by fit_face_clip
        f51_xy = f70[17:68, :2][None]  # [1, 51, 2]
        f51_c = (f70[17:68, 2] * 6.0)[None]  # [1, 51]
        # Build 133-pt dummy array to include hand occlusion gating if OpenPose hands present!
        pts133 = np.zeros((1, 133, 2), np.float32)
        cnf133 = np.zeros((1, 133), np.float32)
        pts133[0, 40:91] = f51_xy[0]
        cnf133[0, 40:91] = f51_c[0]
        for key, sl in (("hand_left_keypoints_2d", slice(91, 112)), ("hand_right_keypoints_2d", slice(112, 133))):
            if key in p0 and len(p0[key]) == 63:
                h21 = np.asarray(p0[key], np.float32).reshape(21, 3)
                pts133[0, sl] = h21[:, :2]
                cnf133[0, sl] = h21[:, 2] * 6.0

        res = fit_face_clip(fm, pts133, cnf133, body3d=None, trunk_M=None, fps=25.0, use_occ_gate=True)
        gt_list.append(load_ply_verts(ply_p))
        fit_jaw.append(res["jaw_pose"][0])
        fit_expr.append(res["expr"][0])
        fit_head.append(res["head_cam_rv"][0])
        valid_ids.append(i)

    N = len(gt_list)
    gt_v = np.stack(gt_list)  # [N, 10475, 3]
    z3 = np.zeros((N, 3), np.float32)
    z63 = np.zeros((N, 63), np.float32)
    z45 = np.zeros((N, 45), np.float32)
    z10 = np.zeros((N, 10), np.float32)
    betas = np.repeat(np.float32([SOKE_SHAPE]), N, 0)

    v_neut = run_smplx_verts(fk, z3, z63, z45, z45, z3, z10, betas)
    v_fit = run_smplx_verts(fk, z3, z63, z45, z45, np.stack(fit_jaw), np.stack(fit_expr), betas)

    def _mouth_open(V):
        l45 = np.einsum("nkc,k->nc", V[:, lmk_tri[45]], lmk_b[45])
        l49 = np.einsum("nkc,k->nc", V[:, lmk_tri[49]], lmk_b[49])
        return np.linalg.norm(l45 - l49, axis=-1) * 1000.0

    m_gt = _mouth_open(gt_v)
    print(f"EHF 100-Scan 3D Face Benchmark (evaluated n={N}/100 scans in {time.time()-t0:.1f}s on CPU):")
    print(f"  GT 3D inner-mouth aperture stats: mean={m_gt.mean():.2f}mm, sd={m_gt.std():.2f}mm, max={m_gt.max():.2f}mm")
    for name, vp in (("Neutral SMPL-X (jaw=0, expr=0)", v_neut), ("Ours fit_face.py (51-lmk, CPU)", v_fit)):
        pa_f = pa_v2v(vp[:, face_ids], gt_v[:, face_ids]).mean() * 1000.0
        pa_m = pa_v2v(vp[:, mouth_v], gt_v[:, mouth_v]).mean() * 1000.0
        mp = _mouth_open(vp)
        mae = float(np.abs(mp - m_gt).mean())
        r = float(np.corrcoef(mp, m_gt)[0, 1]) if mp.std() > 1e-4 else 0.0
        print(f"  {name:34s} | PA-V2V Face={pa_f:5.2f} mm | PA-V2V Mouth/Jaw={pa_m:5.2f} mm | 3D Mouth MAE={mae:5.2f} mm | r={r:+.3f}")


if __name__ == "__main__":
    main()
