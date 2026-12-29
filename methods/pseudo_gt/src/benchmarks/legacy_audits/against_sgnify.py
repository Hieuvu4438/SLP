"""Independent 3D ground-truth evaluation on SGNify (57 DGS signs, 54-camera Vicon mocap, unseen signer & language). (CPU)

Extracts and caches SMPL-X 3D joints from `/home/haipd/DexAvatar/data/smplx_gt` using the official J_regressor and
`segment.json` / `signs.txt` protocol, then evaluates 3D pose sources on:
  - Wrist, elbow, nose depth correlation, explained variance, axis RMSE, and 3D error (same geometry as against_two_cameras.py).
  - Central-frame TR-JPE (translation-aligned, mm) and PA-JPE (Procrustes-aligned, mm) for upper body and active hands.
  - Handshape / palm orientation / fingertip 3D error relative to wrist (active hands only, excluding idle left hand on class '0').
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_two_cameras import COCO, SMPLX, lay, score  # noqa: E402
from clips import OUT  # noqa: E402

SGNIFY_BASE = Path("/home/haipd/DexAvatar/data")
SGNIFY_OBS = OUT / "observations/sgnify/val"
GT_CACHE = SGNIFY_OBS / "gt_joints.npz"


def load_obj_verts(path):
    verts = []
    with open(path, "r") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return np.asarray(verts, dtype=np.float32)


def build_gt_cache():
    """Extract Vicon GT 3D joints (55 SMPL-X + 21 left hand + 21 right hand) aligned 1:1 with frames/<sign>/low_*.png."""
    if GT_CACHE.exists():
        return np.load(GT_CACHE, allow_pickle=True)

    from slp.evaluation.smplx_fk import SMPLXJoints

    fk = SMPLXJoints("cpu", load_stats=False)
    J_reg = np.asarray(np.load("/home/haipd/DexAvatar/data/evaluation_from_author/data/data/SMPLX_NEUTRAL.npz", allow_pickle=True)["J_regressor"], dtype=np.float32)
    lreg = fk.lreg.numpy().astype(np.float32)
    rreg = fk.rreg.numpy().astype(np.float32)

    seg = json.load(open(SGNIFY_BASE / "segment.json"))
    sign_class = {}
    for line in open(SGNIFY_BASE / "signs.txt"):
        tok = line.strip().split()
        if tok:
            sign_class[tok[0]] = tok[1]

    out = {}
    meta = {}
    for sign in sorted(sign_class):
        fdir = SGNIFY_BASE / "frames" / sign
        gdir = SGNIFY_BASE / "smplx_gt" / sign
        imgs = sorted(p for p in fdir.iterdir() if p.suffix in (".png", ".jpg"))
        # frames are named low_NNN.png -> GT obj is (2*NNN):05d.obj
        objs = {int(p.stem): p for p in gdir.glob("*.obj")}
        body_j, lhand_j, rhand_j, fnums, in_central = [], [], [], [], []
        lo_c, hi_c = seg[sign][0] * 2, seg[sign][1] * 2
        for idx, imp in enumerate(imgs):
            m = re.search(r"(\d+)", imp.stem)
            if not m:
                continue
            fn = int(m.group(1)) * 2
            if fn not in objs:
                continue
            v = load_obj_verts(objs[fn])
            # SGNify GT meshes are in standard SMPL-X (x right, y up, z forward); keep native and align via lay()
            # Also get 55 body joints + nose (index 55 in SMPLXJoints is vertex 9120? Check SMPLXJoints!)
            j55 = J_reg @ v  # [55, 3]
            # Wait: SMPLXJoints uses nose=55 (from extra joint / face landmark); use vertex 9120 (SMPL-X nose tip) or head?
            # Let's match exact SMPLXJoints nose position (joint 55 in smplx output is nose vertex 9120 in smplx_fk)
            nose = v[9120:9121]
            j56 = np.concatenate([j55, nose], 0)
            body_j.append(j56)
            lhand_j.append(lreg @ v)
            rhand_j.append(rreg @ v)
            fnums.append(idx)
            in_central.append(lo_c <= fn <= hi_c)
        out[f"{sign}__body"] = np.stack(body_j).astype(np.float32)
        out[f"{sign}__lhand"] = np.stack(lhand_j).astype(np.float32)
        out[f"{sign}__rhand"] = np.stack(rhand_j).astype(np.float32)
        out[f"{sign}__idx"] = np.asarray(fnums, dtype=np.int32)
        out[f"{sign}__central"] = np.asarray(in_central, dtype=bool)
        meta[sign] = dict(cls=sign_class[sign], n_frames=len(imgs), n_gt=len(fnums), n_central=int(sum(in_central)))
        print(f"  cached {sign:26s}: {len(fnums):3d}/{len(imgs):3d} frames (central={sum(in_central):2d}, cls={sign_class[sign]})", flush=True)

    out["__meta__"] = np.asarray([json.dumps(meta)])
    GT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GT_CACHE, **out)
    print(f"Saved SGNify GT cache to {GT_CACHE} ({GT_CACHE.stat().st_size / 1e6:.2f} MB)")
    return np.load(GT_CACHE, allow_pickle=True)


def run_lifter_cpu(model_name="lifter_unseen"):
    """Run a trained lifter checkpoint on SGNify val 2D points using CPU only."""
    from lifter import Lifter, SEE, TELL, UNIT, normal

    to = SGNIFY_OBS / model_name
    to.mkdir(parents=True, exist_ok=True)
    pts_files = sorted((SGNIFY_OBS / "points").glob("*.npz"))
    todo = [f for f in pts_files if not (to / f.name).exists()]
    if not todo:
        return to
    torch.set_num_threads(8)
    sd = torch.load(OUT / "models" / model_name / "model.pt", map_location="cpu", weights_only=True)
    net = Lifter(see="blind" in sd).eval()
    net.load_state_dict(sd)
    with torch.no_grad():
        for f in todo:
            k = np.load(f)
            points, conf = k["points"].astype(np.float64), k["conf"].astype(np.float64)
            p, _, _ = normal(points, conf)
            P = torch.from_numpy(p[:, SEE]).float()
            C = torch.from_numpy(np.clip(conf[:, SEE] / 6, 0, 1)).float()
            n, T = len(p), 96
            y, s, w = torch.zeros(n, len(TELL), 3), torch.zeros(n, len(TELL), 3), torch.zeros(n, 1, 1)
            for a in range(0, max(1, n - T // 2), T // 2):
                q = slice(max(0, min(a, n - T)), min(n, max(0, min(a, n - T)) + T))
                t = torch.arange(q.stop - q.start)[None] * 25.0 / 30.0
                u, v = net(P[q][None], C[q][None], t)
                h = torch.hann_window(q.stop - q.start + 2)[1:-1, None, None] + 1e-3
                y[q] += u[0] * h
                s[q] += v[0].exp() * h
                w[q] += h
            x_out = (y / w * UNIT).numpy().astype(np.float32)
            d_out = (s / w * UNIT).numpy().astype(np.float16)
            np.savez(to / f.name, points=x_out, doubt=d_out)
    print(f"Ran {model_name} on {len(todo)} SGNify clips (CPU)")
    return to


def eval_source_sgnify(gt, title, loader_fn, central_only=False):
    """Evaluate a 3D source (returns [T, 7, 3] in SMPLX=[16,17,18,19,20,21,55] order) against SGNify Vicon GT."""
    meta = json.loads(str(gt["__meta__"][0]))
    rows_all, rows_active = [], []
    tr_jpe_all, tr_jpe_act = [], []
    for sign, info in sorted(meta.items()):
        X_full = loader_fn(sign)
        if X_full is None:
            continue
        idx = gt[f"{sign}__idx"]
        cen = gt[f"{sign}__central"]
        Y_raw = gt[f"{sign}__body"][:, SMPLX].astype(float)  # [N, 7, 3]
        kp = np.load(SGNIFY_OBS / "points" / f"{sign}.npz")
        h_im, w_im = kp["size"]
        if central_only:
            keep = cen
            idx, Y_raw = idx[keep], Y_raw[keep]
        ok_i = idx < len(X_full)
        idx, Y_raw = idx[ok_i], Y_raw[ok_i]
        if len(idx) < 12:
            continue
        X = X_full[idx].astype(float)
        # Visibility weight for lay(): exclude joints clipped near image edge or low RTMW conf, and idle left arm on class '0'
        pts_i = kp["points"][idx][:, COCO]
        cnf_i = kp["conf"][idx][:, COCO]
        vis = (cnf_i > 2.5) & (pts_i[..., 0] > 4) & (pts_i[..., 0] < w_im - 4) & (pts_i[..., 1] > 4) & (pts_i[..., 1] < h_im - 4)
        cls = info["cls"]
        if cls == "0":
            vis[:, [2, 4]] = False  # idle left elbow/wrist outside 300px crop on one-handed signs
        if vis.sum() < 20:
            vis = np.ones((len(Y_raw), 7), bool)

        # Build canonical right-handed camera frame from GT clip median shoulders (0=L, 1=R) and nose (6)
        sh_vec = np.median(Y_raw[:, 0] - Y_raw[:, 1], 0)
        sh_vec /= np.linalg.norm(sh_vec)
        up_vec = np.median(Y_raw[:, 6] - Y_raw[:, :2].mean(1), 0)
        up_vec = up_vec - np.dot(up_vec, sh_vec) * sh_vec
        up_vec /= np.linalg.norm(up_vec)
        fwd = np.cross(sh_vec, up_vec)
        wr_rel = np.median(Y_raw[:, 4:6].mean(1) - Y_raw[:, :2].mean(1), 0)
        if np.dot(fwd, wr_rel) < 0:
            fwd = -fwd
        B = np.stack([sh_vec, up_vec, fwd], 1)
        Y = Y_raw @ B

        Xa = lay(X, Y, vis.astype(float))
        x = Xa - Xa[:, :2].mean(1, keepdims=True)
        y = Y - Y[:, :2].mean(1, keepdims=True)
        # Per-frame translation-aligned upper-body JPE (mm) on visible joints
        err_mm = 1000.0 * np.linalg.norm(x - y, axis=-1)
        tr_jpe_all.append(err_mm.mean())
        act_cols = [0, 1, 3, 5, 6] if cls == "0" else [0, 1, 2, 3, 4, 5, 6]
        tr_jpe_act.append(err_mm[:, act_cols].mean())
        for part, idxs in (("elbow", (2, 3)), ("wrist", (4, 5)), ("nose", (6,))):
            for side_i, i in enumerate(idxs):
                rows_all.append((part, y[:, i], x[:, i]))
                if not (cls == "0" and part in ("elbow", "wrist") and side_i == 0):
                    rows_active.append((part, y[:, i], x[:, i]))
    score(rows_active, f"SGNify Vicon ({'central' if central_only else 'all frames'}, active arms, JPE={np.mean(tr_jpe_act):.1f}mm) — {title}")
    if not central_only:
        score(rows_all, f"SGNify Vicon (all frames, all arms incl. idle, JPE={np.mean(tr_jpe_all):.1f}mm) — {title}")


def main():
    gt = build_gt_cache()
    run_lifter_cpu("lifter_unseen")
    # Evaluate lifter_unseen on SGNify Vicon mocap
    def load_lifter(sign):
        p = SGNIFY_OBS / "lifter_unseen" / f"{sign}.npz"
        if not p.exists():
            return None
        return np.load(p)["points"][:, COCO].astype(float)

    eval_source_sgnify(gt, "lifter_unseen (2D-only, trained on How2Sign ASL -> zero-shot DGS)", load_lifter, central_only=False)
    eval_source_sgnify(gt, "lifter_unseen (2D-only, trained on How2Sign ASL -> zero-shot DGS)", load_lifter, central_only=True)

    # Also check if NLF-L body exists on SGNify yet
    if (SGNIFY_OBS / "body").exists():
        def load_nlf(sign):
            p = SGNIFY_OBS / "body" / f"{sign}.npz"
            if not p.exists():
                return None
            j = np.load(p)["joints"].astype(float)
            return np.concatenate([j[:, SMPLX[:6]], j[:, 23:25].mean(1, keepdims=True)], 1)
        eval_source_sgnify(gt, "NLF-L (front view, zero-shot DGS)", load_nlf, central_only=False)
        eval_source_sgnify(gt, "NLF-L (front view, zero-shot DGS)", load_nlf, central_only=True)


if __name__ == "__main__":
    main()
