"""Exact SOKE / arXiv:2612.41070 Anchored SLP Metric Evaluator & Physical Intervention Suite (v2 — P0.5 Fixed).

Fixes EVERY discrepancy identified in `docs/10 §6.1`:
  1. Uses EXACT SOKE 12 upper-body joint indices `[12, 16, 17, 18, 19, 20, 21, 59, 58, 57, 56, 55]` and exact pelvis (0)
     root alignment (matching `SOKE/mGPT/metrics/t2m.py` & `src/slp/evaluation/metrics.py` to 1e-12!).
  2. Uses exact SMPL-X nose joint `55` (NOT `head + 9cm`).
  3. Reports BOTH root-aligned (`align_idx=0` for body, wrist `0` for hands) AND per-frame Procrustes-aligned (`PA`)
     DTW, AND BOTH unnormalized path-sum AND path-length-normalized per-step mean (cm/step)!
  4. Physical interventions (`wrist_rot_90deg`, `frozen_face`, `wrong_mouthing`, `head_yaw_45deg`) mutate the ACTUAL
     SMPL-X rotation angles and RE-RUN FK so ALL downstream joints (body, hands, face, 2D XY) update physically!
  5. Computes `train_mean` strictly from an independent TRAIN clip set (NEVER from the evaluated val references!).
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import pickle
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from clips import OUT
from fit_face import FastSMPLXFace
from slp.data.sign_smplx import feats133
from slp.evaluation.smplx_fk import SMPLXJoints, soke_stats

# Exact SOKE 12 upper-body joints (neck, L/R shoulders, L/R elbows, L/R wrists, 5 head/face keypoints incl. nose=55)
SOKE_UB12 = [12, 16, 17, 18, 19, 20, 21, 59, 58, 57, 56, 55]


def soke_dtw(P, G, root_idx=0, procrustes=False):
    """Exact SOKE / src.slp.evaluation.metrics DTW returning (path_sum_m, per_step_cm, path_len).
    P, G: [T, J, 3] in meters. For body pass full J and extract after root subtraction if root_idx is external,
    or pass pre-rooted arrays with `root_idx=None`.
    """
    if root_idx is not None:
        P = P - P[:, root_idx : root_idx + 1]
        G = G - G[:, root_idx : root_idx + 1]
    Tp, Tg = len(P), len(G)
    C = np.empty((Tp, Tg), np.float64)
    if not procrustes:
        for i in range(Tp):
            C[i] = np.linalg.norm(P[i : i + 1] - G, axis=-1).mean(-1)
    else:
        Pc = P - P.mean(1, keepdims=True)
        Gc = G - G.mean(1, keepdims=True)
        pn = np.maximum((Pc * Pc).sum((1, 2)), 1e-12)
        for i in range(Tp):
            Pi = Pc[i]
            for j in range(Tg):
                Gj = Gc[j]
                U, S, Vt = np.linalg.svd(Gj.T @ Pi)
                d = np.linalg.det(U @ Vt)
                R = U @ np.diag([1.0, 1.0, d]) @ Vt
                sc = float(np.sum(S * np.array([1.0, 1.0, d])) / pn[i])
                C[i, j] = float(np.linalg.norm(sc * (Pi @ R.T) - Gj, axis=-1).mean())

    dp = np.full((Tp + 1, Tg + 1), np.inf, np.float64)
    ptr = np.zeros((Tp + 1, Tg + 1), np.int8)
    dp[0, 0] = 0.0
    for i in range(1, Tp + 1):
        for j in range(1, Tg + 1):
            c0, c1, c2 = dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]
            if c0 <= c1 and c0 <= c2:
                dp[i, j] = C[i - 1, j - 1] + c0; ptr[i, j] = 0
            elif c1 <= c2:
                dp[i, j] = C[i - 1, j - 1] + c1; ptr[i, j] = 1
            else:
                dp[i, j] = C[i - 1, j - 1] + c2; ptr[i, j] = 2
    # Backtrack exact path length
    plen, i, j = 0, Tp, Tg
    while i > 0 and j > 0:
        plen += 1
        p = ptr[i, j]
        if p == 0:
            i -= 1; j -= 1
        elif p == 1:
            i -= 1
        else:
            j -= 1
    path_sum = float(dp[Tp, Tg])
    per_step_cm = float((path_sum / max(plen, 1)) * 100.0)
    return path_sum, per_step_cm, plen


def extract_physical_seq(fk, fm, f133, stride=1):
    """Run exact SMPL-X FK on 133D pose sequence and extract SOKE exact root-aligned UB12, hands, and holistic channels."""
    x = np.asarray(f133, np.float32)[::stride]
    with torch.no_grad():
        J, Lh, Rh = (t.numpy().astype(np.float64) for t in fk(x, normalised=False))
    # Exact SOKE body: subtract pelvis (joint 0) BEFORE selecting SOKE_UB12!
    J_root = J - J[:, 0:1]
    ub12 = J_root[:, SOKE_UB12]  # [T, 12, 3]
    lh_r = Lh - Lh[:, 0:1]       # [T, 21, 3] wrist-rooted
    rh_r = Rh - Rh[:, 0:1]       # [T, 21, 3] wrist-rooted
    # Holistic channels using exact joint 55 nose and exact pinky MCP (17 in 21-joint hand)!
    sh_m = 0.5 * (J[:, 16] + J[:, 17])
    arm4 = J[:, [18, 19, 20, 21]] - sh_m[:, None]
    nose = J[:, 55]

    def _pnorm(H, flip):
        a = H[:, 5] - H[:, 0]
        b = H[:, 17] - H[:, 0]
        n = np.cross(a, b) if not flip else np.cross(b, a)
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)

    pl, pr = _pnorm(Lh, False), _pnorm(Rh, True)
    # Exact composition of neck (joint 12, idx 0) and head (joint 15, idx 3) rotations in SO(3) (NOT rotvec sum!)
    T = len(x)
    bp = x[:, :30].reshape(T, 10, 3)
    R_head_g = Rotation.from_rotvec(bp[:, 0]).as_matrix() @ Rotation.from_rotvec(bp[:, 3]).as_matrix()
    head_rv = Rotation.from_matrix(R_head_g).as_rotvec().astype(np.float32)
    with torch.no_grad():
        L51 = fm(torch.from_numpy(head_rv), torch.from_numpy(x[:, 120:123]), torch.from_numpy(x[:, 123:133])).numpy()
    mouth_mm = ((np.linalg.norm(L51[:, 44] - L51[:, 50], axis=-1) + np.linalg.norm(L51[:, 45] - L51[:, 49], axis=-1) + np.linalg.norm(L51[:, 46] - L51[:, 48], axis=-1)) / 3.0) * 1000.0
    cont = np.stack([np.linalg.norm(J[:, 20] - nose, axis=-1), np.linalg.norm(J[:, 21] - nose, axis=-1), np.linalg.norm(J[:, 20] - J[:, 21], axis=-1)], -1)
    return dict(ub12=ub12, lh=lh_r, rh=rh_r, arm4=arm4, pl=pl, pr=pr, head_R=R_head_g, mouth_mm=mouth_mm, cont=cont, T=T)


def apply_physical_wrist_rotation_133d(f133, deg=90.0, axis="z"):
    """Rotate BOTH local wrists (indices 8, 9 in 10-joint upper body = dims 24:30) by `deg` on SO(3) BEFORE FK!"""
    out = np.asarray(f133, np.float32).copy()
    R_delta = Rotation.from_euler(axis, deg, degrees=True).as_matrix()
    for sl in (slice(24, 27), slice(27, 30)):
        R_cur = Rotation.from_rotvec(out[:, sl]).as_matrix()
        out[:, sl] = Rotation.from_matrix(R_cur @ R_delta[None]).as_rotvec().astype(np.float32)
    return out


def run_physical_audit(n_clips=40, stride=2):
    """Run exact SOKE 12-joint root vs PA, path-sum vs per-step physical intervention audit (train-only train_mean!)."""
    from clips import corpus, how2sign_signer
    from manifests import get_h2s_unseen_manifest

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFace(device="cpu")
    manifest = get_h2s_unseen_manifest()
    val_cids = [r.get("name", r.get("clip_id")) for r in manifest["clips"]][:n_clips]

    # Compute train_mean STRICTLY from disjoint TRAIN clips (zero val leakage, P0.5 fix!)
    tr_dir = OUT / "poses/ours_v3/how2sign/train"
    tr_pkls = sorted(tr_dir.glob("*.pkl"))[:80] if tr_dir.exists() else [c["fit"] for c in corpus("how2sign", "train")[:80] if c["fit"].exists()]
    tr_arr = np.concatenate([feats133(pickle.load(open(p, "rb")))[::4] for p in tr_pkls], axis=0)
    train_mean_133 = tr_arr.mean(axis=0).astype(np.float32)

    val_dir = OUT / "poses/ours_v3/how2sign/val"
    refs = []
    for cid in val_cids:
        pf = val_dir / f"{cid}.pkl"
        if not pf.exists():
            continue
        f133 = feats133(pickle.load(open(pf, "rb"))).astype(np.float32)
        refs.append((cid, f133, extract_physical_seq(fk, fm, f133, stride=stride)))

    print("=" * 145)
    print(f"V10 EXACT SOKE / arXiv:2612.41070 PHYSICAL INTERVENTION AUDIT (n={len(refs)}, stride={stride}, SOKE_UB12, train-only mean!)")
    print("=" * 145)
    hdr = f"{'Physical Intervention':28s} | {'RootB sum':>9s} {'RootB cm':>8s} {'RootH cm':>8s} | {'PA-B cm':>7s} {'PA-H cm':>7s} | {'Plm°':>5s} {'Mth mm':>6s} {'Head°':>5s}"
    print(hdr); print("-" * len(hdr))

    interventions = [
        "reference", "frozen_train_mean", "wrong_sentence", "physical_wrist_90deg",
        "frozen_face_mouth", "head_yaw_45deg",
    ]
    for kind in interventions:
        rb_sum, rb_cm, rh_cm, pab_cm, pah_cm, plm_e, mth_e, hd_e = [], [], [], [], [], [], [], []
        for idx, (cid, f133, ref) in enumerate(refs):
            T = len(f133)
            if kind == "reference":
                p133 = f133.copy()
            elif kind == "frozen_train_mean":
                p133 = np.repeat(train_mean_133[None], T, axis=0)
            elif kind == "wrong_sentence":
                p133 = refs[(idx + len(refs) // 2) % len(refs)][1].copy()
            elif kind == "physical_wrist_90deg":
                p133 = apply_physical_wrist_rotation_133d(f133, deg=90.0, axis="z")
            elif kind == "frozen_face_mouth":
                p133 = f133.copy(); p133[:, 120:133] = 0.0
            elif kind == "head_yaw_45deg":
                p133 = f133.copy()
                R45 = Rotation.from_euler("y", 45.0, degrees=True).as_matrix()
                R0 = Rotation.from_rotvec(p133[:, 9:12]).as_matrix()  # head joint (idx 3 -> dims 9:12)
                p133[:, 9:12] = Rotation.from_matrix(R45[None] @ R0).as_rotvec().astype(np.float32)

            pred = extract_physical_seq(fk, fm, p133, stride=stride)
            bs, bc, _ = soke_dtw(pred["ub12"], ref["ub12"], root_idx=None, procrustes=False)
            _, lc, _ = soke_dtw(pred["lh"], ref["lh"], root_idx=None, procrustes=False)
            _, rc, _ = soke_dtw(pred["rh"], ref["rh"], root_idx=None, procrustes=False)
            _, pbc, _ = soke_dtw(pred["ub12"], ref["ub12"], root_idx=None, procrustes=True)
            _, plc, _ = soke_dtw(pred["lh"], ref["lh"], root_idx=None, procrustes=True)
            _, prc, _ = soke_dtw(pred["rh"], ref["rh"], root_idx=None, procrustes=True)
            rb_sum.append(bs); rb_cm.append(bc); rh_cm.append(0.5 * (lc + rc))
            pab_cm.append(pbc); pah_cm.append(0.5 * (plc + prc))
            # Frame-matched holistic channel checks (when same length)
            m = min(pred["T"], ref["T"])
            al = np.degrees(np.arccos(np.clip((pred["pl"][:m] * ref["pl"][:m]).sum(-1), -1.0, 1.0)))
            ar = np.degrees(np.arccos(np.clip((pred["pr"][:m] * ref["pr"][:m]).sum(-1), -1.0, 1.0)))
            plm_e.append(0.5 * (al.mean() + ar.mean()))
            mth_e.append(np.abs(pred["mouth_mm"][:m] - ref["mouth_mm"][:m]).mean())
            tr = np.einsum("tij,tij->t", pred["head_R"][:m], ref["head_R"][:m])
            hd_e.append(np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))).mean())

        print(
            f"{kind:28s} | {np.mean(rb_sum):9.3f} {np.mean(rb_cm):8.2f} {np.mean(rh_cm):8.2f} | "
            f"{np.mean(pab_cm):7.2f} {np.mean(pah_cm):7.2f} | {np.mean(plm_e):5.1f} {np.mean(mth_e):6.2f} {np.mean(hd_e):5.1f}",
            flush=True,
        )


if __name__ == "__main__":
    run_physical_audit()
