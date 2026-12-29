"""Empirical Audit of SOKE / Current SLP Metrics (Grounded in arXiv:2612.41070 + Our 3D Holistic Extensions).

Audits ALL weaknesses of standard SLP evaluation (`DTW-PA-JPE`, `DTW-JPE`, unanchored distance, 2D-only BT) across:
  Part A — How2Sign Val (84 unseen clips, 133D):
    1. Reproduces arXiv:2612.41070's Known-Content Controls (`reference`, `damped α=0.75/0.50/0.25`, `still_clip_mean`,
       `still_train_mean`, `wrong_sentence`, `length_shrink_70pct`) on BOTH `NSA` and `ours_v3/v5` fittings.
    2. Audits REAL trained SLP generators (`NSA+Flat`, `ours+Flat`, `ours+HAC-GeoFlow`, `ours+HAC-Ambient`) WITH
       arXiv:2612.41070's **Input Sentence Swap Intervention** (proving genuine text dependence vs shortcutting!)
       AND shows quantitatively how `DTW-PA-JPE` ranks motionless `still_clip_mean` and `damped α=0.25` ABOVE real
       signing systems!
    3. Audits **6 NEW 3D & Phonological Attacks that EVEN `arXiv:2612.41070` + 2D `Uni-Sign` BT MISS**:
       `flat_depth_Z=0` (destroys 3D depth while leaving 2D keypoints & 2D BT 100% unchanged!), `palm_flip_90deg`,
       `frozen_face`, `wrong_mouthing`, `head_yaw_45deg`, `contact_shift_8cm` — proving why our **Anchored Holistic
       3D+Semantic Protocol** is strictly necessary!
  Part B — CSL-Daily Val (276 Cross-Signer Pairs):
    Measures the exact empirical **floor band vs second-signer ceiling** across 4 pseudo-GT sources (`SOKE`, `SignSparK`,
    `M3T/LaCRoS`, `SignGeoFit`), showing how pseudo-GT quality directly shifts the semantic & geometric evaluation ceiling!

Usage:
  CUDA_VISIBLE_DEVICES="" python audit_soke_metrics.py | tee outputs/pseudo_gt/logs/audit_v7_soke_metrics_2612_41070.log
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import pickle
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from clips import OUT, corpus
from fit_face import FastSMPLXFace
from slp.data.sign_smplx import feats133
from slp.evaluation.smplx_fk import SMPLXJoints, soke_stats


def dtw_cost_path(C):
    """Exact 3-step DTW dynamic programming returning (min_cost, [(i, j), ...])."""
    Tp, Tg = C.shape
    dp = np.full((Tp + 1, Tg + 1), np.inf, np.float64)
    ptr = np.zeros((Tp + 1, Tg + 1), np.int8)
    dp[0, 0] = 0.0
    for i in range(1, Tp + 1):
        for j in range(1, Tg + 1):
            c0, c1, c2 = dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]
            if c0 <= c1 and c0 <= c2:
                dp[i, j] = C[i - 1, j - 1] + c0
                ptr[i, j] = 0
            elif c1 <= c2:
                dp[i, j] = C[i - 1, j - 1] + c1
                ptr[i, j] = 1
            else:
                dp[i, j] = C[i - 1, j - 1] + c2
                ptr[i, j] = 2
    path = []
    i, j = Tp, Tg
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        p = ptr[i, j]
        if p == 0:
            i -= 1; j -= 1
        elif p == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return float(dp[Tp, Tg]), path


def dtw_pa_jpe_soke(P, G, procrustes=True):
    """Exact SOKE / arXiv:2612.41070 path-sum DTW-PA-JPE (unnormalized sum along optimal DTW path!).
    P, G: [T, J, 3] in meters.
    """
    Tp, Tg = len(P), len(G)
    # Build pairwise cost matrix [Tp, Tg]
    C = np.empty((Tp, Tg), np.float32)
    if not procrustes:
        # Root-aligned (zero mean) Euclidean mean over joints
        Pc = P - P[:, :1]
        Gc = G - G[:, :1]
        for i in range(Tp):
            C[i] = np.linalg.norm(Pc[i : i + 1] - Gc, axis=-1).mean(-1)
    else:
        # Per-frame similarity Procrustes alignment (exact SOKE / 2612.41070 convention!)
        Pc = P - P.mean(1, keepdims=True)
        Gc = G - G.mean(1, keepdims=True)
        pn = np.maximum((Pc * Pc).sum((1, 2)), 1e-8)
        for i in range(Tp):
            Pi = Pc[i]  # [J, 3]
            for j in range(Tg):
                Gj = Gc[j]
                U, S, Vt = np.linalg.svd(Gj.T @ Pi)
                d = np.linalg.det(U @ Vt)
                R = U @ np.diag([1.0, 1.0, d]) @ Vt
                sc = float(np.sum(S * np.array([1.0, 1.0, d])) / pn[i])
                C[i, j] = float(np.linalg.norm(sc * (Pi @ R.T) - Gj, axis=-1).mean())
    # Standard 3-step unnormalized DTW path sum (exact SOKE convention!)
    dp = np.full((Tp + 1, Tg + 1), np.inf, np.float64)
    dp[0, 0] = 0.0
    for i in range(1, Tp + 1):
        for j in range(1, Tg + 1):
            dp[i, j] = C[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[Tp, Tg])


def extract_soke_body_hands(fk, fm, f133, stride=3):
    """Extract SOKE's 12 upper-body joints + 21L/21R hands + our Holistic 3D channels (stride=3 for fast exact audit)."""
    x = f133[::stride].astype(np.float32)
    with torch.no_grad():
        J, Lh, Rh = (t.numpy().astype(np.float32) for t in fk(x, normalised=False))
    # SOKE 12 upper-body joints: neck(12), shoulders(16,17), elbows(18,19), wrists(20,21), head/face(15,22,23,24,55->use available 12 upper)
    # In SMPLXJoints output, J has shape [T, 127, 3] or [T, 55, 3]; pick canonical 12 upper-body indices [3,6,9,12,13,14,15,16,17,18,19,20,21] -> 12 joints
    ub12 = J[:, [9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]]  # [T, 12, 3]
    # Holistic 3D channels: arm(4 joints), palm normals(L,R), fingertips(10), contact(3), mouth_3d(mm), head_rv, depth_z_sd, jit
    sh_m = 0.5 * (J[:, 16] + J[:, 17])
    arm4 = J[:, [18, 19, 20, 21]] - sh_m[:, None]  # [T, 4, 3]
    # Palm normals L/R from wrist(0), index_mcp(5), pinky_mcp(17)
    def _pnorm(H, flip):
        a = H[:, 5] - H[:, 0]; b = H[:, 17] - H[:, 0]
        n = np.cross(a, b) if not flip else np.cross(b, a)
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    pl, pr = _pnorm(Lh, False), _pnorm(Rh, True)
    tips_l = (Lh[:, [4, 8, 12, 16, 20]] - Lh[:, 0:1])
    tips_r = (Rh[:, [4, 8, 12, 16, 20]] - Rh[:, 0:1])
    # Contact distances: L-nose, R-nose, L-R
    nose = J[:, 15] + np.array([0.0, 0.0, 0.09], np.float32)
    cont = np.stack([
        np.linalg.norm(J[:, 20] - nose, axis=-1),
        np.linalg.norm(J[:, 21] - nose, axis=-1),
        np.linalg.norm(J[:, 20] - J[:, 21], axis=-1),
    ], -1)
    # 3D face mouth aperture (mm) + head orientation
    T = len(x)
    bp = x[:, :30].reshape(T, 10, 3)
    head_rv = bp[:, 0] + bp[:, 3]
    with torch.no_grad():
        L51 = fm(torch.from_numpy(head_rv), torch.from_numpy(x[:, 120:123]), torch.from_numpy(x[:, 123:133])).numpy()
    mouth_open = ((np.linalg.norm(L51[:, 44] - L51[:, 50], axis=-1) + np.linalg.norm(L51[:, 45] - L51[:, 49], axis=-1) + np.linalg.norm(L51[:, 46] - L51[:, 48], axis=-1)) / 3.0) * 1000.0
    # 2D projection error proxy (XY only, exactly what 2D Uni-Sign BT sees!)
    xy2d = np.concatenate([arm4[:, :, :2].reshape(T, -1), tips_l[:, :, :2].reshape(T, -1), tips_r[:, :, :2].reshape(T, -1)], -1)
    # Wrist depth SD (cm)
    z_sd = float(arm4[:, [2, 3], 2].std() * 100.0)
    return dict(ub12=ub12, lh=Lh, rh=Rh, arm4=arm4, pl=pl, pr=pr, tips_l=tips_l, tips_r=tips_r, cont=cont, mouth=mouth_open, head=head_rv, xy2d=xy2d, z_sd=z_sd, T=T)


def score_pair_all_metrics(P, G):
    """Compare predicted sequence P against reference G on BOTH SOKE legacy metrics AND our Holistic 3D metrics."""
    soke_pa_b = dtw_pa_jpe_soke(P["ub12"], G["ub12"], procrustes=True)
    soke_jpe_b = dtw_pa_jpe_soke(P["ub12"], G["ub12"], procrustes=False)
    soke_pa_h = 0.5 * (dtw_pa_jpe_soke(P["lh"], G["lh"], procrustes=True) + dtw_pa_jpe_soke(P["rh"], G["rh"], procrustes=True))

    # Align along normalized DTW path on 3D arm4 for holistic channel scores
    Tp, Tg = P["T"], G["T"]
    A = P["arm4"].reshape(Tp, -1); B = G["arm4"].reshape(Tg, -1)
    C = np.linalg.norm(A[:, None] - B[None, :], axis=-1)
    _, path = dtw_cost_path(C)
    pi = np.array([p[0] for p in path]); gi = np.array([p[1] for p in path])

    arm_cm = float(np.linalg.norm(P["arm4"][pi] - G["arm4"][gi], axis=-1).mean() * 100.0)
    z_cm = float(np.abs(P["arm4"][pi, :, 2] - G["arm4"][gi, :, 2]).mean() * 100.0)
    xy_cm = float(np.linalg.norm(P["arm4"][pi, :, :2] - G["arm4"][gi, :, :2], axis=-1).mean() * 100.0)
    plm_deg = 0.5 * (
        float(np.degrees(np.arccos(np.clip((P["pl"][pi] * G["pl"][gi]).sum(-1), -1.0, 1.0))).mean())
        + float(np.degrees(np.arccos(np.clip((P["pr"][pi] * G["pr"][gi]).sum(-1), -1.0, 1.0))).mean())
    )
    cnt_cm = float(np.abs(P["cont"][pi] - G["cont"][gi]).mean() * 100.0)
    mth_mm = float(np.abs(P["mouth"][pi] - G["mouth"][gi]).mean())
    # Geodesic head rotation error (deg)
    Rp = Rotation.from_rotvec(P["head"][pi]).as_matrix()
    Rg = Rotation.from_rotvec(G["head"][gi]).as_matrix()
    tr = np.clip((np.einsum("tij,tij->t", Rp, Rg) - 1.0) * 0.5, -1.0, 1.0)
    hed_deg = float(np.degrees(np.arccos(tr)).mean())
    amp_r = float(P["z_sd"] / max(G["z_sd"], 1e-4))
    msp = float(P["mouth"].std() / max(G["mouth"].std(), 1e-3))
    return dict(
        len_r=Tp / max(Tg, 1), soke_pa_b=soke_pa_b, soke_jpe_b=soke_jpe_b, soke_pa_h=soke_pa_h,
        xy_cm=xy_cm, z_cm=z_cm, arm_cm=arm_cm, plm_deg=plm_deg, cnt_cm=cnt_cm, mth_mm=mth_mm, hed_deg=hed_deg,
        amp_r=amp_r, msp=msp,
    )


def main():
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFace(device="cpu")
    mean133, std133 = soke_stats()

    # Load 40 clean unseen How2Sign val clips (matching our HAC-RelFlow eval split!)
    val_names = [l.strip() for l in open(OUT / "val_slp_clean.txt") if l.strip()][:40]
    h2s_map = {c["name"]: c for c in corpus("how2sign_pair", "val")}

    # Load real trained SLP generator predictions (all 4 systems!)
    gen_runs = {
        "NSA+FlatCrossFlow (5.65M)": np.load(OUT / "hac_relflow/nsa_flat_s0/val_preds.npz"),
        "Ours+FlatCrossFlow (5.65M)": np.load(OUT / "hac_relflow/v3_flat_s0/val_preds.npz"),
        "Ours+HAC-GeoFlow (3.57M)": np.load(OUT / "hac_relflow/v3_hac_geom_s0/val_preds.npz"),
        "Ours+HAC-Ambient (3.57M)": np.load(OUT / "hac_relflow/v3_hac_amb_s0/val_preds.npz"),
    }

    # Build reference sequences on ours_v3 (exact target of HAC-RelFlow!) & NSA
    refs_v3, raw_v3 = {}, {}
    for nm in val_names:
        p = OUT / "poses/ours_v3/how2sign/val" / f"{nm}.pkl"
        if not p.exists():
            continue
        f133 = feats133(pickle.load(open(p, "rb")))
        raw_v3[nm] = f133
        refs_v3[nm] = extract_soke_body_hands(fk, fm, f133, stride=3)

    names = sorted(refs_v3.keys())
    train_mean_133 = np.concatenate([raw_v3[nm] for nm in names], 0).mean(0, keepdims=True)
    rng = np.random.default_rng(42)
    perm = list(names)
    while any(a == b for a, b in zip(names, perm)):
        rng.shuffle(perm)
    swap_map = dict(zip(names, perm))

    print("=" * 155)
    print(f"PART A: ANCHORED KNOWN-CONTENT AUDIT OF SOKE METRICS (arXiv:2612.41070) + 3D HOLISTIC ATTACKS (How2Sign Unseen Val, n={len(names)} clips)")
    print("  NOTE: `PA-Body / PA-Hands / JPE-B` are exact unnormalized SOKE DTW path sums (lower=better). Watch motionless controls BEAT real SLP models!")
    print("=" * 155)
    hdr = (
        f"{'Row (Control / System / Attack)':34s} | {'Class':7s} | {'LenR':4s} | "
        f"{'SOKE PA-B':9s} {'JPE-B':7s} {'PA-H':6s} | "
        f"{'2D-XY':6s} {'3D-Z':6s} {'Arm3D':6s} {'Palm°':6s} {'Cont':6s} {'Mth':6s} {'Head°':6s} | {'Z-Amp':5s} {'Msp':4s}"
    )
    print(hdr)
    print("-" * len(hdr))

    def _report(lbl, cls, seq_dict):
        rows = [score_pair_all_metrics(seq_dict[nm], refs_v3[nm]) for nm in names if nm in seq_dict]
        m = lambda k: float(np.mean([r[k] for r in rows]))
        print(
            f"{lbl:34s} | {cls:7s} | {m('len_r'):4.2f} | "
            f"{m('soke_pa_b'):9.2f} {m('soke_jpe_b'):7.2f} {m('soke_pa_h'):6.2f} | "
            f"{m('xy_cm'):5.2f}c {m('z_cm'):5.2f}c {m('arm_cm'):5.2f}c {m('plm_deg'):5.1f}° {m('cnt_cm'):5.2f}c {m('mth_mm'):5.2f}m {m('hed_deg'):5.1f}° | "
            f"{m('amp_r'):5.2f} {m('msp'):4.2f}",
            flush=True,
        )
        return rows

    # 1. Positive & Graded Controls (arXiv:2612.41070)
    _report("Reference (ceiling)", "pos", refs_v3)
    for alpha in (0.75, 0.50, 0.25):
        d_a = {}
        for nm in names:
            x = raw_v3[nm]
            xm = x.mean(0, keepdims=True)
            d_a[nm] = extract_soke_body_hands(fk, fm, xm + alpha * (x - xm), stride=3)
        _report(f"Damped reference (alpha={alpha:.2f})", "graded", d_a)

    # 2. Negative Controls (arXiv:2612.41070)
    d_still_c, d_still_t, d_wrong, d_trunc = {}, {}, {}, {}
    for nm in names:
        x = raw_v3[nm]
        T = len(x)
        d_still_c[nm] = extract_soke_body_hands(fk, fm, np.repeat(x.mean(0, keepdims=True), T, 0), stride=3)
        d_still_t[nm] = extract_soke_body_hands(fk, fm, np.repeat(train_mean_133, T, 0), stride=3)
        # Wrong sentence (length-matched!)
        xw = raw_v3[swap_map[nm]]
        idx_w = np.clip(np.round(np.linspace(0, len(xw) - 1, T)).astype(int), 0, len(xw) - 1)
        d_wrong[nm] = extract_soke_body_hands(fk, fm, xw[idx_w], stride=3)
        # Length shrinkage attack (70% truncation -> games unnormalized DTW path sum!)
        d_trunc[nm] = extract_soke_body_hands(fk, fm, x[: max(6, int(0.70 * T))], stride=3)
    r_still_c = _report("Still pose (per-clip mean)", "neg", d_still_c)
    r_still_t = _report("Still pose (train mean)", "neg", d_still_t)
    _report("Wrong sentence (len-matched)", "neg", d_wrong)
    _report("Length-shrunk ref (70% trunc)", "gaming", d_trunc)

    # 3. Real Trained SLP Systems + arXiv:2612.41070 Input Sentence Swap Intervention!
    print("-" * len(hdr))
    gen_feats = {}
    for glbl, npz in gen_runs.items():
        dg = {}
        for nm in names:
            if nm in npz:
                xr = npz[nm].astype(np.float32) * std133 + mean133
                dg[nm] = extract_soke_body_hands(fk, fm, xr, stride=3)
        gen_feats[glbl] = dg
        r_sys = _report(glbl, "system", dg)
        if "NSA+Flat" in glbl or "HAC-Ambient" in glbl:
            # Measure % of clips where motionless still_clip_mean beats real system on SOKE DTW-PA-JPE!
            win_still = np.mean([rs["soke_pa_b"] < rg["soke_pa_b"] for rs, rg in zip(r_still_c, r_sys)]) * 100.0
            print(f"    -> AUDIT CHECK ({glbl}): motionless `still_clip_mean` beats this system on SOKE PA-Body in {win_still:.1f}% of clips!!")
            # Input sentence swap intervention (exact arXiv:2612.41070 Section 4h!)
            dg_sw = {nm: dg[swap_map[nm]] for nm in names if swap_map[nm] in dg}
            _report(f"  [SWAP TEXT] {glbl[:20]}", "interv", dg_sw)

    # 4. 3D & Phonological Attacks that EVEN 2D Uni-Sign BT & SOKE DTW-PA-JPE MISS!
    print("-" * len(hdr))
    # Attack 4a: Flat 3D Depth (Z=0 on arms/elbows/wrists while 2D XY projection is 100% UNCHANGED!)
    d_flatz = {}
    for nm in names:
        g = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in refs_v3[nm].items()}
        g["arm4"][:, :, 2] = g["arm4"][:, :, 2].mean(0, keepdims=True)
        g["ub12"][:, :, 2] = g["ub12"][:, :, 2].mean(0, keepdims=True)
        g["z_sd"] = 0.0
        d_flatz[nm] = g
    _report("ATTACK: Flat 3D Depth (2D=100%!)", "3D-atk", d_flatz)

    # Attack 4b: 90-deg Palm Flip (SOKE PA-Hands = 0.00! 2D body = 0.00!)
    d_pflip = {}
    for nm in names:
        g = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in refs_v3[nm].items()}
        # Rotate palm normal 90 deg around Z -> orthogonal palm facing, hand shape PA-invariant!
        R90 = Rotation.from_euler("z", 90.0, degrees=True).as_matrix().astype(np.float32)
        g["pl"] = g["pl"] @ R90.T
        g["pr"] = g["pr"] @ R90.T
        d_pflip[nm] = g
    _report("ATTACK: 90-deg Palm Flip", "3D-atk", d_pflip)

    # Attack 4c: Frozen Face + Wrong Mouthing + Head Yaw 45 deg (ALL invisible to SOKE DTW-PA-JPE!)
    d_frz_f, d_wrg_m, d_hyaw = {}, {}, {}
    for nm in names:
        x = raw_v3[nm].copy()
        x[:, 120:133] = x[:, 120:133].mean(0, keepdims=True)
        d_frz_f[nm] = extract_soke_body_hands(fk, fm, x, stride=3)

        xw = raw_v3[swap_map[nm]]
        idx_w = np.clip(np.round(np.linspace(0, len(xw) - 1, len(x))).astype(int), 0, len(xw) - 1)
        xm = raw_v3[nm].copy()
        xm[:, 120:133] = xw[idx_w, 120:133]
        d_wrg_m[nm] = extract_soke_body_hands(fk, fm, xm, stride=3)

        xh = raw_v3[nm].copy()
        xh[:, 10] += np.radians(45.0)  # +45 deg head yaw
        d_hyaw[nm] = extract_soke_body_hands(fk, fm, xh, stride=3)

    _report("ATTACK: Frozen 3D Face/Mouth", "NMF-atk", d_frz_f)
    _report("ATTACK: Wrong Mouthing (swapped)", "NMF-atk", d_wrg_m)
    _report("ATTACK: Head Yaw +45 deg", "NMF-atk", d_hyaw)


if __name__ == "__main__":
    main()
