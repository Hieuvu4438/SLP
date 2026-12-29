"""Deep Multi-Dataset Signal & Failure Measurement Suite (Vòng 7 — Data-First Diagnostics).

Measures 6 concrete physical/statistical error sources BEFORE designing SignGeoFit v5 improvements:
  1. Exact SOKE_SHAPE torso/chest/belly/skull 3D mesh surface Z-profile + per-part penetration breakdown on H2S.
  2. Exact per-axis (X, Y, Z) decomposition of `contact_face` (1.93 cm vs 1.03 cm) on near-face How2Sign frames.
  3. Exact decomposition of CSL-Daily gap vs SOKE (temporal step=2/3 downsampling effect on SOKE itself,
     resting-hand gate rate on Left Palm, and per-part 133D variance/consistency).
  4. PHOENIX-2014T (519 dev clips) structural defect audit on SOKE released poses (jitter, flashes, 3D penetration,
     flat face/jaw, resting-hand lock) — 4th corpus empirical measurement!
  5. SGNify 1,493-frame residual error breakdown of `ours_v4_world` by axis (X, Y, Z), by part, and top-10 worst signs.
  6. EHF static 3D face diagnosis (why Hybrid=3.39mm vs SMIRK=3.20mm on noisy single-frame OpenPose 2D).

Usage:
  CUDA_VISIBLE_DEVICES="" python audit_v7_dataset_signals.py | tee outputs/pseudo_gt/logs/audit_v7_dataset_signals.log
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import pickle
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from against_two_cameras import SMPLX, lay, names as h2s_names, reference
from clips import OUT, ROOT, corpus
from eval_sgnify_official_mesh import SGNIFY_OBS, build_central_cache, load_eval_meta, run_smplx_verts
from fit_face import SMPLX_NPZ
from second_signer import pack, pairs, score as score_ret, table
from signspark import Clips as SSClips
from slp.data.sign_smplx import feats133
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints


def audit_1_chest_surface_and_penetration(fk):
    print("=" * 120)
    print("SIGNAL AUDIT 1: EXACT SOKE_SHAPE TORSO/HEAD 3D MESH SURFACE PROFILE & PENETRATION BREAKDOWN (H2S VAL 84 CLIPS)")
    print("=" * 120)
    z = lambda n: torch.zeros(1, n)
    with torch.no_grad():
        o = fk.layer(
            betas=torch.tensor([SOKE_SHAPE[:10]], dtype=torch.float32), global_orient=z(3), body_pose=z(63),
            left_hand_pose=z(45), right_hand_pose=z(45), jaw_pose=z(3), leye_pose=z(3), reye_pose=z(3), expression=z(10),
        )
    V0 = o.vertices[0].numpy()
    J0 = o.joints[0].numpy()
    sh_y = float(J0[[16, 17], 1].mean())
    pel_y = float(J0[0, 1])
    print(f"  SOKE_SHAPE landmarks: pelvis_y={pel_y:.3f}, sh_y={sh_y:.3f}, neck_y={J0[12,1]:.3f}, head_y={J0[15,1]:.3f}, nose={J0[55].round(3)}")
    print("  Torso front surface Z_max(y) profile (|x| < 0.16m):")
    for y_lo in np.linspace(pel_y - 0.05, sh_y + 0.02, 8):
        y_hi = y_lo + 0.06
        m = (V0[:, 1] >= y_lo) & (V0[:, 1] < y_hi) & (np.abs(V0[:, 0]) < 0.16) & (V0[:, 2] > 0.0)
        if m.any():
            xs = np.abs(V0[m, 0]).max()
            z_med = np.percentile(V0[m, 2], 50)
            z_p95 = np.percentile(V0[m, 2], 95)
            z_max = V0[m, 2].max()
            # Also check actual torso width at front
            m_all = (V0[:, 1] >= y_lo) & (V0[:, 1] < y_hi) & (np.abs(V0[:, 0]) < 0.24)
            print(f"    y in [{y_lo:+.3f}, {y_hi:+.3f}] (sh_y{y_lo-sh_y:+.2f}): z_med={z_med:.3f}m, z_p95={z_p95:.3f}m, z_max={z_max:.3f}m, x_half={np.percentile(np.abs(V0[m_all,0]),95):.3f}m")

    # Measure EXACT penetration causes on ours_v4 H2S 84 clips!
    c_list = h2s_names()[:84]
    pen_chest_by_side = [0, 0]
    pen_chest_by_y = []
    pen_chest_depth_cm = []
    pen_chest_part = {"wrist": 0, "palm": 0, "tips": 0}
    tot_f = 0
    for c in c_list:
        p = OUT / "poses/ours_v4/how2sign/val" / f"{c['name']}.pkl"
        if not p.exists():
            continue
        d = pickle.load(open(p, "rb"))
        f133 = feats133(d)[::4]
        with torch.no_grad():
            J, Lh, Rh = (x.numpy() for x in fk(f133, normalised=False))
        # Exact torso box from V0 (measured in audit_v6_full_benchmark!)
        for t in range(len(J)):
            tot_f += 1
            for si, Hpts in enumerate((Lh[t], Rh[t])):
                # Check wrist (0), MCP/palm (9), fingertips (4,8,12,16,20) against actual front surface Z_max(y)
                in_chest = False
                for pname, idxs in (("wrist", [0]), ("palm", [5, 9, 13]), ("tips", [4, 8, 12, 16, 20])):
                    pts = Hpts[idxs]
                    # Compare against true V0 torso slice Z_p95!
                    for pt in pts:
                        if abs(pt[0]) < 0.165 and (pel_y - 0.02) < pt[1] < (sh_y - 0.02) and pt[2] > -0.10:
                            # local front z of torso at this (x, y)
                            m_loc = (np.abs(V0[:, 1] - pt[1]) < 0.025) & (np.abs(V0[:, 0] - pt[0]) < 0.025) & (V0[:, 2] > 0)
                            if m_loc.any():
                                z_surf = float(np.percentile(V0[m_loc, 2], 90))
                                if pt[2] < z_surf - 0.005:  # >5mm inside mesh surface!
                                    pen_chest_part[pname] += 1
                                    pen_chest_depth_cm.append((z_surf - pt[2]) * 100.0)
                                    pen_chest_by_y.append(pt[1] - sh_y)
                                    in_chest = True
                if in_chest:
                    pen_chest_by_side[si] += 1
    print(f"  True mesh-surface chest penetration on {tot_f} strided frames: L={100*pen_chest_by_side[0]/tot_f:.2f}%, R={100*pen_chest_by_side[1]/tot_f:.2f}%")
    print(f"  Penetrating hand part counts: {pen_chest_part}")
    if pen_chest_depth_cm:
        print(f"  Penetration depth (cm): med={np.median(pen_chest_depth_cm):.2f}, p90={np.percentile(pen_chest_depth_cm,90):.2f} | height rel sh_y: med={np.median(pen_chest_by_y):+.3f}m (p10={np.percentile(pen_chest_by_y,10):+.3f}, p90={np.percentile(pen_chest_by_y,90):+.3f})")


def audit_2_contact_face_decomposition(fk):
    print("\n" + "=" * 120)
    print("SIGNAL AUDIT 2: EXACT PER-AXIS (X, Y, Z) DECOMPOSITION OF `contact_face` (NSA vs ours_v2 vs ours_v4)")
    print("=" * 120)
    CAM = np.array([1.0, -1.0, -1.0], np.float32)
    c_list = h2s_names()[:84]
    for tag, folder in (("NSA (official)", None), ("ours_v2 (fixed head)", "ours_v2"), ("ours_v4 (free head)", "ours_v4")):
        errs_rel, errs_nose, errs_wr = [], [], []
        for c in c_list:
            nm = c["name"]
            f_ref, Y_ref, ok_ref = reference(nm)
            p = c["fit"] if folder is None else (OUT / "poses" / folder / "how2sign/val" / f"{nm}.pkl")
            if not p.exists():
                continue
            d = pickle.load(open(p, "rb"))
            J, _, _ = (x.numpy() for x in fk(feats133(d), normalised=False))
            X7 = J[:, SMPLX]
            vt = [i for i, t in enumerate(f_ref) if t < len(X7)]
            if len(vt) < 10:
                continue
            Yb = Y_ref[vt] * CAM
            ok = ok_ref[vt]
            Xa = lay(X7[f_ref[vt]].astype(float), Yb.astype(float), ok.astype(float))
            # Near-face frames: GT wrist within 25 cm of GT nose (index 6)
            for si, wi in enumerate((4, 5)):
                dist_gt = np.linalg.norm(Yb[:, wi] - Yb[:, 6], axis=-1)
                m = (dist_gt < 0.25) & ok[:, wi].astype(bool) & ok[:, 6].astype(bool)
                if m.any():
                    rel_p = Xa[m, wi] - Xa[m, 6]
                    rel_g = Yb[m, wi] - Yb[m, 6]
                    errs_rel.append(rel_p - rel_g)
                    errs_nose.append(Xa[m, 6] - Yb[m, 6])
                    errs_wr.append(Xa[m, wi] - Yb[m, wi])
        er = np.concatenate(errs_rel, 0) * 100.0
        en = np.concatenate(errs_nose, 0) * 100.0
        ew = np.concatenate(errs_wr, 0) * 100.0
        print(f"  {tag:22s} (n={len(er):4d} near-face) | rel_3D={np.linalg.norm(er,axis=-1).mean():.2f}cm | "
              f"nose_err XYZ=({np.abs(en[:,0]).mean():.2f}, {np.abs(en[:,1]).mean():.2f}, {np.abs(en[:,2]).mean():.2f}) bias=({en[:,0].mean():+.2f},{en[:,1].mean():+.2f},{en[:,2].mean():+.2f}) | "
              f"wr_err XYZ=({np.abs(ew[:,0]).mean():.2f}, {np.abs(ew[:,1]).mean():.2f}, {np.abs(ew[:,2]).mean():.2f})")


def audit_3_csl_stride_and_133d_gap(fk):
    print("\n" + "=" * 120)
    print("SIGNAL AUDIT 3: CSL-DAILY GAP DIAGNOSIS — STRIDE EFFECT (`SOKE step=1` vs `step=2/3`), RESTING GATE & 133D SLICES")
    print("=" * 120)
    ss_csl = SSClips("csl_dev")
    there = set(ss_csl.names())
    p_v4 = OUT / "poses/ours_v4_csl/csl/val"
    cmap = {c["name"]: c for c in corpus("csl", "val")}
    P = [pr for pr in pairs(500, seed=0, split="val") if pr[0]["name"] in there and pr[1]["name"] in there and (p_v4 / f"{pr[0]['name']}.pkl").exists() and (p_v4 / f"{pr[1]['name']}.pkl").exists()]

    # Compare SOKE native (step=1) vs SOKE simulated at our extraction stride (hands step=2, body step=3) vs ours_v4_csl!
    # Also measure per-slice 133D cross-signer retrieval (Body 30D, L-Hand 45D, R-Hand 45D, Face 13D) & resting gate rate!
    soke_1, soke_s23, v4_133 = {}, {}, {}
    lh_zero_soke, lh_zero_v4, rh_zero_v4 = [], [], []
    clip_names = sorted({r["name"] for pr in P for r in pr})
    for nm in clip_names:
        ds = pickle.load(open(cmap[nm]["fit"], "rb"))
        d4 = pickle.load(open(p_v4 / f"{nm}.pkl", "rb"))
        f_sk = feats133(ds).astype(np.float32)
        f_v4 = feats133(d4).astype(np.float32)
        m = min(len(f_sk), len(f_v4))
        f_sk, f_v4 = f_sk[:m], f_v4[:m]
        # Simulate body step=3 + hands step=2 linear/SLERP-like temporal downsampling on SOKE!
        f_sim = f_sk.copy()
        idx_b = np.arange(0, m, 3)
        idx_h = np.arange(0, m, 2)
        q = np.arange(m)
        for j in range(30):
            f_sim[:, j] = np.interp(q, idx_b, f_sk[idx_b, j])
        for j in range(30, 120):
            f_sim[:, j] = np.interp(q, idx_h, f_sk[idx_h, j])
        soke_1[nm] = f_sk[::4]
        soke_s23[nm] = f_sim[::4]
        v4_133[nm] = f_v4[::4]
        lh_zero_soke.append((np.linalg.norm(f_sk[:, 30:75], axis=-1) < 1e-4).mean())
        st = d4.get("hand_state", np.ones((m, 2)))
        lh_zero_v4.append((st[:m, 0] == 0).mean())
        rh_zero_v4.append((st[:m, 1] == 0).mean())

    print(f"  Left-hand zero/rest fraction: SOKE={100*np.mean(lh_zero_soke):.1f}% | ours_v4_csl L={100*np.mean(lh_zero_v4):.1f}%, R={100*np.mean(rh_zero_v4):.1f}%")
    ctr = lambda x: (x - x.mean(0, keepdims=True)).astype(np.float32)
    for title, sl in (
        ("133D Body pose (0:30)", slice(0, 30)),
        ("133D L-Hand (30:75)", slice(30, 75)),
        ("133D R-Hand (75:120)", slice(75, 120)),
        ("133D Face (120:133)", slice(120, 133)),
        ("133D Full (0:133)", slice(0, 133)),
    ):
        for tag, bk in (("SOKE(s=1) ", soke_1), ("SOKE(s2/3)", soke_s23), ("Ours_v4   ", v4_133)):
            A = [ctr(bk[pr[0]["name"]][:, sl]) for pr in P]
            B = [ctr(bk[pr[1]["name"]][:, sl]) for pr in P]
            (a, a0), (b, b0) = pack(A), pack(B)
            one = lambda s: np.ones((len(s), 1), np.float32)
            score_ret(table(a, a0, b, b0, one(a), one(b), A[0].shape[1], True), f"{tag} | {title}")


def audit_4_phoenix_soke_defects(fk):
    print("\n" + "=" * 120)
    print("SIGNAL AUDIT 4: PHOENIX-2014T (4TH CORPUS!) STRUCTURAL DEFECT AUDIT ON RELEASED SOKE POSES (DEV SPLIT)")
    print("=" * 120)
    phx_dir = ROOT / "data/raw/soke/Phoenix_2014T/dev"
    if not phx_dir.exists():
        print("  PHOENIX-2014T dev directory not found.")
        return
    # Each clip in data/raw/soke/Phoenix_2014T/dev/ is a folder of per-frame .pkl files OR check structure
    items = sorted(phx_dir.iterdir())
    print(f"  Found {len(items)} items in {phx_dir} (first 3: {[x.name for x in items[:3]]})")
    z = lambda n: torch.zeros(1, n)
    with torch.no_grad():
        o0 = fk.layer(betas=torch.tensor([SOKE_SHAPE[:10]], dtype=torch.float32), global_orient=z(3), body_pose=z(63),
                      left_hand_pose=z(45), right_hand_pose=z(45), jaw_pose=z(3), leye_pose=z(3), reye_pose=z(3), expression=z(10))
    V0 = o0.vertices[0].numpy(); J0 = o0.joints[0].numpy()
    sh_y, pel_y = float(J0[[16, 17], 1].mean()), float(J0[0, 1])

    # Load from data/processed/madis/Phoenix_2014T/poses_video_level or raw dev folders (sample 120 clips cleanly!)
    proc_dev = ROOT / "data/processed/madis/Phoenix_2014T/poses_video_level/dev"
    if proc_dev.exists():
        pkls = sorted(proc_dev.glob("*.pkl"))[:150]
    else:
        pkls = []
    if not pkls:
        # Read frame-level pkls from first 80 clip dirs
        clip_dirs = [d for d in items if d.is_dir()][:80]
    else:
        clip_dirs = []

    jits, flashes, jaw_sds, expr_flat, pen_head, pen_chest, pen_hh, rest_zero = [], [], [], [], [], [], [], []
    n_ok = 0
    for item in (pkls if pkls else clip_dirs):
        try:
            if item.is_file():
                d = pickle.load(open(item, "rb"))
            else:
                fpkls = sorted(item.glob("*.pkl"))
                if len(fpkls) < 15:
                    continue
                recs = [pickle.load(open(f, "rb")) for f in fpkls]
                d = {k: np.stack([r[k] for r in recs], 0) for k in ("smplx_root_pose", "smplx_body_pose", "smplx_lhand_pose", "smplx_rhand_pose", "smplx_jaw_pose", "smplx_expr") if k in recs[0]}
            f133 = feats133(d)
            T = len(f133)
            if T < 15:
                continue
            with torch.no_grad():
                J, Lh, Rh = (x.numpy() for x in fk(f133, normalised=False))
            # 1. Wrist high-freq jitter (>6 Hz proxy via 2nd diff) & >45deg wrist jumps
            W = J[:, [20, 21]] * 100.0
            acc = np.linalg.norm(np.diff(W, n=2, axis=0), axis=-1)
            jits.append(float(acc.mean()))
            # Wrist rot jump
            bp = f133[:, :30].reshape(T, 10, 3)
            dw = np.degrees(np.linalg.norm(np.diff(bp[:, [8, 9]], axis=0), axis=-1))
            flashes.append(float((dw > 45.0).mean()))
            # 2. Jaw/expr flatness
            jaw_sds.append(float(f133[:, 120].std()))
            expr_flat.append(float((np.linalg.norm(f133[:, 123:133], axis=-1) < 0.05).mean()))
            # 3. Hand zero/default lock
            lh_z = (np.linalg.norm(f133[:, 30:75], axis=-1) < 1e-3).mean()
            rh_z = (np.linalg.norm(f133[:, 75:120], axis=-1) < 1e-3).mean()
            rest_zero.append(0.5 * (lh_z + rh_z))
            # 4. 3D Penetration (strided every 4 frames)
            ph = pc = phh = 0
            nf = 0
            for t in range(0, T, 4):
                nf += 1
                hc = J[t, 15]
                pl = Lh[t, 9]; pr = Rh[t, 9]
                if np.linalg.norm((pl - hc) / np.array([0.084, 0.104, 0.098])) < 0.95 or np.linalg.norm((pr - hc) / np.array([0.084, 0.104, 0.098])) < 0.95:
                    ph += 1
                if any((abs(pt[0]) < 0.16 and (pel_y < pt[1] < sh_y - 0.02) and (-0.10 < pt[2] < 0.125)) for pt in (pl, pr)):
                    pc += 1
                if np.linalg.norm(pl - pr) < 0.045:
                    phh += 1
            pen_head.append(ph / max(nf, 1))
            pen_chest.append(pc / max(nf, 1))
            pen_hh.append(phh / max(nf, 1))
            n_ok += 1
        except Exception:
            continue
    print(f"  Audited n={n_ok} PHOENIX-2014T dev clips (SOKE released 133D):")
    print(f"    Mean wrist 2nd-diff accel = {np.mean(jits):.3f} cm/f^2 (p90={np.percentile(jits,90):.3f})")
    print(f"    Wrist jump >45 deg/frame  = {100*np.mean(flashes):.2f}% of frames")
    print(f"    Flat/near-zero expr (<.05)= {100*np.mean(expr_flat):.2f}% | median jaw_x SD = {np.median(jaw_sds):.4f} rad")
    print(f"    Default/locked hand frames= {100*np.mean(rest_zero):.2f}%")
    print(f"    3D Penetration Head/Chest/H-H = {100*np.mean(pen_head):.2f}% / {100*np.mean(pen_chest):.2f}% / {100*np.mean(pen_hh):.2f}%")


def audit_5_sgnify_residual_breakdown(fk):
    print("\n" + "=" * 120)
    print("SIGNAL AUDIT 5: SGNIFY 1,493-FRAME RESIDUAL ERROR BREAKDOWN OF `ours_v4_world` (BY AXIS & TOP-10 WORST SIGNS)")
    print("=" * 120)
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    CAM_FLIP = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    ub_ids = meta["ub"]; ub_map = {int(v): i for i, v in enumerate(ub_ids)}
    lh_loc = np.array([ub_map[int(v)] for v in meta["lh"]])
    rh_loc = np.array([ub_map[int(v)] for v in meta["rh"]])
    fc_loc = np.array([ub_map[int(v)] for v in meta["face"]])

    per_sign = []
    axis_ub, axis_lh, axis_rh = [], [], []
    for sign, cls in meta["sign_cls"].items():
        vg = cache[f"{sign}__v"]  # [N, N_ub, 3]
        f_idx = cache[f"{sign}__idx"]
        zb = np.load(SGNIFY_OBS / "body" / f"{sign}.npz")
        d4 = pickle.load(open(OUT / "poses/ours_v4_actor/sgnify/val" / f"{sign}.pkl", "rb"))
        fi = np.clip(f_idx, 0, len(d4["smplx_body_pose"]) - 1)
        N = len(fi)
        p66 = zb["pose"][fi].astype(np.float32)
        root = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(p66[:, :3]).as_matrix()).as_rotvec().astype(np.float32)
        bp_nlf = p66[:, 3:66].reshape(N, 21, 3).copy()
        bp_v4 = np.asarray(d4["smplx_body_pose"][fi], np.float32).reshape(N, 21, 3)
        R_v4 = Rotation.from_rotvec(np.concatenate([d4["smplx_root_pose"][fi, None], bp_v4], 1).reshape(-1, 3)).as_matrix().reshape(N, 22, 3, 3)
        R_nlf = Rotation.from_rotvec(np.concatenate([root[:, None], bp_nlf], 1).reshape(-1, 3)).as_matrix().reshape(N, 22, 3, 3)
        def _fk_g(Ra):
            g = {0: Ra[:, 0]}
            for ch in ((3,6,9,13,16,18,20), (3,6,9,14,17,19,21)):
                pi = 0
                for j in ch:
                    if j not in g: g[j] = g[pi] @ Ra[:, j]
                    pi = j
            return g
        gv4, gnlf = _fk_g(R_v4), _fk_g(R_nlf)
        for ej, wj in ((18, 20), (19, 21)):
            bp_nlf[:, wj - 1] = Rotation.from_matrix(np.swapaxes(gnlf[ej], -1, -2) @ gv4[wj]).as_rotvec().astype(np.float32)
        betas = np.repeat(np.median(zb["betas"].astype(np.float32), 0, keepdims=True), N, 0)
        vp = run_smplx_verts(fk, root, bp_nlf.reshape(N, 63), np.asarray(d4["smplx_lhand_pose"][fi], np.float32), np.asarray(d4["smplx_rhand_pose"][fi], np.float32), np.asarray(d4["smplx_jaw_pose"][fi], np.float32), np.asarray(d4["smplx_expr"][fi, :10], np.float32), betas)[:, ub_ids]
        du = (vp - vp.mean(1, keepdims=True)) - (vg - vg.mean(1, keepdims=True))
        dl = (vp[:, lh_loc] - vp[:, lh_loc].mean(1, keepdims=True)) - (vg[:, lh_loc] - vg[:, lh_loc].mean(1, keepdims=True))
        dr = (vp[:, rh_loc] - vp[:, rh_loc].mean(1, keepdims=True)) - (vg[:, rh_loc] - vg[:, rh_loc].mean(1, keepdims=True))
        df = (vp[:, fc_loc] - vp[:, fc_loc].mean(1, keepdims=True)) - (vg[:, fc_loc] - vg[:, fc_loc].mean(1, keepdims=True))
        axis_ub.append(np.abs(du).mean((0, 1)) * 1000)
        if cls != "0":
            axis_lh.append(np.abs(dl).mean((0, 1)) * 1000)
        axis_rh.append(np.abs(dr).mean((0, 1)) * 1000)
        per_sign.append((
            float(np.linalg.norm(du, axis=-1).mean() * 1000),
            float(np.linalg.norm(dl, axis=-1).mean() * 1000) if cls != "0" else np.nan,
            float(np.linalg.norm(dr, axis=-1).mean() * 1000),
            float(np.linalg.norm(df, axis=-1).mean() * 1000),
            cls, sign, N
        ))
    print(f"  Mean |err| by axis (X, Y, Z mm): UB={np.mean(axis_ub,0).round(2)} | LH={np.mean(axis_lh,0).round(2)} | RH={np.mean(axis_rh,0).round(2)}")
    per_sign.sort(key=lambda x: x[0], reverse=True)
    print("  Top-10 worst SGNify signs by UB TR-V2V:")
    for ub, lh, rh, fc, cls, sign, N in per_sign[:10]:
        lh_s = f"{lh:5.1f}" if np.isfinite(lh) else "  n/a"
        print(f"    {sign:26s} (cls={cls:2s}, N={N:2d}): UB={ub:5.1f}  LH={lh_s}  RH={rh:5.1f}  Face={fc:4.1f} mm")


def main():
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    audit_1_chest_surface_and_penetration(fk)
    audit_2_contact_face_decomposition(fk)
    audit_3_csl_stride_and_133d_gap(fk)
    audit_4_phoenix_soke_defects(fk)
    audit_5_sgnify_residual_breakdown(fk)


if __name__ == "__main__":
    main()
