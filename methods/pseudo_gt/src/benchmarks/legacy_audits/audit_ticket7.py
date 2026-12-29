"""Evaluate Ticket 7 (Phiếu 7): GVHMR (temporal video 3D HMR) standalone & fused with NLF-L on How2Sign val + SGNify Vicon. (CPU)"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_sgnify import GT_CACHE, SGNIFY_OBS, eval_source_sgnify  # noqa: E402
from against_two_cameras import COCO, SMPLX, lay, names, reference  # noqa: E402
from audit_ticket4 import bootstrap_diff_explained, extract_detailed_tracks, summarize_tracks  # noqa: E402
from clips import OUT, how2sign_signer  # noqa: E402

VAL = OUT / "observations/how2sign/val"
BAD = "3HCjTYIijec_9-2-rgb_front"


def load_gvhmr_j7(base_dir, cid, n_target=None):
    p = base_dir / "gvhmr" / f"{cid}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    j7 = z["joints7"].astype(float)
    step = int(z["step"]) if "step" in z else 1
    if n_target is not None and (step > 1 or len(j7) != n_target):
        src_t = np.arange(len(j7), dtype=float) * step
        dst_t = np.clip(np.arange(n_target, dtype=float), 0, src_t[-1])
        out = np.empty((n_target, 7, 3), float)
        for k in range(7):
            for c in range(3):
                out[:, k, c] = np.interp(dst_t, src_t, j7[:, k, c])
        j7 = out
    return j7


def main():
    val_clips = names()
    vid_map = {c["name"]: c["signer"] for c in val_clips}
    models = {k: [] for k in ("nlf_l", "gvhmr", "avg_nlf_gvhmr", "fuse_full_s0_step3")}
    models_seen = {k: [] for k in models}
    loso_rows = []
    dis_err = []

    for c in val_clips:
        cid = c["name"]
        if cid == BAD:
            continue
        s_id = how2sign_signer(cid)
        zb = np.load(VAL / "body" / f"{cid}.npz")
        jb = zb["joints"].astype(float)
        Xn = np.concatenate([jb[:, SMPLX[:6]], jb[:, 23:25].mean(1, keepdims=True)], 1)
        Xg = load_gvhmr_j7(VAL, cid, len(Xn))
        if Xg is None:
            continue
        # Ensure identical axis sign between GVHMR and NLF-L (y down, z away)
        if np.median(Xg[:, 6, 1] - Xg[:, :2, 1].mean(1)) * np.median(Xn[:, 6, 1] - Xn[:, :2, 1].mean(1)) < 0:
            Xg = Xg * np.array([1.0, -1.0, -1.0])
        # Simple 50/50 scale-matched average (after shoulder-mid centering & arm-length normalization)
        arm = lambda a: np.median(np.linalg.norm(a[:, 2] - a[:, 0], axis=-1) + np.linalg.norm(a[:, 4] - a[:, 2], axis=-1))
        Xn_c = (Xn - Xn[:, :2].mean(1, keepdims=True)) / max(arm(Xn), 0.1) * 0.53
        Xg_c = (Xg - Xg[:, :2].mean(1, keepdims=True)) / max(arm(Xg), 0.1) * 0.53
        Xavg = 0.5 * (Xn_c + Xg_c)
        Xf = np.load(VAL / "fuse_full_s0_step3" / f"{cid}.npz")["points"][:, COCO].astype(float) if (VAL / "fuse_full_s0_step3" / f"{cid}.npz").exists() else Xn

        dst = models if s_id in (1, 2, 3) else models_seen
        for k, X in [("nlf_l", Xn), ("gvhmr", Xg), ("avg_nlf_gvhmr", Xavg), ("fuse_full_s0_step3", Xf)]:
            tr, _ = extract_detailed_tracks(cid, X, np.arange(len(X)))
            dst[k].extend(tr)

        # Collect paired signals for partial_r, LOSO, and cross-model 3D disagreement!
        if s_id in (1, 2, 3):
            f_idx, Y, ok = reference(cid)
            if len(f_idx) < 30 or ok.mean() < 0.3:
                continue
            Xn_sg = savgol_filter(Xn, min(11, len(Xn) - (1 - len(Xn) % 2)), 2, axis=0) if len(Xn) >= 11 else Xn
            An = lay(Xn[f_idx], Y, ok.astype(float))
            Ans = lay(Xn_sg[f_idx], Y, ok.astype(float))
            Ag = lay(Xg[f_idx], Y, ok.astype(float))
            Aavg = lay(Xavg[f_idx], Y, ok.astype(float))
            Af = lay(Xf[f_idx], Y, ok.astype(float))
            both = ok[:, :2].all(1)
            for si, (wi, ei) in enumerate([(4, 2), (5, 3)]):
                m = ok[:, wi] & both
                if m.sum() <= 24:
                    continue
                c_ = lambda a, q: (lambda v: v - v.mean())((a - a[:, :2].mean(1, keepdims=True))[m, q, 2])
                yr = c_(Y, wi)
                loso_rows.append(dict(
                    s=s_id, side=si, y=yr,
                    nlf=c_(An, wi), nlf_sg=c_(Ans, wi), nlf_e=c_(Ans, ei),
                    gvhmr=c_(Ag, wi), gvhmr_e=c_(Ag, ei), fuse=c_(Af, wi),
                ))
                # Cross-model 3D depth disagreement |z_nlf - z_gvhmr| vs true error of average!
                zn = (An - An[:, :2].mean(1, keepdims=True))[m, wi, 2]
                zg = (Ag - Ag[:, :2].mean(1, keepdims=True))[m, wi, 2]
                zav = (Aavg - Aavg[:, :2].mean(1, keepdims=True))[m, wi, 2]
                zref = (Y - Y[:, :2].mean(1, keepdims=True))[m, wi, 2]
                dis_err.append((np.abs(zn - zg) * 100.0, np.abs(zav - zref) * 100.0, np.abs(zn - zref) * 100.0))

    print("=" * 116)
    print("TICKET 7 (HOW2SIGN VAL UNSEEN 1-3 CLEAN 127 TRACKS & SEEN 5,8) — GVHMR vs NLF-L")
    print("=" * 116)
    for mname in ("nlf_l", "gvhmr", "avg_nlf_gvhmr", "fuse_full_s0_step3"):
        s = summarize_tracks(models[mname], "wrist")
        se = summarize_tracks(models[mname], "elbow")
        ss = summarize_tracks(models_seen[mname], "wrist")
        sl = summarize_tracks([r for r in models[mname] if r["side"] == "left_near"], "wrist")["depth"]
        sr = summarize_tracks([r for r in models[mname] if r["side"] == "right_far"], "wrist")["depth"]
        d = s["depth"]
        xy = np.sqrt(0.5 * (s["across"]["rmse"] ** 2 + s["up"]["rmse"] ** 2))
        print(f"  {mname:20s} ({s['n_tracks']:3d}t): r={d['r_med']:.2f}/{d['r_pool']:.2f} expl={d['expl']:+.3f} (expl*={d['expl_scaled']:+.3f}, sl={d['slope']:.2f}) "
              f"[L={sl['expl']:+.3f} R={sr['expl']:+.3f}] | Elb={se['depth']['expl']:+.3f} XY={xy:.2f} 3D={s['err3d']:.2f} | Seen={ss['depth']['expl']:+.3f}")

    for a, b in [("gvhmr", "nlf_l"), ("avg_nlf_gvhmr", "nlf_l"), ("avg_nlf_gvhmr", "gvhmr")]:
        res = bootstrap_diff_explained(models[a], models[b], vid_map, "wrist")
        print(f"  Bootstrap {a:14s} - {b:10s}: {res['a']:+.3f} - {res['b']:+.3f} = {res['diff']:+.3f}  95% CI [{res['ci95'][0]:+.3f}, {res['ci95'][1]:+.3f}]")

    # Orthogonal signal check & LOSO
    print("\n=== ORTHOGONAL SIGNAL & STRICT LOSO (UNSEEN 1-3, 127 TRACKS) ===")
    y_all = np.concatenate([t["y"] for t in loso_rows])
    s_all = np.concatenate([np.full(len(t["y"]), t["side"]) for t in loso_rows])
    nsg = np.concatenate([t["nlf_sg"] for t in loso_rows])
    gv = np.concatenate([t["gvhmr"] for t in loso_rows])
    by = np.dot(y_all, nsg) / np.dot(nsg, nsg)
    bg = np.dot(gv, nsg) / np.dot(nsg, nsg)
    pr_g = np.corrcoef(y_all - by * nsg, gv - bg * nsg)[0, 1]
    pr_gl = np.corrcoef((y_all - by * nsg)[s_all == 0], (gv - bg * nsg)[s_all == 0])[0, 1]
    pr_gr = np.corrcoef((y_all - by * nsg)[s_all == 1], (gv - bg * nsg)[s_all == 1])[0, 1]
    print(f"  partial_r(gvhmr_z, ref_z | nlf_sg) = {pr_g:+.3f} (L={pr_gl:+.3f}, R={pr_gr:+.3f})")

    # Cross-model 3D disagreement as depth uncertainty predictor!
    dis = np.concatenate([x[0] for x in dis_err])
    e_avg = np.concatenate([x[1] for x in dis_err])
    e_nlf = np.concatenate([x[2] for x in dis_err])
    print(f"  Cross-model 3D disagreement |z_nlf - z_gvhmr|: corr with |e_avg|={np.corrcoef(dis, e_avg)[0,1]:+.3f}, corr with |e_nlf|={np.corrcoef(dis, e_nlf)[0,1]:+.3f}")

    for keys, lbl in [
        (["nlf_sg"], "NLF-L SG alone (calibrated)"),
        (["gvhmr"], "GVHMR alone (calibrated)"),
        (["nlf_sg", "gvhmr"], "NLF-L SG + GVHMR"),
        (["nlf_sg", "nlf_e", "gvhmr", "gvhmr_e"], "NLF-L + GVHMR (wrist+elbow)"),
        (["fuse", "gvhmr", "gvhmr_e"], "FuseLifter(NLF+2D) + GVHMR"),
    ]:
        P, Y, S = [], [], []
        for ts in (1, 2, 3):
            tr = [t for t in loso_rows if t["s"] != ts]
            te = [t for t in loso_rows if t["s"] == ts]
            Xtr = np.vstack([np.column_stack([t[k] for k in keys]) for t in tr])
            ytr = np.concatenate([t["y"] for t in tr])
            w = np.linalg.solve(Xtr.T @ Xtr + 0.01 * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
            for t in te:
                P.append(np.column_stack([t[k] for k in keys]) @ w)
                Y.append(t["y"])
                S.append(np.full(len(t["y"]), t["side"]))
        P, Y, S = np.concatenate(P), np.concatenate(Y), np.concatenate(S)
        ex = 1 - ((Y - P) ** 2).mean() / (Y ** 2).mean()
        exL = 1 - ((Y[S == 0] - P[S == 0]) ** 2).mean() / (Y[S == 0] ** 2).mean()
        exR = 1 - ((Y[S == 1] - P[S == 1]) ** 2).mean() / (Y[S == 1] ** 2).mean()
        print(f"  LOSO {lbl:32s}: r={np.corrcoef(Y, P)[0,1]:.3f} expl={ex:+.3f} (L={exL:+.3f} R={exR:+.3f})")

    if GT_CACHE.exists() and (SGNIFY_OBS / "gvhmr").exists():
        print("\n=== SGNIFY VICON 54-CAMERA MOCAP — GVHMR ===")
        gt = np.load(GT_CACHE, allow_pickle=True)
        eval_source_sgnify(gt, "GVHMR (temporal video HMR, zero-shot DGS)", lambda s: load_gvhmr_j7(SGNIFY_OBS, s), central_only=True)


if __name__ == "__main__":
    main()
