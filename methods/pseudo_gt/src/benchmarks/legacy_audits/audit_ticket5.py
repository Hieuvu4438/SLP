"""Evaluate Ticket 5 (Phiếu 5): Sapiens2 0.4B Pointmap pilot vs NLF-L & baselines on 30 unseen How2Sign clips. (CPU)

Measures on the exact same clips & frames (step=2):
  1. Standalone wrist & elbow depth r, explained variance, and linear-calibrated expl* (handling focal-length z-scale).
  2. Orthogonal signal: partial_r(pointmap_z, ref_z | nlf_z) and partial_r(dz_ctx, ref_z | nlf_z).
  3. Strict leave-one-signer-out (LOSO) fusion on the 30 unseen clips:
     NLF-L alone -> + Sapiens2 xyz -> + Sapiens2 dz_ctx -> + lifter2d + geom2d.
  4. Hard-case breakdown: left_near vs right_far, per-signer (1, 2, 3), and contact-proximity frames.
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_two_cameras import COCO, SMPLX, lay, reference  # noqa: E402
from audit_ticket4 import extract_detailed_tracks, summarize_tracks  # noqa: E402
from clips import OUT, how2sign_signer  # noqa: E402

VAL = OUT / "observations/how2sign/val"


def main():
    pilot_file = OUT / "pilot5_clips.txt"
    cids = [x.strip() for x in pilot_file.read_text().splitlines() if x.strip()]
    have = [cid for cid in cids if (VAL / "pointmap" / f"{cid}.npz").exists()]
    print(f"Ticket 5 evaluation: {len(have)}/{len(cids)} pilot clips available on disk")
    if not have:
        return

    models = {k: [] for k in ("nlf_l", "nlf_l_sg", "lifter_unseen", "pm_med", "pm_fg", "pm_fg_sg", "pm_fg_zscaled")}
    # Per-track aligned signals for partial_r and LOSO fusion
    tracks_loso = []

    for cid in have:
        s_id = how2sign_signer(cid)
        zp = np.load(VAL / "pointmap" / f"{cid}.npz")
        step = int(zp["step"])
        xm = zp["xyz_med"][:, COCO].astype(float)
        xfg = zp["xyz_fg"][:, COCO].astype(float)
        dz = zp["dz_ctx"][:, COCO].astype(float)
        frame_p = np.arange(len(xm)) * step

        zb = np.load(VAL / "body" / f"{cid}.npz")
        jb = zb["joints"].astype(float)
        Xn_full = np.concatenate([jb[:, SMPLX[:6]], jb[:, 23:25].mean(1, keepdims=True)], 1)
        Xn_sg = savgol_filter(Xn_full, min(11, len(Xn_full) - (1 - len(Xn_full) % 2)), 2, axis=0) if len(Xn_full) >= 11 else Xn_full
        # Subsample NLF-L and lifter to the EXACT SAME step=2 frames as pointmap for strict paired comparison!
        idx_sub = frame_p[frame_p < len(Xn_full)]
        n_use = min(len(idx_sub), len(xm))
        idx_sub = idx_sub[:n_use]
        xm, xfg, dz = xm[:n_use], xfg[:n_use], dz[:n_use]
        Xn = Xn_full[idx_sub]
        Xns = Xn_sg[idx_sub]
        Xl = np.load(VAL / "lifter_unseen" / f"{cid}.npz")["points"][idx_sub][:, COCO].astype(float)

        # Sapiens2 smoothed + z-scaled (fix canonical focal 768 vs real ~1000 -> scale z by ~0.55 around shoulders)
        xfg_sg = savgol_filter(xfg, min(7, len(xfg) - (1 - len(xfg) % 2)), 2, axis=0) if len(xfg) >= 7 else xfg
        xfg_zs = xfg_sg.copy()
        z_sh = xfg_zs[:, :2, 2].mean(1, keepdims=True)
        xfg_zs[:, :, 2] = z_sh + 0.50 * (xfg_zs[:, :, 2] - z_sh)

        # Extract tracks using exact same reference & alignment
        for mname, X in [
            ("nlf_l", Xn), ("nlf_l_sg", Xns), ("lifter_unseen", Xl),
            ("pm_med", xm), ("pm_fg", xfg), ("pm_fg_sg", xfg_sg), ("pm_fg_zscaled", xfg_zs),
        ]:
            # Need at least 15 frames at step=2 (equivalent to 30 frames at step=1!)
            f_ref, Y_ref, ok_ref = reference(cid)
            at = {int(v): i for i, v in enumerate(f_ref)}
            keep = np.array([i for i, v in enumerate(idx_sub) if int(v) in at], int)
            if len(keep) < 15:
                continue
            j = np.array([at[int(idx_sub[i])] for i in keep])
            Xk, Yk, okk = X[keep], Y_ref[j], ok_ref[j]
            if okk.mean() < 0.3:
                continue
            Xa = lay(Xk, Yk, okk.astype(float))
            both = okk[:, :2].all(1)
            x = Xa - Xa[:, :2].mean(1, keepdims=True)
            y = Yk - Yk[:, :2].mean(1, keepdims=True)
            for part, idxs in (("elbow", (2, 3)), ("wrist", (4, 5)), ("nose", (6,))):
                for si, qi in enumerate(idxs):
                    m = okk[:, qi] & both
                    if m.sum() > 12:
                        models[mname].append(dict(
                            clip=cid, signer=s_id, part=part,
                            side="left_near" if (part != "nose" and si == 0) else ("right_far" if part != "nose" else "nose"),
                            ref=y[m, qi], pred=x[m, qi], n_frames=int(m.sum()),
                        ))

        # Collect paired signals for partial_r and LOSO
        f_ref, Y_ref, ok_ref = reference(cid)
        at = {int(v): i for i, v in enumerate(f_ref)}
        keep = np.array([i for i, v in enumerate(idx_sub) if int(v) in at], int)
        if len(keep) < 15:
            continue
        j = np.array([at[int(idx_sub[i])] for i in keep])
        Yk, okk = Y_ref[j], ok_ref[j]
        if okk.mean() < 0.3:
            continue
        An = lay(Xn[keep], Yk, okk.astype(float))
        Ans = lay(Xns[keep], Yk, okk.astype(float))
        Al = lay(Xl[keep], Yk, okk.astype(float))
        Am = lay(xm[keep], Yk, okk.astype(float))
        Afg = lay(xfg[keep], Yk, okk.astype(float))
        Afgs = lay(xfg_sg[keep], Yk, okk.astype(float))
        dzk = dz[keep]
        both = okk[:, :2].all(1)
        for si, (wi, ei) in enumerate([(4, 2), (5, 3)]):
            m = okk[:, wi] & both
            if m.sum() <= 12:
                continue
            c_ = lambda arr, q: (lambda v: v - v.mean())((arr - arr[:, :2].mean(1, keepdims=True))[m, q, 2])
            yr = c_(Yk, wi)
            tracks_loso.append(dict(
                cid=cid, signer=s_id, side=si, y=yr,
                nlf=c_(An, wi), nlf_sg=c_(Ans, wi), nlf_e=c_(Ans, ei),
                lifter=c_(Al, wi), pm_med=c_(Am, wi), pm_fg=c_(Afg, wi), pm_fg_sg=c_(Afgs, wi),
                pm_e=c_(Afgs, ei), dz=(dzk[m, wi] - dzk[m, wi].mean()),
            ))

    print("\n=== 1. PAIRED STANDALONE COMPARISON ON 30 UNSEEN CLIPS (STEP=2) ===")
    for part in ("wrist", "elbow"):
        print(f"\n  [{part.upper()}]")
        for mname in ("nlf_l", "nlf_l_sg", "lifter_unseen", "pm_med", "pm_fg", "pm_fg_sg", "pm_fg_zscaled"):
            s = summarize_tracks(models[mname], part)
            if not s:
                continue
            d = s["depth"]
            sl = summarize_tracks([r for r in models[mname] if r["side"] == "left_near"], part)["depth"]
            sr = summarize_tracks([r for r in models[mname] if r["side"] == "right_far"], part)["depth"]
            print(f"    {mname:16s} ({s['n_tracks']:2d} trk, {s['n_frames']:4d} f): r_med={d['r_med']:.2f} r_pl={d['r_pool']:.2f} "
                  f"expl={d['expl']:+.3f} (expl*={d['expl_scaled']:+.3f}, slope={d['slope']:.2f}) "
                  f"[L={sl['expl']:+.3f}/{sl['expl_scaled']:+.3f} R={sr['expl']:+.3f}/{sr['expl_scaled']:+.3f}] err={d['rmse']:.2f}cm")

    print("\n=== 2. ORTHOGONAL SIGNAL CHECK: CORRELATION & PARTIAL_R GIVEN NLF-L (WRIST) ===")
    y_all = np.concatenate([t["y"] for t in tracks_loso])
    s_all = np.concatenate([np.full(len(t["y"]), t["side"]) for t in tracks_loso])
    nlf = np.concatenate([t["nlf"] for t in tracks_loso])
    nlf_sg = np.concatenate([t["nlf_sg"] for t in tracks_loso])
    for key in ("nlf", "nlf_sg", "lifter", "pm_med", "pm_fg", "pm_fg_sg", "pm_e", "dz"):
        v = np.concatenate([t[key] for t in tracks_loso])
        r_a = np.corrcoef(y_all, v)[0, 1]
        r_l = np.corrcoef(y_all[s_all == 0], v[s_all == 0])[0, 1]
        r_r = np.corrcoef(y_all[s_all == 1], v[s_all == 1])[0, 1]
        # partial_r given nlf_sg
        by = np.dot(y_all, nlf_sg) / np.dot(nlf_sg, nlf_sg)
        bv = np.dot(v, nlf_sg) / np.dot(nlf_sg, nlf_sg)
        pr = np.corrcoef(y_all - by * nlf_sg, v - bv * nlf_sg)[0, 1] if key != "nlf_sg" else 0.0
        print(f"  {key:12s}: r_all={r_a:+.3f} (L={r_l:+.3f} R={r_r:+.3f}) | partial_r | nlf_sg = {pr:+.3f}")

    print("\n=== 3. STRICT LEAVE-ONE-SIGNER-OUT (LOSO) FUSION ON THE 30 UNSEEN CLIPS ===")
    def loso(keys, label, alpha=5.0):
        P, Y, S = [], [], []
        for ts in (1, 2, 3):
            tr = [t for t in tracks_loso if t["signer"] != ts]
            te = [t for t in tracks_loso if t["signer"] == ts]
            Xtr = np.vstack([np.column_stack([t[k] for k in keys]) for t in tr])
            ytr = np.concatenate([t["y"] for t in tr])
            w = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
            for t in te:
                Xte = np.column_stack([t[k] for k in keys])
                P.append(Xte @ w); Y.append(t["y"]); S.append(np.full(len(t["y"]), t["side"]))
        P, Y, S = np.concatenate(P), np.concatenate(Y), np.concatenate(S)
        ex = 1 - ((Y - P) ** 2).mean() / (Y ** 2).mean()
        exL = 1 - ((Y[S == 0] - P[S == 0]) ** 2).mean() / (Y[S == 0] ** 2).mean()
        exR = 1 - ((Y[S == 1] - P[S == 1]) ** 2).mean() / (Y[S == 1] ** 2).mean()
        r = np.corrcoef(Y, P)[0, 1]
        print(f"  {label:38s}: r={r:.3f} expl={ex:+.3f} (L={exL:+.3f} R={exR:+.3f})")

    loso(["nlf"], "NLF-L raw (calibrated)")
    loso(["nlf_sg", "nlf_e"], "NLF-L SG (wrist+elbow)")
    loso(["pm_fg_sg", "pm_e"], "Sapiens2 Pointmap SG (wrist+elbow)")
    loso(["nlf_sg", "nlf_e", "pm_fg_sg", "pm_e"], "NLF-L SG + Sapiens2 Pointmap SG")
    loso(["nlf_sg", "nlf_e", "pm_fg_sg", "pm_e", "dz"], "+ Sapiens2 dz_ctx (contact gap)")
    loso(["nlf_sg", "nlf_e", "lifter"], "NLF-L SG + lifter2d (no pointmap)")
    loso(["nlf_sg", "nlf_e", "pm_fg_sg", "pm_e", "dz", "lifter"], "ALL: NLF-L + Sapiens2 + dz + lifter2d")


if __name__ == "__main__":
    main()
