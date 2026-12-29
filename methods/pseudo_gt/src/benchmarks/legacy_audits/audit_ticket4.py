"""Comprehensive CPU audit for Ticket 4 (Phiếu 4) and chain2 artifacts.

Preserves the exact metric definitions of against_two_cameras.py while adding:
  1. Artifact integrity check (IDs, shapes, NaN/Inf, frame counts, masks, coverage).
  2. Signer & source-video census in train/val two_camera, PCA basis leakage check, and shuffled pairing check.
  3. Paired comparison on identical clips/tracks/frames for all baselines & Ticket 4 models, split by:
     - unseen signers (1, 2, 3)
     - seen signers (5, 8)
     - per individual signer (1, 2, 3, 5, 8)
     - near hand (left, near side cam) vs far hand (right, far from side cam)
  4. Paired differences + cluster bootstrap CIs (clustered by source video).
  5. Variance decomposition (r, r^2, slope/amplitude ratio, explained variance, RMSE, 3D error).
  6. Uncertainty (doubt) calibration on unseen vs seen signers for lifters and NLF-L.
  7. Sensitivity checks: time lag (-2..+2), similarity alignment sensitivity (without nose / NLF-L real nose vertex/joint check).
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_two_cameras import COCO, LEAST, REF, SMPLX, lay, names, reference, tracks  # noqa: E402
from clips import OUT, corpus, how2sign_signer  # noqa: E402

VAL_OBS = OUT / "observations/how2sign/val"
TRAIN_OBS = OUT / "observations/how2sign/train"


def check_artifacts():
    print("=" * 80)
    print("1. ARTIFACT INTEGRITY & COVERAGE (chain2)")
    print("=" * 80)
    folders = [
        "two_camera", "points", "features", "body", "hands1",
        "lifter_unseen", "lifter_see_unseen", "lifter_see_unseen_blind", "lifter_see_unseen_shuffled",
    ]
    id_sets = {}
    for f in folders:
        p = VAL_OBS / f
        if f == "features":
            files = sorted(p.glob("*.npy"))
        else:
            files = sorted(x for x in p.glob("*.npz"))
        id_sets[f] = {x.stem for x in files}
        bad = 0
        shapes = Counter()
        for x in files:
            try:
                if f == "features":
                    arr = np.load(x)
                    if not np.isfinite(arr).all():
                        bad += 1
                    shapes[arr.shape[1:]] += 1
                else:
                    z = np.load(x)
                    key = "points" if "points" in z else ("joints" if "joints" in z else "pose")
                    arr = z[key]
                    if not np.isfinite(arr).all():
                        bad += 1
                    shapes[arr.shape[1:]] += 1
            except Exception as e:
                bad += 1
                print(f"  ERROR reading {x}: {e}")
        print(f"  val/{f:28s}: {len(files):4d} files | non-finite/err={bad} | tail shapes={dict(shapes)}")

    common = set.intersection(*(id_sets[f] for f in folders))
    print(f"  Common IDs across all 9 val folders: {len(common)} (two_camera has {len(id_sets['two_camera'])})")

    # Check frame length agreement across common IDs
    len_mismatch = []
    for cid in sorted(common):
        lp = len(np.load(VAL_OBS / "points" / f"{cid}.npz")["points"])
        lf = len(np.load(VAL_OBS / "features" / f"{cid}.npy"))
        lb = len(np.load(VAL_OBS / "body" / f"{cid}.npz")["joints"])
        lh = len(np.load(VAL_OBS / "hands1" / f"{cid}.npz")["xyz"])
        ls = len(np.load(VAL_OBS / "lifter_see_unseen" / f"{cid}.npz")["points"])
        tc_max = int(np.load(VAL_OBS / "two_camera" / f"{cid}.npz")["frame"].max())
        if not (lp == lf == lb == lh == ls) or tc_max >= lp:
            len_mismatch.append((cid, lp, lf, lb, lh, ls, tc_max))
    print(f"  Frame length mismatches across common IDs: {len(len_mismatch)}")
    if len_mismatch:
        print("   examples:", len_mismatch[:5])

    # Check model info.json
    for m in ("lifter_unseen", "lifter_see_unseen", "lifter_see_unseen_shuffled"):
        info = json.loads((OUT / "models" / m / "info.json").read_text())
        print(f"  model/{m:28s}: {info}")


def check_signers_and_controls():
    print("\n" + "=" * 80)
    print("2. SIGNER CENSUS, PCA BASIS LEAKAGE, AND SHUFFLED/BLIND MECHANICS")
    print("=" * 80)

    # Train two_camera signers (and what lifter.load() keeps: len(frame) >= 32)
    train_tc = sorted((TRAIN_OBS / "two_camera").glob("*.npz"))
    tr_all = Counter()
    tr_ge32 = Counter()
    tr_frames_ge32 = Counter()
    tr_vids = {}
    all_train_corpus = {c["name"]: c["signer"] for c in corpus("how2sign", "train")}
    for f in train_tc:
        s = how2sign_signer(f.stem)
        tr_all[s] += 1
        n = len(np.load(f)["frame"])
        if n >= 32:
            tr_ge32[s] += 1
            tr_frames_ge32[s] += n
            tr_vids.setdefault(s, set()).add(all_train_corpus.get(f.stem, "?"))
    print("  Train two_camera clips (all / >=32f / frames>=32 / videos):")
    for s in sorted(tr_all):
        in_unseen_train = s not in (1, 2, 3)
        print(f"    signer {s:2d} (used in unseen-train={str(in_unseen_train):5s}): {tr_all[s]:4d} / {tr_ge32[s]:4d} clips | {tr_frames_ge32[s]:7d} frames | {len(tr_vids.get(s, ())):3d} videos")
    used_clips = sum(v for k, v in tr_ge32.items() if k not in (1, 2, 3))
    used_frames = sum(v for k, v in tr_frames_ge32.items() if k not in (1, 2, 3))
    print(f"  Total unseen-train clips (>=32f, excl 1,2,3): {used_clips} clips, {used_frames} frames")

    # Reproduce PCA basis() clip selection from observe_features.py
    C_train = [c for c in corpus("how2sign", "train") if (TRAIN_OBS / "two_camera" / f"{c['name']}.npz").exists()]
    idx150 = np.random.default_rng(0).permutation(len(C_train))[:150]
    pca_signers = Counter(how2sign_signer(C_train[i]["name"]) for i in idx150)
    pca_123 = sum(pca_signers[s] for s in (1, 2, 3))
    print(f"  PCA basis() 150-clip sample signer counts: {dict(sorted(pca_signers.items()))}")
    print(f"    -> LEAKAGE CHECK: {pca_123}/150 ({100*pca_123/150:.1f}%) clips in PCA basis belong to 'unseen' signers 1-3!")

    # Val two_camera signers, videos, clips, frames
    val_clips = names()
    val_s_clips = Counter()
    val_s_vids = {}
    val_s_frames = Counter()
    for c in val_clips:
        s = how2sign_signer(c["name"])
        val_s_clips[s] += 1
        val_s_vids.setdefault(s, set()).add(c["signer"])
        val_s_frames[s] += len(np.load(REF / f"{c['name']}.npz")["frame"])
    print("  Val two_camera census (signer: clips | source videos | synced frames):")
    for s in sorted(val_s_clips):
        grp = "unseen(1-3)" if s in (1, 2, 3) else "seen(5,8)"
        print(f"    signer {s:2d} [{grp:11s}]: {val_s_clips[s]:3d} clips | {len(val_s_vids[s]):2d} videos | {val_s_frames[s]:5d} frames")
    print(f"  Val total: {len(val_s_clips)} signers, {sum(len(v) for v in val_s_vids.values())} videos, {len(val_clips)} clips, {sum(val_s_frames.values())} frames")

    # Check shuffled apply() pairing in lifter.py
    F_ = sorted((VAL_OBS / "points").glob("*.npz"))
    F_ = [f for f in F_ if (VAL_OBS / "features" / f"{f.stem}.npy").exists()]
    val_vid_map = {c["name"]: c["signer"] for c in val_clips}
    same_signer = same_video = 0
    for i, f in enumerate(F_):
        prev = F_[i - 1]
        if how2sign_signer(f.stem) == how2sign_signer(prev.stem):
            same_signer += 1
        if val_vid_map.get(f.stem) == val_vid_map.get(prev.stem):
            same_video += 1
    print(f"  Shuffled apply() F_[i-1] pairing on {len(F_)} val clips: same_signer={same_signer}/{len(F_)} ({100*same_signer/len(F_):.1f}%), same_source_video={same_video}/{len(F_)} ({100*same_video/len(F_):.1f}%)")


def extract_detailed_tracks(name, X, frame, doubt=None, given=None, align_idx=None, lag_shift=0):
    """Same geometry as against_two_cameras.tracks, plus metadata (clip, signer, video, side, frames, doubt)."""
    f, Y, ok = reference(name)
    at = {int(v): i for i, v in enumerate(f)}
    keep = np.array([i for i, v in enumerate(frame) if int(v + lag_shift) in at and (given is None or given[i])], int)
    if len(keep) < 30:
        return [], dict(status="few_synced_frames", n_sync=len(keep))
    j = np.array([at[int(frame[i] + lag_shift)] for i in keep])
    Xk, Yk, okk = X[keep], Y[j], ok[j]
    dk = doubt[keep] if doubt is not None else None
    if okk.mean() < 0.3:
        return [], dict(status="low_ref_ok", ok_mean=float(okk.mean()))

    if align_idx is None:
        Xa = lay(Xk, Yk, okk.astype(float))
        # scale factor of lay for doubt scaling
        w = okk.astype(float) / okk.sum()
        mx, my = (w[..., None] * Xk).sum((0, 1)), (w[..., None] * Yk).sum((0, 1))
        A, B = (Xk - mx) * np.sqrt(w[..., None]), (Yk - my) * np.sqrt(w[..., None])
        U, S, V = np.linalg.svd(A.reshape(-1, 3).T @ B.reshape(-1, 3))
        d = np.array([1, 1, np.sign(np.linalg.det(U @ V))])
        scale = float((S * d).sum() / (A**2).sum())
    else:
        sub_ok = okk[:, align_idx].astype(float)
        if sub_ok.sum() < 10:
            return [], dict(status="low_align_ok")
        w = sub_ok / sub_ok.sum()
        mx = (w[..., None] * Xk[:, align_idx]).sum((0, 1))
        my = (w[..., None] * Yk[:, align_idx]).sum((0, 1))
        A = (Xk[:, align_idx] - mx) * np.sqrt(w[..., None])
        B = (Yk[:, align_idx] - my) * np.sqrt(w[..., None])
        U, S, V = np.linalg.svd(A.reshape(-1, 3).T @ B.reshape(-1, 3))
        d = np.array([1, 1, np.sign(np.linalg.det(U @ V))])
        R = (U * d) @ V
        scale = float((S * d).sum() / (A**2).sum())
        Xa = ((Xk - mx) @ R) * scale + my

    both = okk[:, :2].all(1)
    x = Xa - Xa[:, :2].mean(1, keepdims=True)
    y = Yk - Yk[:, :2].mean(1, keepdims=True)
    out = []
    for part, idx in (("elbow", (2, 3)), ("wrist", (4, 5)), ("nose", (6,))):
        for side_i, i in enumerate(idx):
            m = okk[:, i] & both
            if m.sum() > 24:
                out.append(dict(
                    clip=name,
                    signer=how2sign_signer(name),
                    part=part,
                    side="left_near" if (part != "nose" and side_i == 0) else ("right_far" if part != "nose" else "nose"),
                    ref=y[m, i],
                    pred=x[m, i],
                    doubt=dk[m, i] * scale if dk is not None else None,
                    n_frames=int(m.sum()),
                ))
    return out, dict(status="ok", n_sync=len(keep), n_tracks=len(out), scale=scale)


def summarize_tracks(rows, part="wrist"):
    t = [r for r in rows if r["part"] == part]
    if not t:
        return None
    T = np.concatenate([r["ref"] - r["ref"].mean(0) for r in t])
    P = np.concatenate([r["pred"] - r["pred"].mean(0) for r in t])
    raw = np.concatenate([r["ref"] - r["pred"] for r in t])
    res = dict(n_tracks=len(t), n_frames=len(T), n_clips=len({r["clip"] for r in t}))
    for a, n in ((0, "across"), (1, "up"), (2, "depth")):
        rs = [np.corrcoef(r["ref"][:, a], r["pred"][:, a])[0, 1] for r in t if r["ref"][:, a].std() > 0.004 and r["pred"][:, a].std() > 1e-6]
        r_med = float(np.median(rs)) if rs else 0.0
        r_pool = float(np.corrcoef(T[:, a], P[:, a])[0, 1]) if T[:, a].std() > 1e-6 and P[:, a].std() > 1e-6 else 0.0
        var_t = float((T[:, a] ** 2).mean())
        mse_c = float(((T - P)[:, a] ** 2).mean())
        expl = 1.0 - mse_c / var_t
        # optimal linear rescaling of centered pred onto centered ref: R^2 = r_pool^2
        slope = float((T[:, a] * P[:, a]).mean() / max((P[:, a] ** 2).mean(), 1e-12))
        expl_scaled = 1.0 - (((T[:, a] - slope * P[:, a]) ** 2).mean()) / var_t
        rmse = 100.0 * float(np.sqrt((raw[:, a] ** 2).mean()))
        sd_ref = 100.0 * float(np.sqrt(var_t))
        sd_pred = 100.0 * float(np.sqrt((P[:, a] ** 2).mean()))
        res[n] = dict(r_med=r_med, r_pool=r_pool, expl=expl, expl_scaled=expl_scaled, slope=slope, rmse=rmse, sd_ref=sd_ref, sd_pred=sd_pred)
    res["err3d"] = 100.0 * float(np.linalg.norm(raw, axis=-1).mean())
    return res


def bootstrap_diff_explained(rows_a, rows_b, vid_map, part="wrist", n_boot=2000, seed=0):
    """Cluster bootstrap (by source video) for (explained_A - explained_B) on matched (clip, part, side) tracks."""
    ma = {(r["clip"], r["part"], r["side"]): r for r in rows_a if r["part"] == part}
    mb = {(r["clip"], r["part"], r["side"]): r for r in rows_b if r["part"] == part}
    keys = sorted(set(ma) & set(mb))
    by_vid = {}
    for k in keys:
        ra, rb = ma[k], mb[k]
        assert len(ra["ref"]) == len(rb["ref"]), f"frame mismatch on {k}"
        vid = vid_map[ra["clip"]]
        t = ra["ref"][:, 2] - ra["ref"][:, 2].mean()
        pa = ra["pred"][:, 2] - ra["pred"][:, 2].mean()
        pb = rb["pred"][:, 2] - rb["pred"][:, 2].mean()
        by_vid.setdefault(vid, []).append((float((t**2).sum()), float(((t - pa) ** 2).sum()), float(((t - pb) ** 2).sum())))
    vids = sorted(by_vid)
    # per-video sufficient stats: (sum_t2, sum_ea2, sum_eb2)
    stats = np.array([[sum(x[i] for x in by_vid[v]) for i in range(3)] for v in vids])
    obs_ea = 1.0 - stats[:, 1].sum() / stats[:, 0].sum()
    obs_eb = 1.0 - stats[:, 2].sum() / stats[:, 0].sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vids), size=(n_boot, len(vids)))
    S = stats[idx].sum(axis=1)
    diffs = (1.0 - S[:, 1] / S[:, 0]) - (1.0 - S[:, 2] / S[:, 0])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(n_tracks=len(keys), n_videos=len(vids), a=obs_ea, b=obs_eb, diff=obs_ea - obs_eb, ci95=(float(lo), float(hi)))


def main():
    import torch
    from place_in_image import body
    from side_view import joints133
    from two_fitters import M, feats133, lag
    from slp.evaluation.smplx_fk import SMPLXJoints

    check_artifacts()
    check_signers_and_controls()

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    val_clips = names()
    vid_map = {c["name"]: c["signer"] for c in val_clips}

    print("\n" + "=" * 80)
    print("3. LOADING ALL SOURCES ON THE 123 TWO-CAMERA VAL CLIPS")
    print("=" * 80)

    models = {}
    clip_status = {}
    def add_clip(model_name, cid, X, frame, doubt=None, given=None, align_idx=None, lag_shift=0):
        tr, st = extract_detailed_tracks(cid, X, frame, doubt=doubt, given=given, align_idx=align_idx, lag_shift=lag_shift)
        models.setdefault(model_name, []).extend(tr)
        clip_status.setdefault(model_name, []).append((cid, st))

    # Foreshortening geometry (common mean bones from val films.pkl, same as foreshorten.py)
    films = pickle.load(open(REF / "films.pkl", "rb"))
    B_bones = {k: [np.nanmean([f["bones"][(5, 7)][0], f["bones"][(6, 8)][0]]), np.nanmean([f["bones"][(7, 9)][0], f["bones"][(8, 10)][0]])] for k, f in films.items()}
    mean_bones = np.nanmean(list(B_bones.values()), 0)
    from foreshorten import depth as foreshorten_depth

    for c in val_clips:
        cid = c["name"]
        # 1) Constant depth oracle (keeps true across/up, sets depth to constant 0 per clip)
        f_ref, P_ref, ok_ref = reference(cid)
        P_const = P_ref.copy()
        P_const[:, :, 2] = P_ref[:, :2, 2].mean()
        add_clip("const_depth", cid, P_const, f_ref)

        # 2) Foreshortening geometry (mean bones, best elbow sign per clip, same as foreshorten.py)
        best_tr = None
        best_err = np.inf
        for signs in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            tr, _ = extract_detailed_tracks(cid, foreshorten_depth(P_ref, mean_bones, signs), f_ref)
            err = sum(((r["ref"] - r["pred"])[:, 2] ** 2).sum() for r in tr)
            if err < best_err:
                best_err, best_tr = err, tr
        models.setdefault("foreshorten_mean", []).extend(best_tr)

        # 3) NSA released & 133D & MV3D
        if c["fit"].exists():
            d = pickle.load(open(c["fit"], "rb"))
            A = body(fk, d)[0][:, SMPLX]
            t = np.arange(len(A))
            add_clip("nsa_released", cid, A, t)
            B133 = fk(feats133(d), normalised=False)[0].numpy()[:, SMPLX]
            add_clip("nsa_133d", cid, B133, t)
            m = M / (cid.replace("-rgb_front", "") + ".npz")
            if m.exists():
                z = np.load(m)
                src = z["source_frame_index"].astype(int)
                ok = (src >= 0) & ~z["synthetic_bridge_mask"].astype(bool) & ~z["source_padding_mask"].astype(bool)
                if ok.sum() > 24:
                    X_mv = joints133(fk, z)
                    Z = body(fk, dict(
                        smplx_shape=np.repeat(np.asarray(z["betas"]).reshape(1, -1)[:, :10], len(X_mv), 0),
                        smplx_root_pose=z["poses"].reshape(len(X_mv), -1)[:, :3],
                        smplx_body_pose=z["poses"].reshape(len(X_mv), -1)[:, 3:66],
                        smplx_lhand_pose=np.zeros((len(X_mv), 45)), smplx_rhand_pose=np.zeros((len(X_mv), 45)),
                        smplx_jaw_pose=np.zeros((len(X_mv), 3)), smplx_expr=np.zeros((len(X_mv), 10)),
                    ))[0][:, SMPLX]
                    rel = lambda v: (v[:, 4:6] - v[:, :2].mean(1, keepdims=True)).reshape(len(v), -1)  # noqa: E731
                    r_lag, sh = lag(rel(A), rel(Z), src, ok)
                    if r_lag > 0.9:
                        add_clip("mv3d", cid, Z, src + sh, given=ok)

        # 4) Lifters (2D-only, see, blind, shuffled)
        for lname in ("lifter_unseen", "lifter_see_unseen", "lifter_see_unseen_blind", "lifter_see_unseen_shuffled"):
            z = np.load(VAL_OBS / lname / f"{cid}.npz")
            pts = z["points"][:, COCO].astype(float)
            dbt = z["doubt"][:, COCO].astype(float)
            add_clip(lname, cid, pts, np.arange(len(pts)), doubt=dbt)
            if lname == "lifter_see_unseen":
                # Also test aligning on arms+shoulders only (no nose)
                add_clip("lifter_see_unseen_nonose_align", cid, pts, np.arange(len(pts)), doubt=dbt, align_idx=[0, 1, 2, 3, 4, 5])

        # 5) NLF-L (front view): as in against_two_cameras.py + variants without nose in lay() + parametric SMPL-X FK
        zb = np.load(VAL_OBS / "body" / f"{cid}.npz")
        j = zb["joints"].astype(float)
        db = zb["doubt"].astype(float)
        p_nlf = np.concatenate([j[:, SMPLX[:6]], j[:, 23:25].mean(1, keepdims=True)], 1)
        d_nlf = np.concatenate([db[:, SMPLX[:6]], db[:, 23:25].mean(1, keepdims=True)], 1)[..., None].repeat(3, -1)
        add_clip("nlf_l", cid, p_nlf, np.arange(len(p_nlf)), doubt=d_nlf)
        # Sensitivity: align NLF-L using the 6 body joints only (excluding eye-midpoint proxy for nose)
        add_clip("nlf_l_nonose_align", cid, p_nlf, np.arange(len(p_nlf)), doubt=d_nlf, align_idx=[0, 1, 2, 3, 4, 5])
        # Sensitivity: NLF-L parametric SMPL-X FK (has true nose joint 55!)
        n_b = len(zb["pose"])
        p_smplx_dict = dict(
            smplx_shape=zb["betas"].astype(np.float32),
            smplx_root_pose=zb["pose"][:, :3].astype(np.float32),
            smplx_body_pose=zb["pose"][:, 3:66].astype(np.float32),
            smplx_lhand_pose=np.zeros((n_b, 45), np.float32),
            smplx_rhand_pose=np.zeros((n_b, 45), np.float32),
            smplx_jaw_pose=zb["jaw"].astype(np.float32),
            smplx_expr=np.zeros((n_b, 10), np.float32),
        )
        p_nlf_param = body(fk, p_smplx_dict)[0][:, SMPLX]
        # NLF-L SMPL-X has y-up or y-down? lay() removes global rotation, so sign of det matters: flip y,z if det<0? Wait: rotation is proper SO(3) (180 deg around x flips y and z, det=+1!)
        add_clip("nlf_l_param_smplx", cid, p_nlf_param, np.arange(n_b))

        # 6) Simple linear oracle upper bound: NLF-L + lifter_unseen (just for diagnostic context later)

    # Print clip filtering statistics
    st_list = clip_status["lifter_unseen"]
    st_counts = Counter(st["status"] for _, st in st_list)
    ok_clips = [cid for cid, st in st_list if st["status"] == "ok" and st["n_tracks"] > 0]
    zero_track = [cid for cid, st in st_list if st["status"] == "ok" and st["n_tracks"] == 0]
    print(f"  123 val two_camera clips -> status={dict(st_counts)} | clips with >=1 track={len(ok_clips)} | ok but 0 tracks={len(zero_track)}")
    for grp_name, pred_fn in (("UNSEEN (signers 1-3)", lambda s: s in (1, 2, 3)), ("SEEN (signers 5,8)", lambda s: s not in (1, 2, 3)), ("ALL", lambda s: True)):
        w_tr = [r for r in models["lifter_unseen"] if r["part"] == "wrist" and pred_fn(r["signer"])]
        e_tr = [r for r in models["lifter_unseen"] if r["part"] == "elbow" and pred_fn(r["signer"])]
        n_tr = [r for r in models["lifter_unseen"] if r["part"] == "nose" and pred_fn(r["signer"])]
        c_set = {r["clip"] for r in w_tr}
        v_set = {vid_map[c] for c in c_set}
        s_set = {how2sign_signer(c) for c in c_set}
        print(f"  {grp_name:22s}: {len(s_set)} signers, {len(v_set):2d} videos, {len(c_set):3d} clips | wrist={len(w_tr):3d} tracks ({sum(r['n_frames'] for r in w_tr):5d} f), elbow={len(e_tr):3d} ({sum(r['n_frames'] for r in e_tr):5d} f), nose={len(n_tr):3d} ({sum(r['n_frames'] for r in n_tr):5d} f)")

    # Print main comparison tables
    print("\n" + "=" * 80)
    print("4. WRIST DEPTH & 3D COMPARISON (PAIRED ON IDENTICAL CLIPS/TRACKS)")
    print("=" * 80)
    order = [
        "const_depth", "nsa_released", "nsa_133d", "mv3d", "foreshorten_mean",
        "lifter_unseen", "lifter_see_unseen", "lifter_see_unseen_blind", "lifter_see_unseen_shuffled",
        "nlf_l", "nlf_l_nonose_align", "nlf_l_param_smplx", "lifter_see_unseen_nonose_align",
    ]
    for grp_name, pred_fn in (("UNSEEN SIGNERS (1, 2, 3) [PRIMARY TICKET 4]", lambda r: r["signer"] in (1, 2, 3)),
                              ("SEEN SIGNERS (5, 8) [OVERFIT CHECK]", lambda r: r["signer"] not in (1, 2, 3)),
                              ("ALL VAL SIGNERS (1, 2, 3, 5, 8)", lambda r: True)):
        print(f"\n--- {grp_name} (WRIST) ---")
        print(f"{'Model':30s} | {'trk':>3s} | {'r_med':>5s} {'r_pl':>5s} | {'expl':>6s} {'expl*':>6s} {'slope':>5s} | {'sd_p/t':>9s} | {'z_err':>5s} {'xy_e':>5s} {'3D':>5s}")
        for m in order:
            sub = [r for r in models[m] if pred_fn(r)]
            s = summarize_tracks(sub, "wrist")
            if not s:
                continue
            d = s["depth"]
            xy = np.sqrt(0.5 * (s["across"]["rmse"] ** 2 + s["up"]["rmse"] ** 2))
            print(f"{m:30s} | {s['n_tracks']:3d} | {d['r_med']:5.2f} {d['r_pool']:5.2f} | {d['expl']:6.3f} {d['expl_scaled']:6.3f} {d['slope']:5.2f} | {d['sd_pred']:4.1f}/{d['sd_ref']:4.1f} | {d['rmse']:5.2f} {xy:5.2f} {s['err3d']:5.2f}")

    print("\n--- ELBOW DEPTH COMPARISON (UNSEEN 1-3 vs SEEN 5,8 vs ALL) ---")
    for grp_name, pred_fn in (("UNSEEN 1-3", lambda r: r["signer"] in (1, 2, 3)), ("SEEN 5,8", lambda r: r["signer"] not in (1, 2, 3)), ("ALL", lambda r: True)):
        print(f"  [{grp_name}]")
        for m in ("nsa_released", "lifter_unseen", "lifter_see_unseen", "lifter_see_unseen_blind", "lifter_see_unseen_shuffled", "nlf_l", "nlf_l_nonose_align", "nlf_l_param_smplx"):
            s = summarize_tracks([r for r in models[m] if pred_fn(r)], "elbow")
            d = s["depth"]
            print(f"    {m:28s}: r_med={d['r_med']:5.2f} expl={d['expl']:6.3f} (scaled={d['expl_scaled']:5.3f}) z_err={d['rmse']:5.2f} cm 3D={s['err3d']:5.2f} cm")

    print("\n" + "=" * 80)
    print("5. CLUSTER-BOOTSTRAP PAIRED DIFFERENCES (WRIST DEPTH EXPLAINED, BY SOURCE VIDEO)")
    print("=" * 80)
    pairs_to_test = [
        ("lifter_see_unseen", "lifter_unseen"),
        ("lifter_see_unseen", "lifter_see_unseen_shuffled"),
        ("lifter_see_unseen", "lifter_see_unseen_blind"),
        ("lifter_see_unseen_shuffled", "lifter_unseen"),
        ("nlf_l", "lifter_unseen"),
        ("nlf_l", "lifter_see_unseen"),
        ("nlf_l_nonose_align", "lifter_see_unseen_nonose_align"),
        ("nlf_l_param_smplx", "nlf_l"),
    ]
    for grp_name, pred_fn in (("UNSEEN 1-3", lambda r: r["signer"] in (1, 2, 3)), ("SEEN 5,8", lambda r: r["signer"] not in (1, 2, 3)), ("ALL", lambda r: True)):
        print(f"  [{grp_name}]")
        for a, b in pairs_to_test:
            res = bootstrap_diff_explained([r for r in models[a] if pred_fn(r)], [r for r in models[b] if pred_fn(r)], vid_map, "wrist")
            print(f"    {a:28s} - {b:28s}: {res['a']:+.3f} - {res['b']:+.3f} = {res['diff']:+.3f}  95% CI [{res['ci95'][0]:+.3f}, {res['ci95'][1]:+.3f}] ({res['n_tracks']} trk, {res['n_videos']} vids)")

    print("\n" + "=" * 80)
    print("6. PER-SIGNER AND NEAR/FAR HAND BREAKDOWN (WRIST DEPTH)")
    print("=" * 80)
    for signer_id in (1, 2, 3, 5, 8):
        print(f"  Signer {signer_id} ({'unseen' if signer_id in (1, 2, 3) else 'seen'}):")
        for m in ("nsa_released", "lifter_unseen", "lifter_see_unseen", "lifter_see_unseen_shuffled", "nlf_l", "nlf_l_param_smplx"):
            s = summarize_tracks([r for r in models[m] if r["signer"] == signer_id], "wrist")
            if s:
                d = s["depth"]
                print(f"    {m:28s} ({s['n_tracks']:2d} trk, {s['n_frames']:4d} f): r={d['r_med']:5.2f} expl={d['expl']:6.3f} (scaled={d['expl_scaled']:5.3f}, sd={d['sd_pred']:.1f}/{d['sd_ref']:.1f}) err={d['rmse']:5.2f} cm")

    print("\n  Near hand (left, near side cam) vs Far hand (right, far from side cam) on UNSEEN 1-3:")
    for side in ("left_near", "right_far"):
        print(f"    [{side}]")
        for m in ("lifter_unseen", "lifter_see_unseen", "lifter_see_unseen_shuffled", "nlf_l", "nlf_l_param_smplx"):
            s = summarize_tracks([r for r in models[m] if r["signer"] in (1, 2, 3) and r["side"] == side], "wrist")
            d = s["depth"]
            print(f"      {m:28s} ({s['n_tracks']:2d} trk): r={d['r_med']:5.2f} expl={d['expl']:6.3f} (scaled={d['expl_scaled']:5.3f}) err={d['rmse']:5.2f} cm 3D={s['err3d']:5.2f}")

    print("\n" + "=" * 80)
    print("7. UNCERTAINTY (DOUBT) CALIBRATION ON WRIST DEPTH (QUARTILES)")
    print("=" * 80)
    for grp_name, pred_fn in (("UNSEEN 1-3", lambda r: r["signer"] in (1, 2, 3)), ("SEEN 5,8", lambda r: r["signer"] not in (1, 2, 3))):
        print(f"  [{grp_name}]")
        for m in ("lifter_unseen", "lifter_see_unseen", "lifter_see_unseen_blind", "lifter_see_unseen_shuffled", "nlf_l"):
            tr = [r for r in models[m] if r["part"] == "wrist" and pred_fn(r) and r["doubt"] is not None]
            err = np.concatenate([np.abs(r["ref"][:, 2] - r["pred"][:, 2]) for r in tr]) * 100.0
            dbt = np.concatenate([r["doubt"][:, 2] for r in tr]) * 100.0
            qs = np.percentile(dbt, [0, 25, 50, 75, 100])
            corr = float(np.corrcoef(dbt, err)[0, 1])
            bins_p, bins_e = [], []
            for a, b in zip(qs[:-1], qs[1:]):
                mask = (dbt >= a) & (dbt <= b)
                bins_p.append(f"{dbt[mask].mean():.2f}")
                bins_e.append(f"{err[mask].mean():.2f}")
            # Laplace 1-sigma coverage: for Laplace(b), P(|e| <= b) = 1 - 1/e = 63.2%, P(|e| <= 2b) = 86.5%
            cov1 = float((err <= dbt).mean())
            cov2 = float((err <= 2 * dbt).mean())
            print(f"    {m:26s}: r(doubt,|err|)={corr:+.3f} | pred_q=[{' / '.join(bins_p)}] cm | true_q=[{' / '.join(bins_e)}] cm | P(|e|<=d)={100*cov1:4.1f}% (Laplace 63.2%)")

    print("\n" + "=" * 80)
    print("8. TIME LAG SENSITIVITY CHECK (WRIST DEPTH EXPLAINED, UNSEEN 1-3)")
    print("=" * 80)
    for m, fn in (("lifter_see_unseen", lambda cid: np.load(VAL_OBS / "lifter_see_unseen" / f"{cid}.npz")["points"][:, COCO].astype(float)),
                  ("nlf_l", lambda cid: np.concatenate([np.load(VAL_OBS / "body" / f"{cid}.npz")["joints"][:, SMPLX[:6]], np.load(VAL_OBS / "body" / f"{cid}.npz")["joints"][:, 23:25].mean(1, keepdims=True)], 1).astype(float))):
        vals = []
        for sh in (-2, -1, 0, 1, 2):
            tr = []
            for c in val_clips:
                if how2sign_signer(c["name"]) not in (1, 2, 3):
                    continue
                X = fn(c["name"])
                t_, _ = extract_detailed_tracks(c["name"], X, np.arange(len(X)), lag_shift=sh)
                tr.extend(t_)
            s = summarize_tracks(tr, "wrist")
            vals.append(f"lag={sh:+d}: expl={s['depth']['expl']:+.3f} (r={s['depth']['r_med']:.2f})")
        print(f"  {m:18s}: " + " | ".join(vals))


if __name__ == "__main__":
    main()
