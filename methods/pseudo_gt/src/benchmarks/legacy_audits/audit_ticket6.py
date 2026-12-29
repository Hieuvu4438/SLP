"""Comprehensive CPU evaluation for Ticket 6 (FuseLifter): How2Sign unseen 1-3 (129 orig & 127 clean),
cluster-bootstrap 95% CIs, bone-constancy, temporal stability, uncertainty calibration, and SGNify Vicon mocap.

usage: audit_ticket6.py <model_folder_name> [<model_folder_name> ...]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_sgnify import eval_source_sgnify, GT_CACHE  # noqa: E402
from against_two_cameras import COCO, REF, SMPLX, lay, names, reference  # noqa: E402
from audit_ticket4 import bootstrap_diff_explained, extract_detailed_tracks, summarize_tracks  # noqa: E402
from clips import OUT, how2sign_signer  # noqa: E402

VAL = OUT / "observations/how2sign/val"
BAD_CLIP = "3HCjTYIijec_9-2-rgb_front"


def load_h2s_model(mname):
    tracks_orig, tracks_clean, tracks_seen = [], [], []
    bone_iqrs_l, bone_iqrs_r, z_jerks = [], [], []
    for c in names():
        cid = c["name"]
        s = how2sign_signer(cid)
        if mname == "nlf_l":
            zb = np.load(VAL / "body" / f"{cid}.npz")
            j = zb["joints"].astype(float)
            db = zb["doubt"].astype(float)
            X = np.concatenate([j[:, SMPLX[:6]], j[:, 23:25].mean(1, keepdims=True)], 1)
            D = np.concatenate([db[:, SMPLX[:6]], db[:, 23:25].mean(1, keepdims=True)], 1)[..., None].repeat(3, -1)
        else:
            p = VAL / mname / f"{cid}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            X = z["points"][:, COCO].astype(float)
            D = z["doubt"][:, COCO].astype(float) if "doubt" in z else None

        tr, _ = extract_detailed_tracks(cid, X, np.arange(len(X)), doubt=D)
        if s in (1, 2, 3):
            tracks_orig.extend(tr)
            if cid != BAD_CLIP:
                tracks_clean.extend(tr)
                # Forearm bone-length IQR (cm) & wrist depth jerk (3rd diff RMS, cm)
                fl_l = np.linalg.norm(X[:, 4] - X[:, 2], axis=-1) * 100.0
                fl_r = np.linalg.norm(X[:, 5] - X[:, 3], axis=-1) * 100.0
                bone_iqrs_l.append(float(np.percentile(fl_l, 75) - np.percentile(fl_l, 25)))
                bone_iqrs_r.append(float(np.percentile(fl_r, 75) - np.percentile(fl_r, 25)))
                if len(X) > 5:
                    wz = (X[:, 4:6, 2] - X[:, :2, 2].mean(1, keepdims=True)) * 100.0
                    z_jerks.append(float(np.sqrt((np.diff(wz, n=3, axis=0) ** 2).mean())))
        else:
            tracks_seen.extend(tr)
    return dict(
        orig=tracks_orig, clean=tracks_clean, seen=tracks_seen,
        bone_iqr=(float(np.median(bone_iqrs_l)) if bone_iqrs_l else np.nan,
                  float(np.median(bone_iqrs_r)) if bone_iqrs_r else np.nan),
        z_jerk=float(np.median(z_jerks)) if z_jerks else np.nan,
    )


def doubt_stats(tracks):
    tr = [r for r in tracks if r["part"] == "wrist" and r["doubt"] is not None]
    if not tr:
        return None
    err = np.concatenate([np.abs(r["ref"][:, 2] - r["pred"][:, 2]) for r in tr]) * 100.0
    dbt = np.concatenate([r["doubt"][:, 2] for r in tr]) * 100.0
    corr = float(np.corrcoef(dbt, err)[0, 1]) if dbt.std() > 1e-6 else 0.0
    cov1 = float((err <= dbt).mean()) * 100.0
    cov2 = float((err <= 2 * dbt).mean()) * 100.0
    # Ideal Laplace 1-sigma coverage is 63.2%: report optimal temperature ratio tau = median(|e|/d) / ln(2)
    tau_emp = float(np.median(err / np.maximum(dbt, 1e-4)) / np.log(2))
    return dict(r=corr, cov1=cov1, cov2=cov2, med_d=float(np.median(dbt)), med_e=float(np.median(err)), tau_emp=tau_emp)


def main():
    models_to_eval = ["nlf_l", "lifter_unseen"] + sys.argv[1:]
    val_clips = names()
    vid_map = {c["name"]: c["signer"] for c in val_clips}

    loaded = {}
    for m in models_to_eval:
        if m == "nlf_l" or (VAL / m).exists():
            loaded[m] = load_h2s_model(m)

    print("=" * 124)
    print("HOW2SIGN VAL — UNSEEN SIGNERS 1-3 (CLEAN 127 TRACKS | ORIG 129 TRACKS) & SEEN 5,8")
    print("=" * 124)
    hdr = f"{'Model':28s} | {'Clean127 expl(r)':>16s} {'L/R':>13s} | {'Orig129 expl':>12s} | {'Elbow':>6s} {'XYcm':>5s} {'3Dcm':>5s} | {'Seen58':>6s} | {'FA_iqr L/R':>10s} {'Jerk':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for m, d in loaded.items():
        sc = summarize_tracks(d["clean"], "wrist")
        so = summarize_tracks(d["orig"], "wrist")
        se = summarize_tracks(d["clean"], "elbow")
        ss = summarize_tracks(d["seen"], "wrist")
        sl = summarize_tracks([r for r in d["clean"] if r["side"] == "left_near"], "wrist")["depth"]
        sr = summarize_tracks([r for r in d["clean"] if r["side"] == "right_far"], "wrist")["depth"]
        xy = np.sqrt(0.5 * (sc["across"]["rmse"] ** 2 + sc["up"]["rmse"] ** 2))
        print(f"{m:28s} | {sc['depth']['expl']:+6.3f} ({sc['depth']['r_med']:.2f}/{sc['depth']['r_pool']:.2f}) "
              f"{sl['expl']:+6.3f}/{sr['expl']:+6.3f} | {so['depth']['expl']:+6.3f} ({so['depth']['r_med']:.2f}) | "
              f"{se['depth']['expl']:+6.3f} {xy:5.2f} {sc['err3d']:5.2f} | {ss['depth']['expl']:+6.3f} | "
              f"{d['bone_iqr'][0]:4.2f}/{d['bone_iqr'][1]:4.2f} {d['z_jerk']:5.2f}")

    print("\n--- CLUSTER-BOOTSTRAP PAIRED DIFFS vs NLF-L & LIFTER_UNSEEN (CLEAN 127 TRACKS, 43 VIDEOS) ---")
    for m in sys.argv[1:]:
        if m not in loaded:
            continue
        for base in ("nlf_l", "lifter_unseen"):
            b = bootstrap_diff_explained(loaded[m]["clean"], loaded[base]["clean"], vid_map, "wrist")
            print(f"  {m:26s} - {base:14s}: {b['a']:+.3f} - {b['b']:+.3f} = {b['diff']:+.3f}  95% CI [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]")

    print("\n--- UNCERTAINTY (DOUBT) CALIBRATION ON UNSEEN SIGNERS 1-3 (CLEAN 127 TRACKS) ---")
    for m, d in loaded.items():
        ds = doubt_stats(d["clean"])
        if ds:
            print(f"  {m:28s}: r(doubt,|e|)={ds['r']:+.3f} | med_doubt={ds['med_d']:.2f}cm med_|e|={ds['med_e']:.2f}cm | P(|e|<=d)={ds['cov1']:4.1f}% (Laplace 63.2%) | P(|e|<=2d)={ds['cov2']:4.1f}%")

    # SGNify Vicon 54-camera mocap zero-shot evaluation
    if GT_CACHE.exists():
        print("\n" + "=" * 124)
        print("SGNIFY VICON 54-CAMERA MOCAP (ZERO-SHOT DGS, UNSEEN SIGNER & CAMERA)")
        print("=" * 124)
        gt = np.load(GT_CACHE, allow_pickle=True)
        sgn_obs = OUT / "observations/sgnify/val"
        for m in models_to_eval:
            if m == "nlf_l" and (sgn_obs / "body").exists():
                def _ld_nlf(sign):
                    p = sgn_obs / "body" / f"{sign}.npz"
                    if not p.exists():
                        return None
                    j = np.load(p)["joints"].astype(float)
                    return np.concatenate([j[:, SMPLX[:6]], j[:, 23:25].mean(1, keepdims=True)], 1)
                eval_source_sgnify(gt, "nlf_l (zero-shot DGS)", _ld_nlf, central_only=True)
            elif (sgn_obs / m).exists():
                def _ld_m(sign, folder=m):
                    p = sgn_obs / folder / f"{sign}.npz"
                    return np.load(p)["points"][:, COCO].astype(float) if p.exists() else None
                eval_source_sgnify(gt, f"{m} (zero-shot DGS)", _ld_m, central_only=True)


if __name__ == "__main__":
    main()
