"""End-to-end audit of rebuilt SMPL-X 133D pseudo-GT poses (build_pseudo_gt.py) vs released NSA / MV3D / SignSparK. (CPU)

Verifies that our final SOKE-compatible 133D SMPL-X poses preserve KinFuse-v2's 3D arm depth, crisp 2D placement,
WiLoR handshape & palm orientation, hand-face / hand-hand contact distances on canonical SOKE_SHAPE, and peak-amplitude
dynamics (without over-smoothing or introducing default-hand flashes).

usage:
  audit_rebuilt_smplx.py <pose_folder_name> [<pose_folder_name> ...]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, filtfilt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_two_cameras import REF, SMPLX, lay, names, reference  # noqa: E402
from audit_ticket4 import bootstrap_diff_explained, extract_detailed_tracks, summarize_tracks  # noqa: E402
from clips import OUT, how2sign_signer  # noqa: E402
from hands_two_cameras import compare as compare_hands, score_hands  # noqa: E402
from place_in_image import body  # noqa: E402
from shape_noise import default_hand  # noqa: E402
from slp.data.sign_smplx import feats133  # noqa: E402
from slp.evaluation.smplx_fk import SMPLXJoints  # noqa: E402

BAD = "3HCjTYIijec_9-2-rgb_front"


def eval_smplx_folder(fk, title, loader_fn, vid_map):
    tr_unseen, tr_seen, hand_rows = [], [], []
    contact_face_errs, contact_hand_errs = [], []
    peak_ratios, jits_hp, default_seen_l, default_seen_r = [], [], [], []
    b_hp, a_hp = butter(2, 6.0 / 12.0, btype="high")

    for c in names():
        cid = c["name"]
        if cid == BAD:
            continue
        s_id = how2sign_signer(cid)
        d = loader_fn(c)
        if d is None:
            continue
        # Replay EXACTLY as the SLP benchmark does: 133D SOKE features -> SMPLXJoints(SOKE_SHAPE)
        J, Lh, Rh = (x.numpy() for x in fk(feats133(d), normalised=False))
        X7 = J[:, SMPLX].astype(float)
        # Align y/z sign to camera convention for hands_two_cameras
        H = np.stack([Lh, Rh], 1)
        up = np.sign(np.median(J[:, 55, 1] - J[:, 9, 1]))
        H_cam = H * (np.array([1, 1, 1]) if up < 0 else np.array([1, -1, -1]))

        t_, _ = extract_detailed_tracks(cid, X7, np.arange(len(X7)))
        (tr_unseen if s_id in (1, 2, 3) else tr_seen).extend(t_)

        if s_id in (1, 2, 3):
            hand_rows.extend(compare_hands(cid, H_cam, np.arange(len(H_cam))))
            # Contact distance check against two-camera GT (when hand is within 15 cm of nose or other hand!)
            f_ref, Y_ref, ok_ref = reference(cid)
            keep = f_ref[f_ref < len(X7)]
            if len(keep) >= 30 and ok_ref[: len(keep)].mean() >= 0.3:
                at = {int(v): i for i, v in enumerate(f_ref)}
                jr = np.array([at[int(v)] for v in keep])
                Yk, okk = Y_ref[jr], ok_ref[jr]
                Xa = lay(X7[keep], Yk, okk.astype(float))
                # Wrist-to-nose 3D distance when ref < 18 cm
                for wi in (4, 5):
                    m_f = okk[:, wi] & okk[:, 6]
                    if m_f.any():
                        d_ref = np.linalg.norm(Yk[m_f, wi] - Yk[m_f, 6], axis=-1) * 100.0
                        d_prd = np.linalg.norm(Xa[m_f, wi] - Xa[m_f, 6], axis=-1) * 100.0
                        near = d_ref < 18.0
                        if near.any():
                            contact_face_errs.append(np.abs(d_prd[near] - d_ref[near]))
                # Wrist-to-wrist 3D distance when ref < 15 cm
                m_h = okk[:, 4] & okk[:, 5]
                if m_h.any():
                    d_ref = np.linalg.norm(Yk[m_h, 4] - Yk[m_h, 5], axis=-1) * 100.0
                    d_prd = np.linalg.norm(Xa[m_h, 4] - Xa[m_h, 5], axis=-1) * 100.0
                    near = d_ref < 15.0
                    if near.any():
                        contact_hand_errs.append(np.abs(d_prd[near] - d_ref[near]))
                # Peak amplitude ratio (95th-5th percentile of wrist 3D speed) & >6 Hz jitter
                both = okk[:, :2].all(1) & okk[:, 4] & okk[:, 5]
                if both.sum() > 24:
                    wr_r = (Yk - Yk[:, :2].mean(1, keepdims=True))[:, 4:6] * 100.0
                    wr_p = (Xa - Xa[:, :2].mean(1, keepdims=True))[:, 4:6] * 100.0
                    spd_r = np.linalg.norm(np.diff(wr_r, axis=0), axis=-1)
                    spd_p = np.linalg.norm(np.diff(wr_p, axis=0), axis=-1)
                    if np.percentile(spd_r, 95) > 0.2:
                        peak_ratios.append(float(np.percentile(spd_p, 95) / np.percentile(spd_r, 95)))
                    if len(wr_p) > 15:
                        jits_hp.append(float(np.sqrt((filtfilt(b_hp, a_hp, wr_p, axis=0) ** 2).mean())))
            # Default-hand glitch on RTMW-seen hand frames
            kp = np.load(OUT / f"observations/how2sign/val/points/{cid}.npz")
            m_n = min(len(X7), len(kp["conf"]))
            seen_l = kp["conf"][:m_n, 91:112].mean(1) > 3.0
            seen_r = kp["conf"][:m_n, 112:133].mean(1) > 3.0
            dl = default_hand(np.asarray(d["smplx_lhand_pose"]))[1][:m_n]
            dr = default_hand(np.asarray(d["smplx_rhand_pose"]))[1][:m_n]
            if seen_l.any():
                default_seen_l.append(float(dl[seen_l].mean()))
            if seen_r.any():
                default_seen_r.append(float(dr[seen_r].mean()))

    sw = summarize_tracks(tr_unseen, "wrist")
    se = summarize_tracks(tr_unseen, "elbow")
    sl = summarize_tracks([r for r in tr_unseen if r["side"] == "left_near"], "wrist")["depth"]
    sr = summarize_tracks([r for r in tr_unseen if r["side"] == "right_far"], "wrist")["depth"]
    ss = summarize_tracks(tr_seen, "wrist")
    xy = np.sqrt(0.5 * (sw["across"]["rmse"] ** 2 + sw["up"]["rmse"] ** 2))
    cf = float(np.median(np.concatenate(contact_face_errs))) if contact_face_errs else np.nan
    ch = float(np.median(np.concatenate(contact_hand_errs))) if contact_hand_errs else np.nan
    print(f"\n=== {title} (REPLAYED AS 133D SOKE ON CANONICAL SOKE_SHAPE) ===")
    print(f"  Unseen 1-3 (clean {sw['n_tracks']}t): wrist depth r={sw['depth']['r_med']:.2f}/{sw['depth']['r_pool']:.2f} expl={sw['depth']['expl']:+.3f} "
          f"[L={sl['expl']:+.3f} R={sr['expl']:+.3f}] | elbow={se['depth']['expl']:+.3f} | XY={xy:.2f}cm 3D={sw['err3d']:.2f}cm | Seen={ss['depth']['expl']:+.3f}")
    print(f"  Contact med |err|: hand-face(<18cm)={cf:.2f}cm, hand-hand(<15cm)={ch:.2f}cm | Peak95 speed ratio={np.median(peak_ratios):.2f} | >6Hz jitter={np.median(jits_hp):.3f}cm | Default-on-seen L/R={100*np.mean(default_seen_l):.1f}%/{100*np.mean(default_seen_r):.1f}%")
    if hand_rows:
        score_hands(hand_rows, f"  Hands (unseen 1-3) — {title}")
    return tr_unseen


def main():
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    vid_map = {c["name"]: c["signer"] for c in names()}

    res = {}
    res["NSA_133D"] = eval_smplx_folder(fk, "NSA released (133D SOKE/MaDiS/SEEL)", lambda c: pickle.load(open(c["fit"], "rb")) if c["fit"].exists() else None, vid_map)
    for folder in sys.argv[1:]:
        pdir = OUT / "poses" / folder / "how2sign/val"
        res[folder] = eval_smplx_folder(fk, f"Ours SMPL-X 133D ({folder})", lambda c, pd=pdir: pickle.load(open(pd / f"{c['name']}.pkl", "rb")) if (pd / f"{c['name']}.pkl").exists() else None, vid_map)
        b = bootstrap_diff_explained(res[folder], res["NSA_133D"], vid_map, "wrist")
        print(f"  Bootstrap {folder} - NSA_133D: {b['a']:+.3f} - {b['b']:+.3f} = {b['diff']:+.3f}  95% CI [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
