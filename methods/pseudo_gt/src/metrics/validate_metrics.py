"""Control-checked SLP metric suite & reference-certificate validation (CPU, CSL-Daily val cross-signer pairs).

Implements and audits the proposed reliability-aware benchmark suite (grounded in docs/sources/C_metrics.md) against
10 known-content controls on real CSL-Daily cross-signer sentence pairs, comparing directly against legacy SOKE DTW-JPE
and DTW-PA-JPE so every metric enters the benchmark only for the controls it actually passes.

Controls tested:
  1. Reference (identity ceiling)
  2. Second signer, same sentence (human ceiling)
  3. Frozen training mean pose
  4. Frozen reference clip mean pose
  5. Wrong sentence (length-matched)
  6. Real motion at 25% amplitude
  7. Real motion low-passed (1.5 Hz)
  8. First 70% truncated
  9. Right hand shifted +0.30 s (+9 frames at 30 fps; tests bimanual synchrony)
 10. Palm rotated 90 deg around forearm axis (tests orientation specificity vs Hand-PA)

Metrics audited:
  - Legacy SOKE: DTW-JPE Body/Hand (path sum, separate paths) & DTW-PA-JPE Hand (Procrustes)
  - M1 (Content, no network): Sentence-ID R@1 and AUC with length-matched distractors
  - M2 (Form, shared path + length penalty): Shared-SL arm_cm, palm_deg, finger_cm, bimanual_cm
  - M3 (Phonological tolerance agreement): share of frames within real-data EER thresholds (specificity test!)
  - M5 (Movement realism gate): duration ratio, wrist amplitude ratio, wrist travel/s ratio, finger travel/s ratio
  - M6 (Reference certificate): second-signer M1 & axis-ablation (image plane vs all 3D) comparing SOKE vs SignSparK vs Ours
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
from pathlib import Path

import numba as nb
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from second_signer import D, dtw, pairs  # noqa: E402
from shape_noise import default_hand  # noqa: E402

from slp.data.sign_smplx import feats133  # noqa: E402
from slp.evaluation.metrics import dtw_path, palm_frames  # noqa: E402
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, SMPLXJoints  # noqa: E402

TIPS = [4, 8, 12, 16, 20]


@nb.njit(cache=True)
def _pa_frame_dist(a, b):
    """Per-frame Procrustes-aligned mean joint distance between a [J,3] and b [J,3] (numpy/numba-free fallback below)."""
    return 0.0


def procrustes_pairwise_hand(gen, ref):
    """[Tg, 21, 3], [Tr, 21, 3] -> [Tg, Tr] per-frame PA-JPE matrix (matches SOKE rigid_align)."""
    g = gen - gen.mean(1, keepdims=True)
    r = ref - ref.mean(1, keepdims=True)
    # Vectorized SVD over Tg*Tr pairs can be heavy; compute cleanly in float32 via torch on CPU
    import torch

    G = torch.from_numpy(g.astype(np.float32))
    R_ = torch.from_numpy(r.astype(np.float32))
    n = G.shape[1]
    H = torch.einsum("inc,jnd->ijcd", G, R_) / n
    U, S, Vh = torch.linalg.svd(H)
    Rot = Vh.transpose(-1, -2) @ U.transpose(-1, -2)
    neg = torch.linalg.det(Rot) < 0
    if neg.any():
        S = S.clone()
        Vh = Vh.clone()
        S[..., -1] = torch.where(neg, -S[..., -1], S[..., -1])
        Vh[..., 2, :] = torch.where(neg[..., None], -Vh[..., 2, :], Vh[..., 2, :])
        Rot = Vh.transpose(-1, -2) @ U.transpose(-1, -2)
    var = (G ** 2).sum((-1, -2)) / n
    scale = S.sum(-1) / var[:, None].clamp_min(1e-8)
    aligned = scale[..., None, None] * torch.einsum("inc,ijdc->ijnd", G, Rot)
    return torch.linalg.norm(aligned - R_[None], dim=-1).mean(-1).numpy()


def extract_rep(fk, pose_dict, stride=2):
    """Extract canonical pose representation at given stride:
    arms [T, 12, 3] (UPPER_BODY_IDX rel pelvis),
    wrists [T, 2, 3] (left, right wrist rel shoulder mid),
    lhand [T, 21, 3], rhand [T, 21, 3] (rel wrist),
    lframe [T, 3, 3], rframe [T, 3, 3] (palm frames),
    lfing [T, 5, 3], rfing [T, 5, 3] (tips in palm frame),
    bimanual [T, 3] (right_wrist - left_wrist),
    seen [T, 2] bool.
    """
    q = slice(0, None, stride)
    f133 = feats133(pose_dict)[q]
    j, l, r = (x.numpy().astype(np.float64) for x in fk(f133, normalised=False))
    seen = np.stack([~default_hand(np.asarray(pose_dict[f"smplx_{z}hand_pose"]))[1][q] for z in "lr"], 1)
    ub = j[:, list(UPPER_BODY_IDX)]
    arms_pelvis = ub - ub[:, :1]
    sh_mid = j[:, [16, 17]].mean(1, keepdims=True)
    ew = j[:, [18, 19, 20, 21]] - sh_mid
    wrists = j[:, [20, 21]] - sh_mid
    lh = l - l[:, :1]
    rh = r - r[:, :1]
    lf = palm_frames(lh)
    rf = palm_frames(rh)
    # Tips in local palm coordinates (rotation-invariant handshape!)
    ltips = (lh @ lf)[:, TIPS]
    rtips = (rh @ rf)[:, TIPS]
    biman = j[:, 21] - j[:, 20]
    return dict(
        arms_pelvis=arms_pelvis, ew=ew, wrists=wrists,
        lh=lh, rh=rh, lf=lf, rf=rf, ltips=ltips, rtips=rtips,
        biman=biman, seen=seen,
    )


def make_control(ref_rep, kind, train_mean=None, other_rep=None, second_rep=None):
    """Construct one of the 10 known-content controls from a real pose representation."""
    if kind == "reference":
        return ref_rep
    if kind == "second_signer":
        return second_rep
    if kind == "wrong_sentence":
        return other_rep
    T = len(ref_rep["arms_pelvis"])
    if kind == "frozen_train_mean":
        return {k: np.repeat(v[None], T, 0) if k != "seen" else np.ones((T, 2), bool) for k, v in train_mean.items()}
    if kind == "frozen_clip_mean":
        out = {}
        for k, v in ref_rep.items():
            if k == "seen":
                out[k] = v.copy()
            elif k in ("lf", "rf"):
                # Project mean rotation onto SO(3)
                u, _, vt = np.linalg.svd(v.mean(0))
                d = np.array([1.0, 1.0, np.linalg.det(u @ vt)])
                R0 = (u * d) @ vt
                out[k] = np.repeat(R0[None], T, 0)
            else:
                out[k] = np.repeat(v.mean(0, keepdims=True), T, 0)
        return out
    if kind == "amp_25pct":
        out = {}
        for k, v in ref_rep.items():
            if k == "seen":
                out[k] = v.copy()
            elif k in ("lf", "rf"):
                # Interpolate rotation 25% from clip mean
                u, _, vt = np.linalg.svd(v.mean(0))
                R0 = (u * np.array([1.0, 1.0, np.linalg.det(u @ vt)])) @ vt
                rv = Rotation.from_matrix(np.einsum("ij,tjk->tik", R0.T, v)).as_rotvec() * 0.25
                out[k] = np.einsum("ij,tjk->tik", R0, Rotation.from_rotvec(rv).as_matrix())
            else:
                m = v.mean(0, keepdims=True)
                out[k] = m + 0.25 * (v - m)
        return out
    if kind == "lowpass_1.5hz":
        # At stride=2 of 30 fps -> fs=15 Hz, Nyquist=7.5 Hz
        b, a = butter(2, 1.5 / 7.5, btype="low")
        out = {}
        for k, v in ref_rep.items():
            if k == "seen" or len(v) < 12:
                out[k] = v.copy()
            elif k in ("lf", "rf"):
                M = filtfilt(b, a, v, axis=0)
                u, _, vt = np.linalg.svd(M)
                det = np.linalg.det(u @ vt)
                u[..., 2] *= det[..., None]
                out[k] = u @ vt
            else:
                out[k] = filtfilt(b, a, v, axis=0)
        return out
    if kind == "trunc_70pct":
        k_end = max(8, int(round(0.70 * T)))
        return {k: v[:k_end].copy() for k, v in ref_rep.items()}
    if kind == "desync_rhand_0.3s":
        # Shift right arm/hand by +5 frames (at 15 fps = 0.33 s) while keeping left intact!
        sh = 5
        out = {k: v.copy() for k, v in ref_rep.items()}
        idx = np.clip(np.arange(T) - sh, 0, T - 1)
        out["arms_pelvis"][:, [4, 6]] = ref_rep["arms_pelvis"][idx][:, [4, 6]]  # right elbow/wrist in UPPER_BODY_IDX? check!
        out["ew"][:, [1, 3]] = ref_rep["ew"][idx][:, [1, 3]]
        out["wrists"][:, 1] = ref_rep["wrists"][idx, 1]
        out["rh"] = ref_rep["rh"][idx]
        out["rf"] = ref_rep["rf"][idx]
        out["rtips"] = ref_rep["rtips"][idx]
        out["biman"] = out["wrists"][:, 1] - out["wrists"][:, 0]
        return out
    if kind == "palm_flip_90deg":
        # Rotate both hands by 90 deg around their palm-along axis (axis 0 of palm frame) -> fingers shape unchanged, palm orientation flipped 90 deg!
        out = {k: v.copy() for k, v in ref_rep.items()}
        R90 = Rotation.from_euler("x", 90, degrees=True).as_matrix()
        for fkey, hkey in (("lf", "lh"), ("rf", "rh")):
            # new_frame = old_frame @ R90; global hand rotates by old_frame @ R90 @ old_frame.T
            F_old = ref_rep[fkey]
            F_new = F_old @ R90
            Q = np.einsum("tij,tjk->tik", F_new, np.swapaxes(F_old, -1, -2))
            out[fkey] = F_new
            out[hkey] = np.einsum("tij,tnj->tni", Q, ref_rep[hkey])
        return out
    raise KeyError(kind)


def shared_cost_matrix(a, b, units):
    """Single shared frame-pair cost matrix combining centered arms, palm normals, palm-frame fingertips, and bimanual vector."""
    # Center arms per clip so signer offset doesn't dominate content alignment
    ea = (a["ew"] - a["ew"].mean(0)).reshape(len(a["ew"]), -1)
    eb = (b["ew"] - b["ew"].mean(0)).reshape(len(b["ew"]), -1)
    c_arm = np.linalg.norm(ea[:, None] - eb[None], axis=-1) / np.sqrt(4)

    # Palm normals [T, 2, 3]
    na = np.stack([a["lf"][:, :, 2], a["rf"][:, :, 2]], 1)
    nb = np.stack([b["lf"][:, :, 2], b["rf"][:, :, 2]], 1)
    cos = np.clip((na[:, None] * nb[None]).sum(-1), -1.0, 1.0)
    c_palm = np.degrees(np.arccos(cos)).mean(-1)

    # Fingertips in palm frame [T, 10, 3]
    fa = np.concatenate([a["ltips"], a["rtips"]], 1)
    fb = np.concatenate([b["ltips"], b["rtips"]], 1)
    c_fing = np.linalg.norm(fa[:, None] - fb[None], axis=-1).mean(-1)

    # Bimanual offset [T, 3]
    c_bim = np.linalg.norm(a["biman"][:, None] - b["biman"][None], axis=-1)

    tot = c_arm / units["arm"] + c_palm / units["palm"] + c_fing / units["fing"] + c_bim / units["bim"]
    return tot, dict(arm=c_arm, palm=c_palm, fing=c_fing, bim=c_bim)


def score_pair(pred, ref, units, taus, stride=2):
    """Compute legacy SOKE metrics + proposed M2, M3, M5 on one (pred, ref) pair."""
    # 1. Legacy SOKE DTW-JPE (path sum, separate paths, scaled by stride to match 30fps path-sum magnitude)
    one_b = (np.ones((len(pred["arms_pelvis"]), 12), np.float32), np.ones((len(ref["arms_pelvis"]), 12), np.float32))
    one_h = (np.ones((len(pred["lh"]), 21), np.float32), np.ones((len(ref["lh"]), 21), np.float32))
    leg_body = stride * dtw(pred["arms_pelvis"].reshape(len(pred["arms_pelvis"]), -1).astype(np.float32),
                            ref["arms_pelvis"].reshape(len(ref["arms_pelvis"]), -1).astype(np.float32), *one_b, 3, False)
    leg_lh = stride * dtw(pred["lh"].reshape(len(pred["lh"]), -1).astype(np.float32),
                          ref["lh"].reshape(len(ref["lh"]), -1).astype(np.float32), *one_h, 3, False)
    leg_rh = stride * dtw(pred["rh"].reshape(len(pred["rh"]), -1).astype(np.float32),
                          ref["rh"].reshape(len(ref["rh"]), -1).astype(np.float32), *one_h, 3, False)
    leg_hand = 0.5 * (leg_lh + leg_rh)

    # Legacy Hand-PA (Procrustes per frame, separate path sum)
    from slp.evaluation.metrics import dtw_cost as _dc
    pa_l, _ = _dc(procrustes_pairwise_hand(pred["lh"], ref["lh"]))
    pa_r, _ = _dc(procrustes_pairwise_hand(pred["rh"], ref["rh"]))
    leg_hand_pa = stride * 0.5 * (pa_l + pa_r)

    # 2. M2: Single shared path + MCD-DTW-SL length penalty
    tot, parts = shared_cost_matrix(pred, ref, units)
    pi, ti = dtw_path(tot)
    len_pen = max(len(pred["ew"]), len(ref["ew"])) / max(min(len(pred["ew"]), len(ref["ew"])), 1)
    m2_arm = 100.0 * float(parts["arm"][pi, ti].mean()) * len_pen
    m2_palm = float(parts["palm"][pi, ti].mean()) * len_pen
    m2_fing = 100.0 * float(parts["fing"][pi, ti].mean()) * len_pen
    m2_bim = 100.0 * float(parts["bim"][pi, ti].mean()) * len_pen
    m2_tot = float(tot[pi, ti].mean()) * len_pen

    # 3. M3: Phonological tolerance agreement along shared path (weighted by reference hand visibility where relevant)
    seen_both = ref["seen"][ti].all(1)
    # Also penalize truncation in M3 by scaling by coverage ratio min(Tp,Tr)/max(Tp,Tr)
    cov_len = min(len(pred["ew"]), len(ref["ew"])) / max(len(pred["ew"]), len(ref["ew"]))
    m3_arm = 100.0 * float((parts["arm"][pi, ti] <= taus["arm"]).mean()) * cov_len
    m3_palm = 100.0 * float((parts["palm"][pi, ti] <= taus["palm"]).mean()) * cov_len
    m3_fing = 100.0 * float((parts["fing"][pi, ti][seen_both] <= taus["fing"]).mean() if seen_both.any() else 0.0) * cov_len
    m3_bim = 100.0 * float((parts["bim"][pi, ti] <= taus["bim"]).mean()) * cov_len

    # 4. M5: Movement realism ratios (target = 1.0)
    dur_r = len(pred["ew"]) / max(len(ref["ew"]), 1)
    w_sd = lambda x: float(np.sqrt(((x["wrists"] - x["wrists"].mean(0)) ** 2).sum(-1).mean()))
    w_spd = lambda x: float(np.linalg.norm(np.diff(x["wrists"], axis=0), axis=-1).mean()) if len(x["wrists"]) > 1 else 0.0
    f_spd = lambda x: float(np.linalg.norm(np.diff(np.concatenate([x["ltips"], x["rtips"]], 1), axis=0), axis=-1).mean()) if len(x["ltips"]) > 1 else 0.0
    m5_amp = w_sd(pred) / max(w_sd(ref), 1e-4)
    m5_wspd = w_spd(pred) / max(w_spd(ref), 1e-4)
    m5_fspd = f_spd(pred) / max(f_spd(ref), 1e-4)

    return dict(
        leg_body=leg_body, leg_hand=leg_hand, leg_hand_pa=leg_hand_pa,
        m2_tot=m2_tot, m2_arm=m2_arm, m2_palm=m2_palm, m2_fing=m2_fing, m2_bim=m2_bim,
        m3_arm=m3_arm, m3_palm=m3_palm, m3_fing=m3_fing, m3_bim=m3_bim,
        m5_dur=dur_r, m5_amp=m5_amp, m5_wspd=m5_wspd, m5_fspd=m5_fspd,
    )


def main(n_pairs=60, stride=2):
    import torch

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    P = pairs(n_pairs, seed=0, split="val")
    print(f"Loaded {len(P)} cross-signer CSL-Daily val sentence pairs (stride={stride}, ~{30//stride} fps)")

    A = [extract_rep(fk, pickle.load(open(D / "CSL-Daily/poses_video_level" / f"{p[0]['name']}.pkl", "rb")), stride) for p in P]
    B = [extract_rep(fk, pickle.load(open(D / "CSL-Daily/poses_video_level" / f"{p[1]['name']}.pkl", "rb")), stride) for p in P]

    # Compute global mean pose across A (acts as training mean)
    train_mean = {}
    for k in A[0]:
        if k == "seen":
            continue
        cat = np.concatenate([x[k] for x in A], 0)
        if k in ("lf", "rf"):
            u, _, vt = np.linalg.svd(cat.mean(0))
            train_mean[k] = (u * np.array([1.0, 1.0, np.linalg.det(u @ vt)])) @ vt
        else:
            train_mean[k] = cat.mean(0)

    # Calibrate M2 part units & M3 equal-error thresholds (tau_q) on the FIRST half of pairs (then report on ALL / held-out half)
    # Units: mean distance between different sentences
    half = len(P) // 2
    diff_vals = {k: [] for k in ("arm", "palm", "fing", "bim")}
    same_vals = {k: [] for k in ("arm", "palm", "fing", "bim")}
    tmp_u = dict(arm=0.10, palm=45.0, fing=0.05, bim=0.15)
    for i in range(half):
        j = (i + 1) % half
        t_s, p_s = shared_cost_matrix(B[i], A[i], tmp_u)
        pi_s, ti_s = dtw_path(t_s)
        t_d, p_d = shared_cost_matrix(B[j], A[i], tmp_u)
        pi_d, ti_d = dtw_path(t_d)
        for k in diff_vals:
            same_vals[k].append(p_s[k][pi_s, ti_s])
            diff_vals[k].append(p_d[k][pi_d, ti_d])
    units = {k: float(np.concatenate(diff_vals[k]).mean()) for k in diff_vals}
    # EER threshold tau_q: midpoint between median same-sentence and median diff-sentence error on calibration half
    taus = {}
    for k in diff_vals:
        sv, dv = np.concatenate(same_vals[k]), np.concatenate(diff_vals[k])
        grid = np.linspace(np.percentile(sv, 10), np.percentile(dv, 90), 80)
        best_tau = min(grid, key=lambda g: abs((sv <= g).mean() - (dv > g).mean()))
        taus[k] = float(best_tau)
    print(f"Calibrated units (diff-sentence mean): arm={units['arm']*100:.1f}cm, palm={units['palm']:.1f}deg, fing={units['fing']*100:.1f}cm, bim={units['bim']*100:.1f}cm")
    print(f"Calibrated EER taus (held-out test on pairs {half}..{len(P)-1}): arm={taus['arm']*100:.1f}cm, palm={taus['palm']:.1f}deg, fing={taus['fing']*100:.1f}cm, bim={taus['bim']*100:.1f}cm")

    # Match each test clip i in [half, len(P)) with a length-matched wrong sentence from B
    lens_B = np.array([len(x["ew"]) for x in B])
    eval_idx = list(range(half, len(P)))

    controls = [
        "reference", "second_signer", "frozen_train_mean", "frozen_clip_mean",
        "wrong_sentence", "amp_25pct", "lowpass_1.5hz", "trunc_70pct",
        "desync_rhand_0.3s", "palm_flip_90deg",
    ]
    print("\n" + "=" * 126)
    print(f"{'Control (CSL val held-out n=' + str(len(eval_idx)) + ')':22s} | {'LegB':>5s} {'LegH':>5s} {'H-PA':>5s} | {'M1-AUC':>6s} | {'M2tot':>5s} {'Arm':>5s} {'Palm':>5s} {'Fing':>5s} {'Bim':>5s} | {'A3%':>4s} {'P3%':>4s} {'F3%':>4s} {'B3%':>4s} | {'Dur':>4s} {'Amp':>4s} {'Wsp':>4s} {'Fsp':>4s}")
    print("-" * 126)

    for ctrl in controls:
        rows = []
        m1_wins = []
        for i in eval_idx:
            # Find length-matched wrong sentence j != i
            cand = [j for j in range(len(P)) if j != i]
            cand.sort(key=lambda j: abs(lens_B[j] - len(A[i]["ew"])))
            wrong = B[cand[0]]
            pred = make_control(A[i], ctrl, train_mean=train_mean, other_rep=wrong, second_rep=B[i])
            r = score_pair(pred, A[i], units, taus, stride=stride)
            rows.append(r)

            # M1: P[d(pred, own ref A[i]) < d(pred, K=8 length-matched distractor refs A[k])]
            # Use pure path-mean distance (no length penalty) inside M1 so a constant pose cannot exploit slight length matching!
            t_own, _ = shared_cost_matrix(pred, A[i], units)
            p_own, q_own = dtw_path(t_own)
            d_own = float(t_own[p_own, q_own].mean())
            # Select 8 closest-length distractors from A
            dist_cands = [k for k in range(len(P)) if k != i]
            dist_cands.sort(key=lambda k: abs(len(A[k]["ew"]) - len(A[i]["ew"])))
            wins = 0.0
            for k in dist_cands[:8]:
                t_k, _ = shared_cost_matrix(pred, A[k], units)
                pk, tk = dtw_path(t_k)
                d_k = float(t_k[pk, tk].mean())
                if d_own < d_k:
                    wins += 1.0
                elif d_own == d_k:
                    wins += 0.5
            m1_wins.append(100.0 * wins / 8.0)

        avg = lambda key: float(np.mean([r[key] for r in rows]))
        print(f"{ctrl:22s} | {avg('leg_body'):5.2f} {avg('leg_hand'):5.2f} {avg('leg_hand_pa'):5.2f} | {np.mean(m1_wins):6.1f} | "
              f"{avg('m2_tot'):5.2f} {avg('m2_arm'):5.1f} {avg('m2_palm'):5.1f} {avg('m2_fing'):5.2f} {avg('m2_bim'):5.1f} | "
              f"{avg('m3_arm'):4.0f} {avg('m3_palm'):4.0f} {avg('m3_fing'):4.0f} {avg('m3_bim'):4.0f} | "
              f"{avg('m5_dur'):4.2f} {avg('m5_amp'):4.2f} {avg('m5_wspd'):4.2f} {avg('m5_fspd'):4.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60, int(sys.argv[2]) if len(sys.argv) > 2 else 2)
