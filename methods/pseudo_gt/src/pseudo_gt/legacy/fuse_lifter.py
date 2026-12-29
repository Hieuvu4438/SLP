"""Appearance-free multi-cue temporal 3D geometric fusion & calibrated uncertainty lifter (FuseLifter). (one GPU process)

Fuses ONLY signer-invariant, appearance-free geometric observations:
  1. RTMW-x 2D whole-body keypoints + confidences (63 joints: body + face + hands)
  2. Pretrained monocular 3D body estimates + per-joint uncertainties from NLF-L (nonparam + optional param SMPL-X)
  3. Explicit geometric & kinematic invariants (2D apparent bone ratios, 3D bone-stretch residuals, contact proximity, velocities)
  4. Optional dense 3D pointmap cue (if validated by Ticket 5)

Key scientific mechanisms (each individually ablatable via CLI flags):
  - Residual 3D refinement anchored on NLF-L upper-body joints (starts near zero-shot 3D prior)
  - Consistent 3D+2D left-right mirror & virtual camera/scale/depth-jitter augmentation (eliminates left_near/right_far bias)
  - Physics-weighted two-camera supervision: downweights frames with large ray gap or forearm/upper-arm bone-length error
  - Kinematic bone-length constancy loss + temporal velocity loss (preserves fast signing peaks while removing jitter)
  - Heteroscedastic per-axis Laplace uncertainty + post-hoc temperature calibration on held-out training folds

usage:
  fuse_lifter.py train <name> [--steps 8000] [--seed 0] [--no-nlf] [--no-geom] [--no-phys-weight] [--no-bone-loss] [--no-mirror] [--shuffled-nlf]
  fuse_lifter.py apply <name> <corpus> <split> [--shuffled-nlf] [--nlf-step 1]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import OUT, how2sign_signer  # noqa: E402
from lifter import BODY, FACE, FLIP, HAND, SEE, TELL, UNIT, normal  # noqa: E402

# Upper-body 7 joints in TELL/COCO order vs SMPL-X 55-joint order:
# L_sh, R_sh, L_elb, R_elb, L_wri, R_wri, nose/eyes_mid
UB_COCO = np.array([5, 6, 7, 8, 9, 10, 0])
UB_SMPLX = np.array([16, 17, 18, 19, 20, 21])  # + eyes mid (23, 24) or head (15)
UB_FLIP = np.array([1, 0, 3, 2, 5, 4, 6])  # L<->R swap within the 7 upper-body joints
BONE_PAIRS = ((5, 7), (6, 8), (7, 9), (8, 10))  # L_upper, R_upper, L_fore, R_fore in COCO/TELL
_SMPLX_SKELETON = None


def _skeleton_templates():
    """Load rest joint templates J0 [55,3], J_shapedirs [55,3,10], and nose offset (v9120 - J15) once (< 5 ms)."""
    global _SMPLX_SKELETON
    if _SMPLX_SKELETON is None:
        z = np.load("/home/haipd/smplx/models/smplx/SMPLX_NEUTRAL.npz", allow_pickle=True)
        jr = np.asarray(z["J_regressor"], np.float32)  # [55, 10475]
        vt = np.asarray(z["v_template"], np.float32)
        sd = np.asarray(z["shapedirs"][:, :, :10], np.float32)
        j0 = jr @ vt
        js = np.einsum("jv,vck->jck", jr, sd)
        nose0 = vt[9120] - j0[15]
        nose_s = sd[9120] - js[15]
        _SMPLX_SKELETON = (j0, js, nose0, nose_s)
    return _SMPLX_SKELETON


def fast_smplx_ub(pose66, betas10):
    """Ultra-fast (< 0.5 ms/clip) exact SMPL-X upper-body FK for joints [16,17,18,19,20,21,nose] from NLF-L pose & betas."""
    j0, js, nose0, nose_s = _skeleton_templates()
    T = len(pose66)
    b = betas10.astype(np.float32)
    # Rest joints for indices needed in upper-body kinematic chain: 0,3,6,9,12,13,14,15,16,17,18,19,20,21
    need = (0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)
    J = {k: j0[k][None] + np.einsum("tc,kc->tk", b, js[k]) for k in need}
    R = Rotation.from_rotvec(pose66.astype(np.float64).reshape(-1, 3)).as_matrix().reshape(T, 22, 3, 3).astype(np.float32)
    p, g = {0: J[0]}, {0: R[:, 0]}
    chain = ((3, 0), (6, 3), (9, 6), (12, 9), (13, 9), (14, 9), (15, 12), (16, 13), (17, 14), (18, 16), (19, 17), (20, 18), (21, 19))
    for k, par in chain:
        rel = J[k] - J[par]
        p[k] = p[par] + np.einsum("tij,tj->ti", g[par], rel)
        g[k] = g[par] @ R[:, k]
    n_off = nose0[None] + np.einsum("tc,kc->tk", b, nose_s)
    p_nose = p[15] + np.einsum("tij,tj->ti", g[15], n_off)
    return np.stack([p[16], p[17], p[18], p[19], p[20], p[21], p_nose], 1).astype(np.float32)


def extract_nlf_ub(zb, n_frames):
    """Extract shoulder-centered, UNIT-scaled NLF-L nonparam [n,7,3], param [n,7,3], and doubt [n,7]."""
    j = zb["joints"].astype(np.float32)  # [M, 55, 3], camera axes (right, down, away) in metres
    d = zb["doubt"].astype(np.float32)   # [M, 55]
    step = int(zb["step"]) if "step" in zb else 1
    ub = np.concatenate([j[:, UB_SMPLX], j[:, 23:25].mean(1, keepdims=True)], 1)  # [M, 7, 3]
    du = np.concatenate([d[:, UB_SMPLX], d[:, 23:25].mean(1, keepdims=True)], 1)  # [M, 7]
    # Parametric SMPL-X upper body from pose+betas, aligned in axis sign to nonparam ub
    ub_p = fast_smplx_ub(zb["pose"], zb["betas"])
    # Check y/z sign vs nonparam ub (SMPL-X FK may have y-up vs camera y-down if global_orient uses OpenGL/OpenCV)
    # Using shoulder-to-nose vector y component to align sign once (proper rotation: flip y & z together -> det=+1!)
    if np.median(ub_p[:, 6, 1] - ub_p[:, :2, 1].mean(1)) * np.median(ub[:, 6, 1] - ub[:, :2, 1].mean(1)) < 0:
        ub_p = ub_p * np.array([1.0, -1.0, -1.0], np.float32)
    if step > 1 or len(ub) != n_frames:
        src_t = np.arange(len(ub), dtype=np.float32) * step
        dst_t = np.clip(np.arange(n_frames, dtype=np.float32), 0, src_t[-1])
        ub_out = np.empty((n_frames, 7, 3), np.float32)
        ubp_out = np.empty((n_frames, 7, 3), np.float32)
        du_out = np.empty((n_frames, 7), np.float32)
        for k in range(7):
            du_out[:, k] = np.interp(dst_t, src_t, du[:, k])
            for c in range(3):
                ub_out[:, k, c] = np.interp(dst_t, src_t, ub[:, k, c])
                ubp_out[:, k, c] = np.interp(dst_t, src_t, ub_p[:, k, c])
        ub, ub_p, du = ub_out, ubp_out, du_out
    # Normalize scale by clip median arm length (upper + forearm = 0.53 m)
    l_arm = np.linalg.norm(ub[:, 2] - ub[:, 0], axis=-1) + np.linalg.norm(ub[:, 4] - ub[:, 2], axis=-1)
    r_arm = np.linalg.norm(ub[:, 3] - ub[:, 1], axis=-1) + np.linalg.norm(ub[:, 5] - ub[:, 3], axis=-1)
    arm_med = float(np.median(0.5 * (l_arm + r_arm)))
    scale = 0.53 / max(arm_med, 0.25)
    ub_rel = (ub - ub[:, :2].mean(1, keepdims=True)) * scale / UNIT
    lp_arm = np.linalg.norm(ub_p[:, 2] - ub_p[:, 0], axis=-1) + np.linalg.norm(ub_p[:, 4] - ub_p[:, 2], axis=-1)
    rp_arm = np.linalg.norm(ub_p[:, 3] - ub_p[:, 1], axis=-1) + np.linalg.norm(ub_p[:, 5] - ub_p[:, 3], axis=-1)
    scale_p = 0.53 / max(float(np.median(0.5 * (lp_arm + rp_arm))), 0.25)
    ubp_rel = (ub_p - ub_p[:, :2].mean(1, keepdims=True)) * scale_p / UNIT
    du_scaled = (du * scale / UNIT).clip(0.0, 2.0)
    return ub_rel.astype(np.float32), ubp_rel.astype(np.float32), du_scaled.astype(np.float32)


def geom_features(p2, nlf_ub):
    """Compute 29 appearance-free kinematic, trigonometric foreshortening & contact invariants [T, 29]
    from normalized 2D p2 [T, 133, 2] and normalized NLF-L 3D upper body nlf_ub [T, 7, 3] (or None).
    """
    T = len(p2)
    # 1) Instantaneous 2D apparent bone lengths (4): L_ua, R_ua, L_fa, R_fa
    b2 = np.stack([np.linalg.norm(p2[:, b] - p2[:, a], axis=-1) for a, b in BONE_PAIRS], -1)  # [T, 4]
    # 2) Explicit trigonometric rigid-arm foreshortening magnitude (4): sqrt(max(L_max^2 - b2^2, 0))
    #    Use symmetric clip 95th percentile (pooled L/R upper arm and L/R forearm) as physical bone-length ceiling
    l_ua = max(float(np.percentile(b2[:, :2], 95)), 0.72)
    l_fa = max(float(np.percentile(b2[:, 2:], 95)), 0.62)
    l_ceil = np.array([l_ua, l_ua, l_fa, l_fa], np.float32)
    z_short = np.sqrt(np.maximum(l_ceil ** 2 - b2 ** 2, 0.0)).astype(np.float32)  # [T, 4]
    # 3) 2D contact proximity cues (3): L_wrist-nose, R_wrist-nose, L_wrist-R_wrist
    d_ln = np.linalg.norm(p2[:, 9] - p2[:, 0], axis=-1, keepdims=True)
    d_rn = np.linalg.norm(p2[:, 10] - p2[:, 0], axis=-1, keepdims=True)
    d_lr = np.linalg.norm(p2[:, 9] - p2[:, 10], axis=-1, keepdims=True)
    # 4) 2D wrist & elbow velocities (8)
    dp_ew = np.zeros((T, 8), np.float32)
    if T > 1:
        dp_ew[1:] = (p2[1:, [7, 8, 9, 10]] - p2[:-1, [7, 8, 9, 10]]).reshape(T - 1, 8)
    # 5) NLF-L 3D bone-length stretch residuals (4) + signed foreshortening depth (4) + NLF wrist depth velocities (2)
    if nlf_ub is not None:
        ub_pairs = ((0, 2), (1, 3), (2, 4), (3, 5))
        b3 = np.stack([np.linalg.norm(nlf_ub[:, b] - nlf_ub[:, a], axis=-1) for a, b in ub_pairs], -1)
        b3_res = b3 - np.median(b3, 0, keepdims=True)
        dz_nlf_bone = np.stack([nlf_ub[:, b, 2] - nlf_ub[:, a, 2] for a, b in ub_pairs], -1)
        z_kin_signed = (np.tanh(dz_nlf_bone / 0.15) * z_short).astype(np.float32)  # [T, 4]
        dz_w = np.zeros((T, 2), np.float32)
        if T > 1:
            dz_w[1:] = nlf_ub[1:, 4:6, 2] - nlf_ub[:-1, 4:6, 2]
    else:
        b3_res = np.zeros((T, 4), np.float32)
        z_kin_signed = np.zeros((T, 4), np.float32)
        dz_w = np.zeros((T, 2), np.float32)
    return np.concatenate([b2, z_short, d_ln, d_rn, d_lr, dp_ew, b3_res, z_kin_signed, dz_w], -1).astype(np.float32)


class FuseLifter(nn.Module):
    def __init__(self, d=384, n=6, heads=6, use_nlf=True, use_param=True, use_geom=True):
        super().__init__()
        self.use_nlf = use_nlf
        self.use_param = use_param and use_nlf
        self.use_geom = use_geom
        in_dim = len(SEE) * 3
        if use_nlf:
            in_dim += 7 * 4 + 1  # nonparam 7*(xyz + doubt) + nlf_present flag
            if self.use_param:
                in_dim += 7 * 6  # param 7*xyz + (nonparam - param) disagreement 7*xyz
        if use_geom:
            in_dim += 29
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, d))
        self.register_buffer("freq", torch.exp(torch.linspace(np.log(0.02), np.log(3.0), d // 2)))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.15, "gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, n, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(TELL) * 6))
        # Initialize residual head small on the 7 upper-body xyz channels so we start near the NLF-L prior
        if use_nlf:
            with torch.no_grad():
                w_v = self.out[1].weight.view(len(TELL), 6, d)
                b_v = self.out[1].bias.view(len(TELL), 6)
                w_v[UB_COCO, :3] *= 0.05
                b_v[UB_COCO, :3].zero_()

    def forward(self, p, c, t, pad=None, nlf=None, nlf_p=None, nlf_d=None, nlf_on=None, geom=None):
        parts = [(p * (c[..., None] > 0)).flatten(2), c]
        if self.use_nlf:
            on = nlf_on[:, None, None]  # [B, 1, 1]
            n_xyz = nlf * on[..., None]
            n_dbt = nlf_d * on
            parts.extend([n_xyz.flatten(2), n_dbt, on.expand(p.shape[0], p.shape[1], 1)])
            if self.use_param:
                np_xyz = nlf_p * on[..., None]
                parts.extend([np_xyz.flatten(2), (n_xyz - np_xyz).flatten(2)])
        if self.use_geom:
            parts.append(geom)
        x = torch.cat(parts, -1)
        e = t[..., None] * self.freq
        h = self.inp(x) + torch.cat([e.sin(), e.cos()], -1)
        h = self.net(h, src_key_padding_mask=pad)
        y = self.out(h).view(*h.shape[:2], len(TELL), 6)
        pred = y[..., :3]
        if self.use_nlf:
            # Residual connection anchored on average of nonparam & param (or nonparam if --no-param)
            base_ub = 0.5 * (nlf + nlf_p) if self.use_param else nlf
            base = torch.zeros_like(pred)
            base[:, :, UB_COCO] = (base_ub * nlf_on[:, None, None, None]).to(pred.dtype)
            pred = pred + base
        return pred, y[..., 3:].clamp(-6, 2)


def compute_phys_weights(x, c, g):
    """Per-frame, per-joint physical reliability weight [T, 133] from ray gap & arm bone-length constancy."""
    base_ok = (c > 3.5) & (g < 0.03) & (np.abs(x[..., 2] - np.median(x[:, 5:7, 2])) < 1.2)
    w = base_ok.astype(np.float32) * np.exp(-np.clip(g, 0, 0.1) / 0.015).astype(np.float32)
    # Downweight elbows/wrists/hands when arm bone lengths deviate from clip median (occluded far-hand spikes!)
    for a, b, affected in (
        (5, 7, [7]),
        (6, 8, [8]),
        (7, 9, [9] + list(range(91, 112))),
        (8, 10, [10] + list(range(112, 133))),
    ):
        ok_b = base_ok[:, a] & base_ok[:, b]
        if ok_b.sum() >= 15:
            L = np.linalg.norm(x[:, b] - x[:, a], axis=-1)
            med = float(np.median(L[ok_b]))
            dl = np.abs(L - med)
            bw = np.where(dl < 0.045, np.exp(-dl / 0.025), 0.0).astype(np.float32)
            for j in affected:
                w[:, j] *= bw
    return w


def load_train(use_nlf=True, phys_weight=True, exclude_unseen=True):
    from clips import corpus

    base = OUT / "observations/how2sign/train"
    vid_map = {c["name"]: c["signer"] for c in corpus("how2sign", "train")}
    rows = []
    for f in sorted((base / "two_camera").glob("*.npz")):
        if exclude_unseen and how2sign_signer(f.stem) in (1, 2, 3):
            continue
        if use_nlf and not (base / "body" / f.name).exists():
            continue
        z = np.load(f)
        t = z["frame"]
        if len(t) < 32:
            continue
        k = np.load(base / "points" / f.name)
        x, c, g = z["points"].astype(np.float32), z["conf"].astype(np.float32), z["gap"].astype(np.float32)
        if phys_weight:
            w = compute_phys_weights(x, c, g)
        else:
            w = ((c > 3.5) & (g < 0.03) & (np.abs(x[..., 2] - np.median(x[:, 5:7, 2])) < 1.2)).astype(np.float32)
        nlf_ub = nlf_p = nlf_d = None
        if use_nlf:
            zb = np.load(base / "body" / f.name)
            ub_full, ubp_full, du_full = extract_nlf_ub(zb, len(k["points"]))
            nlf_ub, nlf_p, nlf_d = ub_full[t], ubp_full[t], du_full[t]
        rows.append(dict(
            name=f.stem, signer=how2sign_signer(f.stem), video=vid_map.get(f.stem, f.stem),
            p=k["points"][t].astype(np.float32), pc=k["conf"][t].astype(np.float32),
            x=x, w=w, nlf=nlf_ub, nlf_p=nlf_p, nlf_d=nlf_d,
        ))
    return rows


def sample_window(r, T, rng, use_nlf=True, use_geom=True, allow_mirror=True, nlf_src=None):
    n = len(r["p"])
    step = rng.choice([1, 1, 1, 2])
    a = rng.integers(0, max(1, n - T * step + 1))
    q = slice(a, a + T * step, step)
    x, w, pc, p = r["x"][q].copy(), r["w"][q].copy(), r["pc"][q].copy(), r["p"][q].copy()
    both = (w[:, 5] > 0) & (w[:, 6] > 0)
    if not both.any():
        return None
    nlf = nlf_p = nlf_d = None
    if use_nlf:
        src = nlf_src if nlf_src is not None else r
        idx = np.minimum(np.arange(q.start, q.stop, step)[: len(p)], len(src["nlf"]) - 1)
        nlf, nlf_p, nlf_d = src["nlf"][idx].copy(), src["nlf_p"][idx].copy(), src["nlf_d"][idx].copy()

    on = use_nlf and (rng.random() < 0.85)  # 15% modality dropout -> graceful fallback
    y = (x - x[:, 5:7].mean(1, keepdims=True)) / UNIT
    w = w * both[:, None]

    if not on and rng.random() < 0.6:
        c = np.median(x[:, 5:7].mean(1), 0)
        ang = rng.normal(0, [0.2, 0.2, 0.06])
        Rm = Rotation.from_euler("xyz", ang).as_matrix().T.astype(np.float32)
        xr = (x - c) @ Rm
        D = float(np.exp(rng.uniform(np.log(1.2), np.log(6.0))))
        p = xr[..., :2] / np.maximum(1 + xr[..., 2:] / D, 0.3) * 600
        ok_b = w > 0
        pc = np.where(ok_b, pc, 0)
        p[~ok_b] = 0
        y = (xr - xr[:, 5:7].mean(1, keepdims=True)) / UNIT
    elif on:
        # Small consistent in-plane roll (keeps 2D and 3D 100% projectively aligned!) + NLF depth scale/bias/noise jitter
        if rng.random() < 0.5:
            theta = float(rng.normal(0, 0.08))
            c_, s_ = np.cos(theta), np.sin(theta)
            R2 = np.array([[c_, -s_], [s_, c_]], np.float32)
            R3 = np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]], np.float32)
            m2 = np.median((p[:, 5] + p[:, 6]) / 2, 0)
            p = (p - m2) @ R2 + m2
            nlf = nlf @ R3
            nlf_p = nlf_p @ R3
            y = y @ R3
        if rng.random() < 0.6:
            g_z = float(rng.uniform(0.92, 1.08))
            b_z = float(rng.normal(0, 0.03))
            sig = float(rng.uniform(0.0, 0.03))
            nlf[..., 2] = nlf[..., 2] * g_z + b_z
            nlf_p[..., 2] = nlf_p[..., 2] * g_z + b_z
            nlf += rng.normal(0, sig, nlf.shape).astype(np.float32)
            nlf_p += rng.normal(0, sig, nlf_p.shape).astype(np.float32)

    p, _, _ = normal(p, pc)
    p = p + rng.normal(0, rng.choice([0.003, 0.008, 0.015]), p.shape).astype(np.float32)

    if allow_mirror and rng.random() < 0.5:
        p = p[:, FLIP] * np.array([-1.0, 1.0], np.float32)
        pc = pc[:, FLIP]
        y = y[:, FLIP] * np.array([-1.0, 1.0, 1.0], np.float32)
        w = w[:, FLIP]
        if use_nlf:
            nlf = nlf[:, UB_FLIP] * np.array([-1.0, 1.0, 1.0], np.float32)
            nlf_p = nlf_p[:, UB_FLIP] * np.array([-1.0, 1.0, 1.0], np.float32)
            nlf_d = nlf_d[:, UB_FLIP]

    pc = np.clip(pc / 6.0, 0.0, 1.0)
    for h in (slice(91, 112), slice(112, 133)):
        if rng.random() < 0.2:
            s = rng.integers(0, len(pc))
            pc[s : s + rng.integers(1, 20), h] = 0

    g_feat = geom_features(p, nlf if on else None) if use_geom else np.zeros((len(p), 29), np.float32)

    m = len(p)
    P = np.zeros((T, len(SEE), 2), np.float32)
    C = np.zeros((T, len(SEE)), np.float32)
    Y = np.zeros((T, len(TELL), 3), np.float32)
    W = np.zeros((T, len(TELL)), np.float32)
    M = np.ones(T, bool)
    N_xyz = np.zeros((T, 7, 3), np.float32)
    Np_xyz = np.zeros((T, 7, 3), np.float32)
    N_d = np.zeros((T, 7), np.float32)
    G = np.zeros((T, 29), np.float32)

    P[:m], C[:m], Y[:m], W[:m], M[:m] = p[:, SEE], pc[:, SEE], y[:, TELL], w[:, TELL], False
    if use_nlf and on:
        N_xyz[:m], Np_xyz[:m], N_d[:m] = nlf, nlf_p, nlf_d
    G[:m] = g_feat
    return P, C, Y, W, M, np.arange(T, dtype=np.float32) * float(step), N_xyz, Np_xyz, N_d, np.float32(on), G


def compute_loss(net, b, bone_loss=True, motion_loss=True, vel_weight=0.25):
    P, C, Y, W, M, t, N_xyz, Np_xyz, N_d, on, G = b
    pred, log_s = net(P, C, t, M, N_xyz, Np_xyz, N_d, on, G)
    e = (pred - Y).abs()
    nll = (e * torch.exp(-log_s) + log_s) * W[..., None]
    denom = W.sum().clamp(min=1.0)
    loss = nll.sum() / denom / 3.0

    # Multi-scale temporal delta + window-centered arm depth movement loss (invariant to per-clip torso lean/bias!)
    if motion_loss:
        for lag, lw in ((1, vel_weight), (4, 0.35), (12, 0.35)):
            wv = torch.minimum(W[:, lag:], W[:, :-lag])
            dv = ((pred[:, lag:] - pred[:, :-lag]) - (Y[:, lag:] - Y[:, :-lag])).abs() * wv[..., None]
            loss = loss + lw * dv.sum() / wv.sum().clamp(min=1.0) / 3.0
        # Window-centered L2 loss specifically on upper-body arms (elbows + wrists, joints 7..10) along depth
        w_arm = W[:, :, 7:11]  # [B, T, 4]
        ws = w_arm.sum(1, keepdim=True).clamp(min=1.0)
        py_z = pred[:, :, 7:11, 2]
        ty_z = Y[:, :, 7:11, 2]
        py_c = py_z - (py_z * w_arm).sum(1, keepdim=True) / ws
        ty_c = ty_z - (ty_z * w_arm).sum(1, keepdim=True) / ws
        loss = loss + 1.5 * (((py_c - ty_c) ** 2) * w_arm).sum() / w_arm.sum().clamp(min=1.0)
    elif vel_weight > 0:
        wv = torch.minimum(W[:, 1:], W[:, :-1])
        dv = ((pred[:, 1:] - pred[:, :-1]) - (Y[:, 1:] - Y[:, :-1])).abs() * wv[..., None]
        loss = loss + vel_weight * dv.sum() / wv.sum().clamp(min=1.0) / 3.0

    if bone_loss:
        bl = 0.0
        for a, b_j in BONE_PAIRS:
            wb = torch.minimum(W[:, :, a], W[:, :, b_j])
            lp = (pred[:, :, b_j] - pred[:, :, a]).norm(dim=-1)
            lt = (Y[:, :, b_j] - Y[:, :, a]).norm(dim=-1)
            bl = bl + ((lp - lt).abs() * wb).sum() / wb.sum().clamp(min=1.0)
        loss = loss + 0.5 * (bl / len(BONE_PAIRS))

    mae_cm = (e * W[..., None]).sum((0, 1, 2)) / denom * UNIT * 100.0
    return loss, mae_cm


def calibrate_tau(net_ema, calib_rows, use_geom, device="cuda"):
    """Fit 3 per-axis Laplace temperature scalars [tau_x, tau_y, tau_z] on held-out training videos
    (NEVER touching val signers 1-3!) so that P(|e_a| <= tau_a * doubt_a) == 63.2% (1 - 1/e) on wrists/elbows.
    """
    net_ema.eval()
    ratios = [[], [], []]
    for r in calib_rows:
        # Run predict_clip on the synced frames of the held-out calibration clip
        pred, dbt = predict_clip(net_ema, r["p"], r["pc"].astype(np.float64), r["nlf"], r["nlf_p"], r["nlf_d"], use_geom=use_geom, fps=24.0, device=device)
        y = r["x"][:, TELL] - r["x"][:, 5:7].mean(1, keepdims=True)  # metres
        w = r["w"][:, TELL]
        both = (w[:, 5] > 0) & (w[:, 6] > 0)
        for j in (7, 8, 9, 10):  # elbows & wrists
            m = both & (w[:, j] > 0.3)
            if m.sum() > 10:
                err = np.abs(pred[m, j] - y[m, j])
                d = np.maximum(dbt[m, j], 1e-4)
                for a in range(3):
                    ratios[a].append(err[:, a] / d[:, a])
    if not ratios[0]:
        return [1.0, 1.0, 1.0]
    # Exact 63.21th percentile of |e|/d gives P(|e| <= tau * d) = 63.21% (Laplace 1-sigma!)
    tau = [float(np.clip(np.percentile(np.concatenate(ratios[a]), 63.21), 0.5, 4.0)) for a in range(3)]
    return tau


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    all_data = load_train(use_nlf=args.use_nlf, phys_weight=args.phys_weight, exclude_unseen=True)
    if not all_data:
        raise RuntimeError("No training clips found! Run observe_body.py on train first.")

    # Hold out 10% of source videos (stratified by signer, deterministic) strictly for internal uncertainty calibration
    vids_by_s = {}
    for r in all_data:
        vids_by_s.setdefault(r["signer"], set()).add(r["video"])
    calib_vids = set()
    rng_sp = np.random.default_rng(42)
    for s, vs in sorted(vids_by_s.items()):
        vs_l = sorted(vs)
        if len(vs_l) >= 4:
            k_cal = max(1, int(round(0.10 * len(vs_l))))
            calib_vids.update(rng_sp.choice(vs_l, k_cal, replace=False).tolist())
    data = [r for r in all_data if r["video"] not in calib_vids]
    calib_rows = [r for r in all_data if r["video"] in calib_vids]

    by_s = {}
    for i, r in enumerate(data):
        by_s.setdefault(r["signer"], []).append(i)
    w = np.zeros(len(data), float)
    for s, idxs in by_s.items():
        tot_f = sum(len(data[i]["p"]) for i in idxs)
        s_share = tot_f ** 0.65
        for i in idxs:
            w[i] = s_share * (len(data[i]["p"]) / tot_f)
    w /= w.sum()
    print(f"FuseLifter '{args.name}': {len(data)} train clips ({len(calib_rows)} held-out calib clips across {len(calib_vids)} vids), {sum(len(r['p']) for r in data)} frames, signers={ {s: len(v) for s, v in sorted(by_s.items())} }", flush=True)
    print(f"  flags: use_nlf={args.use_nlf} use_param={args.use_param} use_geom={args.use_geom} phys_weight={args.phys_weight} bone_loss={args.bone_loss} motion_loss={args.motion_loss} mirror={args.mirror} shuffled_nlf={args.shuffled_nlf} seed={args.seed} steps={args.steps}", flush=True)

    net = FuseLifter(use_nlf=args.use_nlf, use_param=args.use_param, use_geom=args.use_geom).cuda()
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.03, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, i / 400) * 0.5 * (1 + np.cos(np.pi * min(1.0, i / args.steps))))

    def gather(L):
        return [torch.from_numpy(np.stack(a)).cuda() for a in zip(*L)]

    def make_batch(seed):
        g = np.random.default_rng(seed)
        out = []
        while len(out) < args.batch_size:
            i = int(g.choice(len(data), p=w))
            j = int(g.integers(len(data))) if args.shuffled_nlf else i
            s = sample_window(data[i], args.T, g, use_nlf=args.use_nlf, use_geom=args.use_geom, allow_mirror=args.mirror, nlf_src=data[j] if args.shuffled_nlf else None)
            if s is not None:
                out.append(s)
        return out

    t0, log = time.time(), []
    with ThreadPoolExecutor(4) as pool:
        ahead = [pool.submit(make_batch, args.seed * 100000 + i) for i in range(8)]
        for i in range(args.steps):
            b = gather(ahead.pop(0).result())
            ahead.append(pool.submit(make_batch, args.seed * 100000 + i + 8))
            with torch.autocast("cuda", torch.bfloat16):
                loss, mae = compute_loss(net, b, bone_loss=args.bone_loss, motion_loss=args.motion_loss)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                decay = min(0.998, (1 + i) / (10 + i))
                for k, v in net.state_dict().items():
                    ema[k].lerp_(v, 1 - decay) if v.is_floating_point() else ema[k].copy_(v)
            log.append([float(loss.detach()), *mae.detach().tolist()])
            if (i + 1) % 1000 == 0 or i + 1 == args.steps:
                m = np.mean(log[-500:], 0)
                print(f"  step {i+1:5d}/{args.steps} | loss {m[0]:+.3f} | MAE across/up/depth {m[1]:.2f}/{m[2]:.2f}/{m[3]:.2f} cm | {(time.time()-t0)/60:.1f} min", flush=True)

    # Calibrate uncertainty temperature tau on held-out training videos using EMA weights
    net_ema = FuseLifter(use_nlf=args.use_nlf, use_param=args.use_param, use_geom=args.use_geom).cuda().eval()
    net_ema.load_state_dict(ema)
    tau = calibrate_tau(net_ema, calib_rows, args.use_geom) if calib_rows and not args.shuffled_nlf else [1.0, 1.0, 1.0]
    print(f"  Calibrated per-axis Laplace tau (on {len(calib_rows)} held-out train clips): {[round(v, 3) for v in tau]}", flush=True)

    folder = OUT / "models" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(ema, folder / "model.pt")
    info = vars(args) | dict(clips=len(data), calib_clips=len(calib_rows), frames=sum(len(r["p"]) for r in data), tau=tau, signers={str(s): len(v) for s, v in sorted(by_s.items())})
    (folder / "info.json").write_text(json.dumps(info, indent=2))
    print(f"Saved model to {folder}", flush=True)


@torch.no_grad()
def predict_clip(net, points, conf, nlf_ub, nlf_p, nlf_d, use_geom=True, fps=24.0, T=96, device="cuda"):
    p, _, _ = normal(points.astype(np.float64), conf)
    p = p.astype(np.float32)
    c = np.clip(conf / 6.0, 0.0, 1.0).astype(np.float32)
    n = len(p)
    on = nlf_ub is not None and net.use_nlf
    g_feat = geom_features(p, nlf_ub if on else None) if use_geom else np.zeros((n, 29), np.float32)

    P = torch.from_numpy(p[:, SEE]).to(device)
    C = torch.from_numpy(c[:, SEE]).to(device)
    G = torch.from_numpy(g_feat).to(device)
    N_xyz = torch.from_numpy(nlf_ub if on else np.zeros((n, 7, 3), np.float32)).to(device)
    Np_xyz = torch.from_numpy(nlf_p if on else np.zeros((n, 7, 3), np.float32)).to(device)
    N_d = torch.from_numpy(nlf_d if on else np.zeros((n, 7), np.float32)).to(device)
    on_t = torch.tensor([1.0 if on else 0.0], device=device)

    y = torch.zeros(n, len(TELL), 3, device=device)
    s = torch.zeros(n, len(TELL), 3, device=device)
    w = torch.zeros(n, 1, 1, device=device)
    for a in range(0, max(1, n - T // 2), T // 2):
        s0 = max(0, min(a, n - T))
        q = slice(s0, min(n, s0 + T))
        t = torch.arange(q.stop - q.start, device=device, dtype=torch.float32)[None] * 25.0 / fps
        u, v = net(P[q][None], C[q][None], t, None, N_xyz[q][None], Np_xyz[q][None], N_d[q][None], on_t, G[q][None])
        h = torch.hann_window(q.stop - q.start + 2, device=device)[1:-1, None, None] + 1e-3
        y[q] += u[0] * h
        s[q] += v[0].exp() * h
        w[q] += h
    return (y / w * UNIT).cpu().numpy(), (s / w * UNIT).cpu().numpy()


def apply(args):
    fps = {"csl": 30.0, "how2sign": 24.0, "sgnify": 30.0}[args.corpus]
    folder = OUT / "models" / args.name
    info = json.loads((folder / "info.json").read_text())
    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    net = FuseLifter(use_nlf=info["use_nlf"], use_param=info.get("use_param", True), use_geom=info["use_geom"]).to(dev).eval()
    net.load_state_dict(torch.load(folder / "model.pt", map_location=dev, weights_only=True))

    base = OUT / "observations" / args.corpus / args.split
    suffix = "_shuffled" if args.shuffled_nlf else (f"_step{args.nlf_step}" if args.nlf_step > 1 else "")
    to = base / (args.name + suffix)
    to.mkdir(parents=True, exist_ok=True)
    F_ = sorted((base / "points").glob("*.npz"))
    if info["use_nlf"]:
        F_ = [f for f in F_ if (base / "body" / f.name).exists()]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(F_)) if args.shuffled_nlf else np.arange(len(F_))
    for i, f in enumerate(F_):
        k = np.load(f)
        nlf_ub = nlf_p = nlf_d = None
        if info["use_nlf"]:
            src_f = F_[int(perm[i])] if args.shuffled_nlf else f
            if args.shuffled_nlf and src_f == f and len(F_) > 1:
                src_f = F_[(i + len(F_) // 2) % len(F_)]
            zb = np.load(base / "body" / src_f.name)
            if args.nlf_step > 1:
                zb = dict(
                    joints=zb["joints"][:: args.nlf_step], doubt=zb["doubt"][:: args.nlf_step],
                    pose=zb["pose"][:: args.nlf_step], betas=zb["betas"][:: args.nlf_step],
                    step=int(zb["step"]) * args.nlf_step if "step" in zb else args.nlf_step,
                )
            nlf_ub, nlf_p, nlf_d = extract_nlf_ub(zb, len(k["points"]))
        x, s = predict_clip(net, k["points"], k["conf"].astype(np.float64), nlf_ub, nlf_p, nlf_d, use_geom=info["use_geom"], fps=fps, device=dev)
        tau = np.asarray(info.get("tau", [1.0, 1.0, 1.0]), np.float32).reshape(1, 1, 3)
        np.savez(to / f.name, points=x.astype(np.float32), doubt=(s * tau).astype(np.float16), doubt_raw=s.astype(np.float16))
    print(f"Applied {args.name}{suffix} to {len(F_)} clips of {args.corpus}/{args.split} ({dev})", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("name")
    pt.add_argument("--steps", type=int, default=8000)
    pt.add_argument("--batch-size", type=int, default=64)
    pt.add_argument("--T", type=int, default=96)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--no-nlf", dest="use_nlf", action="store_false")
    pt.add_argument("--no-param", dest="use_param", action="store_false")
    pt.add_argument("--no-geom", dest="use_geom", action="store_false")
    pt.add_argument("--no-phys-weight", dest="phys_weight", action="store_false")
    pt.add_argument("--no-bone-loss", dest="bone_loss", action="store_false")
    pt.add_argument("--no-motion-loss", dest="motion_loss", action="store_false")
    pt.add_argument("--no-mirror", dest="mirror", action="store_false")
    pt.add_argument("--shuffled-nlf", action="store_true")

    pa = sub.add_parser("apply")
    pa.add_argument("name")
    pa.add_argument("corpus")
    pa.add_argument("split")
    pa.add_argument("--shuffled-nlf", action="store_true")
    pa.add_argument("--nlf-step", type=int, default=1)
    pa.add_argument("--cpu", action="store_true")

    args = p.parse_args()
    train(args) if args.cmd == "train" else apply(args)


if __name__ == "__main__":
    main()
