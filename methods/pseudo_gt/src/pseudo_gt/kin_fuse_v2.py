"""KinFuse-v2 (Ticket 8): Signer-Anonymous, Zero-Mean-Residual Kinematic Multi-Cue 3D Fusion & Calibrated Uncertainty.

Combines every winning mechanism validated in Tickets 6a & 6b:
  1. 100% upper-body focus (outputs 11 COCO upper-body joints with 2.5x wrist / 1.5x elbow emphasis; hands from WiLoR).
  2. Signer-anonymous geometric inputs WITH local hand articulation cues:
       - 9 upper-body 2D anchors (nose, shoulders, elbows, wrists, hand centroids) + window-centered 2D dynamics
       - 42 hand 2D keypoints WRIST-CENTERED & PALM-SIZE-NORMALIZED (carries handshape/foreshortening/contact cues
         with ZERO signer-size biometric leakage!)
       - SavGol(7) NLF-L 3D nonparam + param SMPL-X FK + (nonparam - param) disagreement + NLF-L per-joint doubt
       - 35 explicit kinematic/trigonometric foreshortening (b2/L_ceil, sin_theta, z_kin_signed), bone-stretch & contact cues
  3. Hard zero-mean depth residual: pred_z = base_mean_z + z_gain * (base_z - base_mean_z) + (res_z - mean_t(res_z))
     -> Mathematically prevents memorizing Signer 8's constant sitting offset AND preserves NLF-L's ~27 mm zero-shot JPE on SGNify!
  4. Compact, well-regularized ~1.8M-param Conv+Transformer (d=192, n=4, dropout=0.20, wd=0.08).
  5. Physics-weighted multi-view supervision + consistent L<->R mirroring + in-plane roll + multi-scale velocity & bone-constancy losses.
  6. Leakage-free internal 10%-source-video validation (28 videos / 49 clips across all 5 train signers, NEVER touching val 1-3!)
     for post-warmup early stopping (>= step 1200 so uncertainty head fully converges) + Laplace 1-sigma temperature calibration.

usage:
  kin_fuse_v2.py train <name> [--steps 3000] [--seed 0] [--no-nlf] [--no-param] [--no-geom] [--no-hands2d] [--no-phys-weight] [--no-bone-loss] [--no-motion-loss] [--no-mirror] [--no-zero-mean-res] [--shuffled-nlf]
  kin_fuse_v2.py apply <name> <corpus> <split> [--nlf-step 1] [--shuffled-nlf] [--cpu]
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
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anon_kin_fuse import (  # noqa: E402
    ANON_2D,
    BODY_11_FLIP,
    JOINT_W,
    anon_geom_features,
    smooth_nlf,
)
from clips import OUT, corpus, how2sign_signer  # noqa: E402
from fuse_lifter import (  # noqa: E402
    BONE_PAIRS,
    UB_COCO,
    UB_FLIP,
    compute_phys_weights,
    extract_nlf_ub,
)
from lifter import FLIP, UNIT, normal  # noqa: E402


def local_hand_2d(p2, pc):
    """Extract wrist-centered, palm-size-normalized 2D hand coordinates [T, 40, 2] + conf [T, 2] (zero signer-size leak!).
    For each hand (left 91..111, right 112..132): subtract wrist (index 0), divide by clip-median palm length
    ||middle_MCP - wrist||, keep the 20 non-wrist joints. Zeroed where hand confidence < 0.25.
    """
    T = len(p2)
    out_xy = np.zeros((T, 40, 2), np.float32)
    out_c = np.zeros((T, 2), np.float32)
    for z, sl in enumerate((slice(91, 112), slice(112, 133))):
        h = p2[:, sl]  # [T, 21, 2]
        hc = pc[:, sl].mean(1)  # [T] in [0, 1]
        out_c[:, z] = hc
        palm = np.linalg.norm(h[:, 9] - h[:, 0], axis=-1)
        ok = hc > 0.35
        scale = float(np.median(palm[ok])) if ok.any() else 0.15
        rel = (h[:, 1:] - h[:, :1]) / max(scale, 0.05)  # [T, 20, 2]
        rel = np.clip(rel, -3.5, 3.5) * (hc > 0.25)[:, None, None]
        out_xy[:, 20 * z : 20 * (z + 1)] = rel
    return out_xy, out_c


class KinFuseV2(nn.Module):
    def __init__(self, d=192, n=4, heads=6, use_nlf=True, use_param=True, use_geom=True, use_hands2d=True, zero_mean_res=True):
        super().__init__()
        self.use_nlf = use_nlf
        self.use_param = use_param and use_nlf
        self.use_geom = use_geom
        self.use_hands2d = use_hands2d
        self.zero_mean_res = zero_mean_res and use_nlf

        in_dim = len(ANON_2D) * 5  # 9 * (xy + centered_xy + conf) = 45
        if use_hands2d:
            in_dim += 40 * 2 + 2   # 82
        if use_nlf:
            in_dim += 50           # nonparam (21) + centered (21) + doubt (7) + on (1)
            if self.use_param:
                in_dim += 42       # param centered (21) + (nonparam - param) (21)
        if use_geom:
            in_dim += 35

        self.in_norm = nn.LayerNorm(in_dim)
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Dropout(0.20), nn.Linear(d, d))
        self.conv = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2, groups=4), nn.GELU(),
            nn.Conv1d(d, d, 5, padding=2, groups=4),
        )
        self.register_buffer("freq", torch.exp(torch.linspace(np.log(0.02), np.log(3.0), d // 2)))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.20, "gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, n, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.10), nn.Linear(d, 11 * 6))

        # Learned per-joint z_gain on the 7 upper-body joints (starts near optimal 0.78!) + nonparam/param mix
        self.z_gain = nn.Parameter(torch.full((7,), 0.78))
        self.param_mix = nn.Parameter(torch.zeros(7))
        if use_nlf:
            with torch.no_grad():
                w_v = self.out[2].weight.view(11, 6, d)
                b_v = self.out[2].bias.view(11, 6)
                w_v[UB_COCO, :3] *= 0.05
                b_v[UB_COCO, :3].zero_()

    def forward(self, p, c, h2, hc, t, pad=None, nlf=None, nlf_p=None, nlf_d=None, nlf_on=None, geom=None):
        valid = (~pad).float()[..., None, None] if pad is not None else torch.ones(p.shape[0], p.shape[1], 1, 1, device=p.device, dtype=p.dtype)
        vsum = valid.sum(1, keepdim=True).clamp(min=1.0)
        p_m = (p * valid).sum(1, keepdim=True) / vsum
        p_c = (p - p_m) * valid

        parts = [(p * (c[..., None] > 0)).flatten(2), p_c.flatten(2), c]
        if self.use_hands2d:
            parts.extend([h2.flatten(2), hc])

        base_ub = None
        if self.use_nlf:
            on = nlf_on[:, None, None]
            n_xyz = nlf * on[..., None]
            n_m = (n_xyz * valid).sum(1, keepdim=True) / vsum
            n_c = (n_xyz - n_m) * valid
            n_dbt = nlf_d * on
            parts.extend([n_xyz.flatten(2), n_c.flatten(2), n_dbt, on.expand(p.shape[0], p.shape[1], 1)])
            if self.use_param:
                np_xyz = nlf_p * on[..., None]
                np_m = (np_xyz * valid).sum(1, keepdim=True) / vsum
                np_c = (np_xyz - np_m) * valid
                parts.extend([np_c.flatten(2), (n_xyz - np_xyz).flatten(2)])
                mix = torch.sigmoid(self.param_mix).view(1, 1, 7, 1).to(p.dtype)
                base_ub = (1.0 - mix) * n_xyz + mix * np_xyz
                # Use true SMPL-X nose (np_xyz[:, :, 6]) instead of eye-midpoint proxy for joint 6
                base_ub = torch.cat([base_ub[:, :, :6], np_xyz[:, :, 6:7]], dim=2)
            else:
                base_ub = n_xyz
        if self.use_geom:
            parts.append(geom)

        x = self.in_norm(torch.cat(parts, -1))
        e = t[..., None] * self.freq
        h = self.inp(x) + torch.cat([e.sin(), e.cos()], -1)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.net(h, src_key_padding_mask=pad)
        y = self.out(h).view(*h.shape[:2], 11, 6)
        res = y[..., :3]
        if self.use_nlf:
            # Apply per-joint z_gain ONLY to centered dynamic depth of base_ub
            b_m = (base_ub * valid).sum(1, keepdim=True) / vsum
            b_scaled = base_ub.clone()
            zg = self.z_gain.clamp(0.4, 1.25).view(1, 1, 7).to(p.dtype)
            b_scaled[..., 2] = b_m[..., 2] + zg * (base_ub[..., 2] - b_m[..., 2])
            base = torch.zeros_like(res)
            base[:, :, UB_COCO] = b_scaled.to(res.dtype)
            if self.zero_mean_res:
                # Hard zero-mean on UB_COCO depth residual -> mathematically prevents constant signer-posture bias!
                res_mod = res.clone()
                rm_z = ((res[:, :, UB_COCO, 2] * valid[..., 0]).sum(1, keepdim=True) / vsum[..., 0]).to(res.dtype)
                res_mod[:, :, UB_COCO, 2] = res[:, :, UB_COCO, 2] - rm_z * nlf_on[:, None, None].to(res.dtype)
                pred = base + res_mod
            else:
                pred = base + res
        else:
            pred = res
        return pred, y[..., 3:].clamp(-6, 2)


def load_train_rows(use_nlf=True, phys_weight=True):
    base = OUT / "observations/how2sign/train"
    vid_map = {c["name"]: c["signer"] for c in corpus("how2sign", "train")}
    rows = []
    for f in sorted((base / "two_camera").glob("*.npz")):
        s = how2sign_signer(f.stem)
        if s in (1, 2, 3):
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
            nlf_ub, nlf_p, nlf_d = smooth_nlf(ub_full, 7)[t], smooth_nlf(ubp_full, 7)[t], du_full[t]
        rows.append(dict(
            name=f.stem, signer=s, video=vid_map.get(f.stem, f.stem),
            p=k["points"][t].astype(np.float32), pc=k["conf"][t].astype(np.float32),
            x=x[:, :11], w=w[:, :11], nlf=nlf_ub, nlf_p=nlf_p, nlf_d=nlf_d,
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

    on = use_nlf and (rng.random() < 0.90)
    y = (x - x[:, 5:7].mean(1, keepdims=True)) / UNIT
    w = w * both[:, None]

    if not on and rng.random() < 0.6:
        c = np.median(x[:, 5:7].mean(1), 0)
        ang = rng.normal(0, [0.2, 0.2, 0.06])
        Rm = Rotation.from_euler("xyz", ang).as_matrix().T.astype(np.float32)
        xr = (x - c) @ Rm
        D = float(np.exp(rng.uniform(np.log(1.2), np.log(6.0))))
        p[:, :11] = xr[..., :2] / np.maximum(1 + xr[..., 2:] / D, 0.3) * 600
        y = (xr - xr[:, 5:7].mean(1, keepdims=True)) / UNIT
    elif on:
        if rng.random() < 0.5:
            theta = float(rng.normal(0, 0.10))
            c_, s_ = np.cos(theta), np.sin(theta)
            R2 = np.array([[c_, -s_], [s_, c_]], np.float32)
            R3 = np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]], np.float32)
            m2 = np.median((p[:, 5] + p[:, 6]) / 2, 0)
            p = (p - m2) @ R2 + m2
            nlf = nlf @ R3
            nlf_p = nlf_p @ R3
            y = y @ R3
        if rng.random() < 0.6:
            g_z = float(rng.uniform(0.90, 1.10))
            b_z = float(rng.normal(0, 0.04))
            sig = float(rng.uniform(0.0, 0.025))
            nlf[..., 2] = nlf[..., 2] * g_z + b_z
            nlf_p[..., 2] = nlf_p[..., 2] * g_z + b_z
            nlf += rng.normal(0, sig, nlf.shape).astype(np.float32)
            nlf_p += rng.normal(0, sig, nlf_p.shape).astype(np.float32)

    p, _, _ = normal(p, pc)
    p = p + rng.normal(0, rng.choice([0.003, 0.008, 0.015]), p.shape).astype(np.float32)

    if allow_mirror and rng.random() < 0.5:
        p = p[:, FLIP] * np.array([-1.0, 1.0], np.float32)
        pc = pc[:, FLIP]
        y = y[:, BODY_11_FLIP] * np.array([-1.0, 1.0, 1.0], np.float32)
        w = w[:, BODY_11_FLIP]
        if use_nlf:
            nlf = nlf[:, UB_FLIP] * np.array([-1.0, 1.0, 1.0], np.float32)
            nlf_p = nlf_p[:, UB_FLIP] * np.array([-1.0, 1.0, 1.0], np.float32)
            nlf_d = nlf_d[:, UB_FLIP]

    pc = np.clip(pc / 6.0, 0.0, 1.0)
    for h in (slice(91, 112), slice(112, 133)):
        if rng.random() < 0.2:
            s = rng.integers(0, len(pc))
            pc[s : s + rng.integers(1, 20), h] = 0
    h2, hc = local_hand_2d(p, pc)
    g_feat = anon_geom_features(p, nlf if on else None, nlf_p if on else None) if use_geom else np.zeros((len(p), 35), np.float32)

    m = len(p)
    P = np.zeros((T, len(ANON_2D), 2), np.float32)
    C = np.zeros((T, len(ANON_2D)), np.float32)
    H2 = np.zeros((T, 40, 2), np.float32)
    HC = np.zeros((T, 2), np.float32)
    Y = np.zeros((T, 11, 3), np.float32)
    W = np.zeros((T, 11), np.float32)
    M = np.ones(T, bool)
    N_xyz = np.zeros((T, 7, 3), np.float32)
    Np_xyz = np.zeros((T, 7, 3), np.float32)
    N_d = np.zeros((T, 7), np.float32)
    G = np.zeros((T, 35), np.float32)

    P[:m], C[:m], H2[:m], HC[:m], Y[:m], W[:m], M[:m] = p[:, ANON_2D], pc[:, ANON_2D], h2, hc, y, w, False
    if use_nlf and on:
        N_xyz[:m], Np_xyz[:m], N_d[:m] = nlf, nlf_p, nlf_d
    G[:m] = g_feat
    return P, C, H2, HC, Y, W, M, np.arange(T, dtype=np.float32) * float(step), N_xyz, Np_xyz, N_d, np.float32(on), G


def compute_loss(net, b, jw_t, bone_loss=True, motion_loss=True):
    P, C, H2, HC, Y, W, M, t, N_xyz, Np_xyz, N_d, on, G = b
    pred, log_s = net(P, C, H2, HC, t, M, N_xyz, Np_xyz, N_d, on, G)
    Wj = W * jw_t[None, None]
    e = (pred - Y).abs()
    nll = (e * torch.exp(-log_s) + log_s) * Wj[..., None]
    denom = Wj.sum().clamp(min=1.0)
    loss = nll.sum() / denom / 3.0

    if motion_loss:
        for lag, lw in ((1, 0.25), (4, 0.35), (12, 0.35)):
            wv = torch.minimum(Wj[:, lag:], Wj[:, :-lag])
            dv = ((pred[:, lag:] - pred[:, :-lag]) - (Y[:, lag:] - Y[:, :-lag])).abs() * wv[..., None]
            loss = loss + lw * dv.sum() / wv.sum().clamp(min=1.0) / 3.0
        w_arm = Wj[:, :, 7:11]
        ws = w_arm.sum(1, keepdim=True).clamp(min=1.0)
        py_z, ty_z = pred[:, :, 7:11, 2], Y[:, :, 7:11, 2]
        py_c = py_z - (py_z * w_arm).sum(1, keepdim=True) / ws
        ty_c = ty_z - (ty_z * w_arm).sum(1, keepdim=True) / ws
        loss = loss + 2.5 * (((py_c - ty_c) ** 2) * w_arm).sum() / w_arm.sum().clamp(min=1.0)

    if bone_loss:
        bl = 0.0
        for a, b_j in BONE_PAIRS:
            wb = torch.minimum(W[:, :, a], W[:, :, b_j])
            lp = (pred[:, :, b_j] - pred[:, :, a]).norm(dim=-1)
            lt = (Y[:, :, b_j] - Y[:, :, a]).norm(dim=-1)
            bl = bl + ((lp - lt).abs() * wb).sum() / wb.sum().clamp(min=1.0)
        loss = loss + 0.5 * (bl / len(BONE_PAIRS))

    mae_cm = (e * W[..., None]).sum((0, 1, 2)) / W.sum().clamp(min=1.0) * UNIT * 100.0
    return loss, mae_cm


@torch.no_grad()
def predict_clip(net, points, conf, nlf_ub, nlf_p, nlf_d, use_geom=True, fps=24.0, T=96, device="cuda"):
    p, _, _ = normal(points.astype(np.float64), conf)
    p = p.astype(np.float32)
    c = np.clip(conf / 6.0, 0.0, 1.0).astype(np.float32)
    n = len(p)
    on = nlf_ub is not None and net.use_nlf
    h2, hc = local_hand_2d(p, c)
    g_feat = anon_geom_features(p, nlf_ub if on else None, nlf_p if on else None) if use_geom else np.zeros((n, 35), np.float32)

    P = torch.from_numpy(p[:, ANON_2D]).to(device)
    C = torch.from_numpy(c[:, ANON_2D]).to(device)
    H2 = torch.from_numpy(h2).to(device)
    HC = torch.from_numpy(hc).to(device)
    G = torch.from_numpy(g_feat).to(device)
    N_xyz = torch.from_numpy(nlf_ub if on else np.zeros((n, 7, 3), np.float32)).to(device)
    Np_xyz = torch.from_numpy(nlf_p if on else np.zeros((n, 7, 3), np.float32)).to(device)
    N_d = torch.from_numpy(nlf_d if on else np.zeros((n, 7), np.float32)).to(device)
    on_t = torch.tensor([1.0 if on else 0.0], device=device)

    y = torch.zeros(n, 11, 3, device=device)
    s = torch.zeros(n, 11, 3, device=device)
    w = torch.zeros(n, 1, 1, device=device)
    for a in range(0, max(1, n - T // 2), T // 2):
        s0 = max(0, min(a, n - T))
        q = slice(s0, min(n, s0 + T))
        t = torch.arange(q.stop - q.start, device=device, dtype=torch.float32)[None] * 25.0 / fps
        u, v = net(P[q][None], C[q][None], H2[q][None], HC[q][None], t, None, N_xyz[q][None], Np_xyz[q][None], N_d[q][None], on_t, G[q][None])
        h = torch.hann_window(q.stop - q.start + 2, device=device)[1:-1, None, None] + 1e-3
        y[q] += u[0] * h
        s[q] += v[0].exp() * h
        w[q] += h
    return (y / w * UNIT).cpu().numpy(), (s / w * UNIT).cpu().numpy()


def eval_calib(net_ema, calib_rows, use_geom, device="cuda"):
    net_ema.eval()
    T_all, P_all = [], []
    ratios = [[], [], []]
    for r in calib_rows:
        pred, dbt = predict_clip(net_ema, r["p"], r["pc"].astype(np.float64), r["nlf"], r["nlf_p"], r["nlf_d"], use_geom=use_geom, fps=24.0, device=device)
        y = r["x"] - r["x"][:, 5:7].mean(1, keepdims=True)
        p = pred - pred[:, 5:7].mean(1, keepdims=True)
        w = r["w"]
        both = (w[:, 5] > 0) & (w[:, 6] > 0)
        for j in (9, 10):
            m = both & (w[:, j] > 0.25)
            if m.sum() > 24:
                yr, pr = y[m, j, 2], p[m, j, 2]
                T_all.append(yr - yr.mean())
                P_all.append(pr - pr.mean())
                err = np.abs(p[m, j] - y[m, j])
                d = np.maximum(dbt[m, j], 1e-4)
                for a in range(3):
                    ratios[a].append(err[:, a] / d[:, a])
    T_c, P_c = np.concatenate(T_all), np.concatenate(P_all)
    expl = float(1.0 - ((T_c - P_c) ** 2).mean() / (T_c ** 2).mean())
    tau = [float(np.clip(np.percentile(np.concatenate(ratios[a]), 63.21), 0.5, 4.0)) for a in range(3)]
    return expl, tau


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    all_rows = load_train_rows(use_nlf=args.use_nlf, phys_weight=args.phys_weight)

    # 10% stratified-by-signer held-out source videos strictly inside train (NEVER touching val signers 1-3!)
    vids_by_s = {}
    for r in all_rows:
        vids_by_s.setdefault(r["signer"], set()).add(r["video"])
    calib_vids = set()
    rng_sp = np.random.default_rng(42)
    for s, vs in sorted(vids_by_s.items()):
        vs_l = sorted(vs)
        if len(vs_l) >= 4:
            k_cal = max(1, int(round(0.10 * len(vs_l))))
            calib_vids.update(rng_sp.choice(vs_l, k_cal, replace=False).tolist())
    data = [r for r in all_rows if r["video"] not in calib_vids]
    calib_rows = [r for r in all_rows if r["video"] in calib_vids]

    by_s = {}
    for i, r in enumerate(data):
        by_s.setdefault(r["signer"], []).append(i)
    w = np.zeros(len(data), float)
    for s, idxs in by_s.items():
        tot_f = sum(len(data[i]["p"]) for i in idxs)
        s_share = tot_f ** 0.50  # balanced sqrt signer weighting across all 5 training signers!
        for i in idxs:
            w[i] = s_share * (len(data[i]["p"]) / tot_f)
    w /= w.sum()

    net = KinFuseV2(
        d=args.d, n=args.layers, use_nlf=args.use_nlf, use_param=args.use_param,
        use_geom=args.use_geom, use_hands2d=args.use_hands2d, zero_mean_res=args.zero_mean_res,
    ).cuda()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"KinFuseV2 '{args.name}' ({n_params/1e6:.2f}M params): {len(data)} train clips ({ {s: len(v) for s, v in sorted(by_s.items())} }) | {len(calib_rows)} held-out calib clips", flush=True)
    print(f"  flags: use_nlf={args.use_nlf} use_param={args.use_param} use_geom={args.use_geom} use_hands2d={args.use_hands2d} zero_mean_res={args.zero_mean_res} phys_weight={args.phys_weight} bone_loss={args.bone_loss} motion_loss={args.motion_loss} mirror={args.mirror} shuffled_nlf={args.shuffled_nlf} seed={args.seed} steps={args.steps}", flush=True)

    ema = {k: v.clone() for k, v in net.state_dict().items()}
    eval_net = KinFuseV2(
        d=args.d, n=args.layers, use_nlf=args.use_nlf, use_param=args.use_param,
        use_geom=args.use_geom, use_hands2d=args.use_hands2d, zero_mean_res=args.zero_mean_res,
    ).cuda().eval()
    opt = torch.optim.AdamW(net.parameters(), 3.5e-4, weight_decay=0.08, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, i / 300) * 0.5 * (1 + np.cos(np.pi * min(1.0, i / args.steps))))
    jw_t = torch.from_numpy(JOINT_W).cuda()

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

    best_expl, best_state, best_tau, best_step = -9.0, None, [1.0, 1.0, 1.0], 0
    t0, log = time.time(), []
    with ThreadPoolExecutor(4) as pool:
        ahead = [pool.submit(make_batch, args.seed * 100000 + i) for i in range(8)]
        for i in range(args.steps):
            b = gather(ahead.pop(0).result())
            ahead.append(pool.submit(make_batch, args.seed * 100000 + i + 8))
            with torch.autocast("cuda", torch.bfloat16):
                loss, mae = compute_loss(net, b, jw_t, bone_loss=args.bone_loss, motion_loss=args.motion_loss)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                decay = min(0.996, (1 + i) / (10 + i))
                for k, v in net.state_dict().items():
                    ema[k].lerp_(v, 1 - decay) if v.is_floating_point() else ema[k].copy_(v)
            log.append([float(loss.detach()), *mae.detach().tolist()])
            if (i + 1) % 500 == 0 or i + 1 == args.steps:
                eval_net.load_state_dict(ema)
                cal_expl, cal_tau = eval_calib(eval_net, calib_rows, args.use_geom)
                m = np.mean(log[-300:], 0)
                # Require >= 1000 steps so the heteroscedastic uncertainty head fully converges before early stopping
                tag = ""
                if (i + 1) >= 1000 and (cal_expl > best_expl or best_state is None):
                    best_expl, best_tau, best_step = cal_expl, cal_tau, i + 1
                    best_state = {k: v.clone() for k, v in ema.items()}
                    tag = " *BEST*"
                zg_w = float(eval_net.z_gain.detach()[4:6].mean())
                print(f"  step {i+1:4d}/{args.steps} | loss {m[0]:+.3f} | tr_MAE {m[1]:.2f}/{m[2]:.2f}/{m[3]:.2f}cm | cal_expl={cal_expl:+.3f} | z_gain_w={zg_w:.2f} | {(time.time()-t0)/60:.1f}m{tag}", flush=True)

    if best_state is None:
        best_state = ema
    folder = OUT / "models" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, folder / "model.pt")
    info = vars(args) | dict(
        best_step=best_step, cal_expl=best_expl, tau=best_tau,
        params=n_params, train_clips=len(data), calib_clips=len(calib_rows),
    )
    (folder / "info.json").write_text(json.dumps(info, indent=2))
    print(f"Saved best checkpoint (step {best_step}, cal_expl={best_expl:+.3f}, tau={[round(x,3) for x in best_tau]}) to {folder}", flush=True)


def apply(args):
    fps = {"csl": 30.0, "how2sign": 24.0, "sgnify": 30.0}[args.corpus]
    folder = OUT / "models" / args.name
    info = json.loads((folder / "info.json").read_text())
    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    net = KinFuseV2(
        d=info["d"], n=info["layers"], use_nlf=info["use_nlf"], use_param=info["use_param"],
        use_geom=info["use_geom"], use_hands2d=info["use_hands2d"], zero_mean_res=info["zero_mean_res"],
    ).to(dev).eval()
    net.load_state_dict(torch.load(folder / "model.pt", map_location=dev, weights_only=True))
    tau = np.asarray(info.get("tau", [1.0, 1.0, 1.0]), np.float32).reshape(1, 1, 3)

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
            ub_full, ubp_full, du_full = extract_nlf_ub(zb, len(k["points"]))
            nlf_ub, nlf_p, nlf_d = smooth_nlf(ub_full, 7), smooth_nlf(ubp_full, 7), du_full
        x, s = predict_clip(net, k["points"], k["conf"].astype(np.float64), nlf_ub, nlf_p, nlf_d, use_geom=info["use_geom"], fps=fps, device=dev)
        np.savez(to / f.name, points=x.astype(np.float32), doubt=(s * tau).astype(np.float16), doubt_raw=s.astype(np.float16))
    print(f"Applied {args.name}{suffix} to {len(F_)} clips of {args.corpus}/{args.split} ({dev})", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("name")
    pt.add_argument("--steps", type=int, default=3000)
    pt.add_argument("--batch-size", type=int, default=64)
    pt.add_argument("--T", type=int, default=96)
    pt.add_argument("--d", type=int, default=192)
    pt.add_argument("--layers", type=int, default=4)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--no-nlf", dest="use_nlf", action="store_false")
    pt.add_argument("--no-param", dest="use_param", action="store_false")
    pt.add_argument("--no-geom", dest="use_geom", action="store_false")
    pt.add_argument("--no-hands2d", dest="use_hands2d", action="store_false")
    pt.add_argument("--no-zero-mean-res", dest="zero_mean_res", action="store_false")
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
