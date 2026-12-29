"""P1 Hypothesis H2: Multi-View-Trained Relational Depth, Contact, Z-Order & Calibrated Uncertainty (`RelDepthNet`).

Front-only monocular inference, trained ONLY on multi-view How2Sign train pairs (strictly excluding signers 1-3,
split by `source_video` into train + 28-video held-out calibration split, balanced across signers via sqrt-weighting).

Directly resolves THREE documented failures of `KinFuse-v2` (`docs/10 §3.3, §8.3`):
  1. Adds explicit 15D inter-articulator & occlusion cues (2D hand-hand bbox IoU, normalized 2D hand-hand & hand-nose
     distances, NLF nonparam-vs-param Z disagreement, 2D wrist speed, hand confidence, forearm foreshortening).
  2. Supervises **pairwise relational depth & states** directly from multi-view 3D triangulation:
       - Explicit pairwise vector & ΔZ losses: `(L_wrist - R_wrist)`, `(L/R_wrist - Nose)`, `(wrist - elbow)`.
       - `p_zord = P(z_L < z_R)` trained with deadzone masking (`|z_L - z_R| > 2.5 cm`).
       - `p_hh_near = P(||w_L - w_R|| < 16 cm)`, `p_lf_near / p_rf_near = P(||w - nose|| < 18 cm)`.
  3. Replaces collapsed `KinFuse-v2` uncertainty (`Spearman = 0.086`!) with a **Stop-Gradient + Pairwise Margin-Ranking
     Error Predictor + MC-Dropout Epistemic Spread**, calibrated strictly on the 28-video calibration split!

Drop-in compatible with `signgeofit.py` and `rel_retarget.py` (saves `points`, `doubt`, `p_zord`, `p_hh_near`,
`p_lf_near`, `p_rf_near`, `iou_2d` into `outputs/pseudo_gt/v10_p1/observations/<corpus>/<split>/<name>/`).

Usage:
  python rel_depth_net.py train <name> [--steps 3000] [--seed 0] [--no-rel-loss] [--no-rank-loss]
  python rel_depth_net.py apply <name> <corpus> <split> [--mc-passes 4] [--cpu]
  python rel_depth_net.py eval  <name> [--compare-kinv2 kinv2_no_phys_w]
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from against_two_cameras import COCO, reference
from anon_kin_fuse import ANON_2D, BODY_11_FLIP, JOINT_W, anon_geom_features, smooth_nlf
from clips import OUT, corpus, how2sign_signer
from fuse_lifter import BONE_PAIRS, UB_COCO, UB_FLIP, extract_nlf_ub
from kin_fuse_v2 import load_train_rows, local_hand_2d
from lifter import FLIP, UNIT, normal
from manifests import get_h2s_unseen_manifest


def compute_rel_cues(p, pc, nlf, nlf_p, nlf_d):
    """Compute 15D explicit inter-articulator & occlusion cues from normalized 2D keypoints + NLF (signer-anonymous!)."""
    T = len(p)
    out = np.zeros((T, 15), np.float32)
    # 1) 2D hand-hand bounding box IoU (from 21 hand keypoints 91:112 and 112:133 in normalized shoulder coords!)
    lh = p[:, 91:112]
    rh = p[:, 112:133]
    lc = pc[:, 91:112].mean(1)
    rc = pc[:, 112:133].mean(1)
    lx0, lx1 = lh[..., 0].min(1) - 0.08, lh[..., 0].max(1) + 0.08
    ly0, ly1 = lh[..., 1].min(1) - 0.08, lh[..., 1].max(1) + 0.08
    rx0, rx1 = rh[..., 0].min(1) - 0.08, rh[..., 0].max(1) + 0.08
    ry0, ry1 = rh[..., 1].min(1) - 0.08, rh[..., 1].max(1) + 0.08
    ix = np.maximum(0.0, np.minimum(lx1, rx1) - np.maximum(lx0, rx0))
    iy = np.maximum(0.0, np.minimum(ly1, ry1) - np.maximum(ly0, ry0))
    inter = ix * iy
    area_l = np.maximum((lx1 - lx0) * (ly1 - ly0), 1e-4)
    area_r = np.maximum((rx1 - rx0) * (ry1 - ry0), 1e-4)
    iou = inter / np.maximum(area_l + area_r - inter, 1e-4)
    iou = iou * ((lc > 0.25) & (rc > 0.25))

    # 2) Normalized 2D distances: hand-hand, Lhand-nose, Rhand-nose
    lhc = lh.mean(1); rhc = rh.mean(1); nose = p[:, 0]
    d_hh_2d = np.linalg.norm(lhc - rhc, axis=-1)
    d_lf_2d = np.linalg.norm(lhc - nose, axis=-1)
    d_rf_2d = np.linalg.norm(rhc - nose, axis=-1)

    # 3) 2D wrist speed & forearm 2D foreshortening
    vl = np.zeros(T, np.float32); vr = np.zeros(T, np.float32)
    if T > 1:
        vl[1:] = np.linalg.norm(p[1:, 9] - p[:-1, 9], axis=-1); vl[0] = vl[1]
        vr[1:] = np.linalg.norm(p[1:, 10] - p[:-1, 10], axis=-1); vr[0] = vr[1]
    fore_l = np.linalg.norm(p[:, 9] - p[:, 7], axis=-1)
    fore_r = np.linalg.norm(p[:, 10] - p[:, 8], axis=-1)

    out[:, 0] = iou
    out[:, 1] = np.clip(d_hh_2d, 0.0, 4.0)
    out[:, 2] = np.clip(d_lf_2d, 0.0, 4.0)
    out[:, 3] = np.clip(d_rf_2d, 0.0, 4.0)
    out[:, 4] = np.clip(vl, 0.0, 2.0)
    out[:, 5] = np.clip(vr, 0.0, 2.0)
    out[:, 6] = lc
    out[:, 7] = rc
    out[:, 8] = np.clip(fore_l, 0.0, 2.5)
    out[:, 9] = np.clip(fore_r, 0.0, 2.5)
    if nlf is not None and nlf_p is not None and nlf_d is not None:
        # NLF nonparam-vs-param wrist Z disagreement + param L-R Z diff + NLF wrist doubts!
        out[:, 10] = np.clip(np.abs(nlf[:, 4, 2] - nlf_p[:, 4, 2]), 0.0, 1.5)
        out[:, 11] = np.clip(np.abs(nlf[:, 5, 2] - nlf_p[:, 5, 2]), 0.0, 1.5)
        out[:, 12] = np.clip(nlf_p[:, 4, 2] - nlf_p[:, 5, 2], -1.5, 1.5)
        out[:, 13] = np.clip(nlf_d[:, 4], 0.0, 1.5)
        out[:, 14] = np.clip(nlf_d[:, 5], 0.0, 1.5)
    return out


class RelDepthNet(nn.Module):
    def __init__(self, d=192, n=4, heads=6):
        super().__init__()
        # Base KinFuse-v2 input (45 + 82 + 50 + 42 + 35 = 254) + 15D rel_cues = 269D!
        in_dim = len(ANON_2D) * 5 + 82 + 50 + 42 + 35 + 15
        self.in_norm = nn.LayerNorm(in_dim)
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Dropout(0.20), nn.Linear(d, d))
        self.conv = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2, groups=4), nn.GELU(), nn.Dropout(0.15),
            nn.Conv1d(d, d, 5, padding=2, groups=4),
        )
        self.register_buffer("freq", torch.exp(torch.linspace(np.log(0.02), np.log(3.0), d // 2)))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.20, "gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, n, enable_nested_tensor=False)

        # Head 1: Zero-mean residual 3D upper-body coordinates
        self.pos_head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.15), nn.Linear(d, 11 * 3))
        # Head 2: Relational states [z_L < z_R, hh_near, lf_near, rf_near]
        self.rel_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(0.15), nn.Linear(d // 2, 4))
        # Head 3: Stop-gradient Calibrated Error-Ranking Uncertainty head!
        # Takes detached backbone h (d) + raw rel_cues (15) + NLF nonparam-param |diff| (7) + NLF doubt (7) = d + 29!
        self.err_head = nn.Sequential(
            nn.LayerNorm(d + 29), nn.Linear(d + 29, 96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 11 * 3)
        )

        self.z_gain = nn.Parameter(torch.full((7,), 0.78))
        self.param_mix = nn.Parameter(torch.zeros(7))
        with torch.no_grad():
            w_v = self.pos_head[2].weight.view(11, 3, d)
            b_v = self.pos_head[2].bias.view(11, 3)
            w_v[UB_COCO] *= 0.05
            b_v[UB_COCO].zero_()
            nn.init.constant_(self.err_head[4].bias, -2.8)  # init sigma ~ exp(-2.8)*0.53 ~ 3.2 cm

    def forward(self, p, c, h2, hc, t, pad, nlf, nlf_p, nlf_d, nlf_on, geom, rcue):
        valid = (~pad).float()[..., None, None] if pad is not None else torch.ones(p.shape[0], p.shape[1], 1, 1, device=p.device, dtype=p.dtype)
        vsum = valid.sum(1, keepdim=True).clamp(min=1.0)
        p_c = (p - (p * valid).sum(1, keepdim=True) / vsum) * valid

        on = nlf_on[:, None, None]
        n_xyz = nlf * on[..., None]
        n_c = (n_xyz - (n_xyz * valid).sum(1, keepdim=True) / vsum) * valid
        n_dbt = nlf_d * on
        np_xyz = nlf_p * on[..., None]
        np_c = (np_xyz - (np_xyz * valid).sum(1, keepdim=True) / vsum) * valid

        mix = torch.sigmoid(self.param_mix).view(1, 1, 7, 1).to(p.dtype)
        base_ub = (1.0 - mix) * n_xyz + mix * np_xyz
        base_ub = torch.cat([base_ub[:, :, :6], np_xyz[:, :, 6:7]], dim=2)

        x = self.in_norm(torch.cat([
            (p * (c[..., None] > 0)).flatten(2), p_c.flatten(2), c,
            h2.flatten(2), hc,
            n_xyz.flatten(2), n_c.flatten(2), n_dbt, on.expand(p.shape[0], p.shape[1], 1),
            np_c.flatten(2), (n_xyz - np_xyz).flatten(2),
            geom, rcue,
        ], -1))

        e = t[..., None] * self.freq
        h = self.inp(x) + torch.cat([e.sin(), e.cos()], -1)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.net(h, src_key_padding_mask=pad)

        res = self.pos_head(h).view(*h.shape[:2], 11, 3)
        b_m = (base_ub * valid).sum(1, keepdim=True) / vsum
        b_scaled = base_ub.clone()
        zg = self.z_gain.clamp(0.4, 1.25).view(1, 1, 7).to(p.dtype)
        b_scaled[..., 2] = b_m[..., 2] + zg * (base_ub[..., 2] - b_m[..., 2])
        base = torch.zeros_like(res)
        base[:, :, UB_COCO] = b_scaled.to(res.dtype)
        # Hard zero-mean depth residual prevents memorizing Signer 8's posture offset!
        res_mod = res.clone()
        rm_z = ((res[:, :, UB_COCO, 2] * valid[..., 0]).sum(1, keepdim=True) / vsum[..., 0]).to(res.dtype)
        res_mod[:, :, UB_COCO, 2] = res[:, :, UB_COCO, 2] - rm_z * nlf_on[:, None, None].to(res.dtype)
        pred = base + res_mod

        rel_logits = self.rel_head(h)  # [B, T, 4]: z_L < z_R, hh_near, lf_near, rf_near
        disagree = (n_xyz - np_xyz).norm(dim=-1)  # [B, T, 7]
        err_in = torch.cat([h.detach(), rcue, disagree.detach(), n_dbt.detach()], dim=-1)
        log_s = self.err_head(err_in).view(*h.shape[:2], 11, 3).clamp(-5.5, 1.0)
        return pred, log_s, rel_logits


def sample_window_rel(r, T, rng):
    n = len(r["p"])
    step = rng.choice([1, 1, 1, 2])
    a = rng.integers(0, max(1, n - T * step + 1))
    q = slice(a, a + T * step, step)
    x, w, pc, p = r["x"][q].copy(), r["w"][q].copy(), r["pc"][q].copy(), r["p"][q].copy()
    both = (w[:, 5] > 0) & (w[:, 6] > 0)
    if not both.any():
        return None
    idx = np.minimum(np.arange(q.start, q.stop, step)[: len(p)], len(r["nlf"]) - 1)
    nlf, nlf_p, nlf_d = r["nlf"][idx].copy(), r["nlf_p"][idx].copy(), r["nlf_d"][idx].copy()
    on = rng.random() < 0.92
    y = (x - x[:, 5:7].mean(1, keepdims=True)) / UNIT
    w = w * both[:, None]

    if on:
        if rng.random() < 0.5:
            theta = float(rng.normal(0, 0.10))
            c_, s_ = np.cos(theta), np.sin(theta)
            R2 = np.array([[c_, -s_], [s_, c_]], np.float32)
            R3 = np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]], np.float32)
            m2 = np.median((p[:, 5] + p[:, 6]) / 2, 0)
            p = (p - m2) @ R2 + m2
            nlf = nlf @ R3; nlf_p = nlf_p @ R3; y = y @ R3
        if rng.random() < 0.65:
            g_z = float(rng.uniform(0.88, 1.12)); b_z = float(rng.normal(0, 0.04)); sig = float(rng.uniform(0.0, 0.03))
            nlf[..., 2] = nlf[..., 2] * g_z + b_z
            nlf_p[..., 2] = nlf_p[..., 2] * g_z + b_z
            nlf += rng.normal(0, sig, nlf.shape).astype(np.float32)
            nlf_p += rng.normal(0, sig, nlf_p.shape).astype(np.float32)

    p, _, _ = normal(p, pc)
    p = p + rng.normal(0, rng.choice([0.003, 0.008, 0.015]), p.shape).astype(np.float32)

    if rng.random() < 0.5:
        p = p[:, FLIP] * np.array([-1.0, 1.0], np.float32)
        pc = pc[:, FLIP]
        y = y[:, BODY_11_FLIP] * np.array([-1.0, 1.0, 1.0], np.float32)
        w = w[:, BODY_11_FLIP]
        nlf = nlf[:, UB_FLIP] * np.array([-1.0, 1.0, 1.0], np.float32)
        nlf_p = nlf_p[:, UB_FLIP] * np.array([-1.0, 1.0, 1.0], np.float32)
        nlf_d = nlf_d[:, UB_FLIP]

    pc = np.clip(pc / 6.0, 0.0, 1.0)
    for h in (slice(91, 112), slice(112, 133)):
        if rng.random() < 0.20:
            s = rng.integers(0, len(pc))
            pc[s : s + rng.integers(1, 20), h] = 0
    h2, hc = local_hand_2d(p, pc)
    g_feat = anon_geom_features(p, nlf if on else None, nlf_p if on else None)
    rcue = compute_rel_cues(p, pc, nlf if on else None, nlf_p if on else None, nlf_d if on else None)

    m = len(p)
    P = np.zeros((T, len(ANON_2D), 2), np.float32); C = np.zeros((T, len(ANON_2D)), np.float32)
    H2 = np.zeros((T, 40, 2), np.float32); HC = np.zeros((T, 2), np.float32)
    Y = np.zeros((T, 11, 3), np.float32); W = np.zeros((T, 11), np.float32); M = np.ones(T, bool)
    N_xyz = np.zeros((T, 7, 3), np.float32); Np_xyz = np.zeros((T, 7, 3), np.float32); N_d = np.zeros((T, 7), np.float32)
    G = np.zeros((T, 35), np.float32); RC = np.zeros((T, 15), np.float32)

    P[:m], C[:m], H2[:m], HC[:m], Y[:m], W[:m], M[:m] = p[:, ANON_2D], pc[:, ANON_2D], h2, hc, y, w, False
    if on:
        N_xyz[:m], Np_xyz[:m], N_d[:m] = nlf, nlf_p, nlf_d
    G[:m] = g_feat; RC[:m] = rcue
    return P, C, H2, HC, Y, W, M, np.arange(T, dtype=np.float32) * float(step), N_xyz, Np_xyz, N_d, np.float32(on), G, RC


def compute_rel_loss(net, b, jw_t, use_rel_loss=True, use_rank_loss=True):
    P, C, H2, HC, Y, W, M, t, N_xyz, Np_xyz, N_d, on, G, RC = b
    pred, log_s, rel_logits = net(P, C, H2, HC, t, M, N_xyz, Np_xyz, N_d, on, G, RC)
    Wj = W * jw_t[None, None]
    e = (pred - Y).abs()
    # 1) Coordinate regression loss (clean L1 + multi-lag velocity + bone + centered Z variance)
    loss_pos = (e * Wj[..., None]).sum() / Wj.sum().clamp(min=1.0) / 3.0 * 12.0
    for lag, lw in ((1, 0.25), (4, 0.35), (12, 0.35)):
        wv = torch.minimum(Wj[:, lag:], Wj[:, :-lag])
        dv = ((pred[:, lag:] - pred[:, :-lag]) - (Y[:, lag:] - Y[:, :-lag])).abs() * wv[..., None]
        loss_pos = loss_pos + lw * 10.0 * dv.sum() / wv.sum().clamp(min=1.0) / 3.0
    w_arm = Wj[:, :, 7:11]
    ws = w_arm.sum(1, keepdim=True).clamp(min=1.0)
    py_c = pred[:, :, 7:11, 2] - (pred[:, :, 7:11, 2] * w_arm).sum(1, keepdim=True) / ws
    ty_c = Y[:, :, 7:11, 2] - (Y[:, :, 7:11, 2] * w_arm).sum(1, keepdim=True) / ws
    loss_pos = loss_pos + 3.0 * (((py_c - ty_c) ** 2) * w_arm).sum() / w_arm.sum().clamp(min=1.0)

    bl = 0.0
    for a, b_j in BONE_PAIRS:
        wb = torch.minimum(W[:, :, a], W[:, :, b_j])
        bl = bl + (((pred[:, :, b_j] - pred[:, :, a]).norm(dim=-1) - (Y[:, :, b_j] - Y[:, :, a]).norm(dim=-1)).abs() * wb).sum() / wb.sum().clamp(min=1.0)
    loss_pos = loss_pos + 1.5 * (bl / len(BONE_PAIRS))

    # 2) Explicit Pairwise Relational Depth & State Losses (H2 core novelty!)
    loss_rel = torch.tensor(0.0, device=P.device)
    if use_rel_loss:
        # Pairwise vectors & 2x weighted ΔZ for (L-R wrists), (L-nose), (R-nose), (Lwr-Lel), (Rwr-Rel)
        pairs_rel = [(9, 10, 1.5), (9, 0, 1.0), (10, 0, 1.0), (9, 7, 0.7), (10, 8, 0.7)]
        for i_, j_, pw_ in pairs_rel:
            wp = torch.minimum(W[:, :, i_], W[:, :, j_])
            dv = (pred[:, :, i_] - pred[:, :, j_]) - (Y[:, :, i_] - Y[:, :, j_])
            loss_rel = loss_rel + pw_ * (
                (dv.abs().mean(-1) * wp).sum() / wp.sum().clamp(min=1.0) * 6.0
                + (dv[..., 2].abs() * wp).sum() / wp.sum().clamp(min=1.0) * 8.0
            )
        # Classification states in meters (Y is in UNIT = 0.53 m!)
        w_lr = (W[:, :, 9] > 0.25) & (W[:, :, 10] > 0.25)
        dz_lr_m = (Y[:, :, 9, 2] - Y[:, :, 10, 2]) * UNIT
        # Deadzone mask: only supervise Z-order when |z_L - z_R| > 2.5 cm!
        m_zord = w_lr & (dz_lr_m.abs() > 0.025)
        if m_zord.any():
            tgt_zord = (dz_lr_m[m_zord] < 0).float()  # 1 if L_wrist closer (smaller Z) than R_wrist
            loss_rel = loss_rel + 0.6 * F.binary_cross_entropy_with_logits(rel_logits[:, :, 0][m_zord], tgt_zord)
        if w_lr.any():
            d_hh_m = (Y[:, :, 9] - Y[:, :, 10]).norm(dim=-1) * UNIT
            loss_rel = loss_rel + 0.4 * F.binary_cross_entropy_with_logits(rel_logits[:, :, 1][w_lr], (d_hh_m[w_lr] < 0.16).float())
        for idx_r, wi in ((2, 9), (3, 10)):
            wf = (W[:, :, wi] > 0.25) & (W[:, :, 0] > 0.25)
            if wf.any():
                d_hf_m = (Y[:, :, wi] - Y[:, :, 0]).norm(dim=-1) * UNIT
                loss_rel = loss_rel + 0.3 * F.binary_cross_entropy_with_logits(rel_logits[:, :, idx_r][wf], (d_hf_m[wf] < 0.18).float())

    # 3) Stop-Gradient Calibrated Error-Ranking Uncertainty Loss (fixes KinFuse-v2's Spearman=0.086!)
    e_det = (pred.detach() - Y).abs()
    nll_u = (e_det * torch.exp(-log_s) + log_s) * Wj[..., None]
    loss_u = 0.5 * nll_u.sum() / Wj.sum().clamp(min=1.0) / 3.0
    if use_rank_loss:
        # Explicit pairwise margin ranking loss on wrist Z uncertainty vs actual |err_z|!
        m_w = (W[:, :, 9:11] > 0.25)
        if m_w.sum() >= 32:
            ez = e_det[:, :, 9:11, 2][m_w]       # true wrist Z abs error (in UNIT)
            sz = log_s[:, :, 9:11, 2][m_w]       # predicted log-sigma Z
            K = min(len(ez), 512)
            idx1 = torch.randint(0, len(ez), (K,), device=P.device)
            idx2 = torch.randint(0, len(ez), (K,), device=P.device)
            diff_e = ez[idx1] - ez[idx2]
            big = diff_e.abs() > (0.015 / UNIT)  # > 1.5 cm true error difference
            if big.any():
                sgn = torch.sign(diff_e[big])
                # Want sz[idx1] > sz[idx2] when ez[idx1] > ez[idx2]!
                loss_u = loss_u + 0.8 * F.softplus(-sgn * (sz[idx1][big] - sz[idx2][big]) * 4.0).mean()

    mae_cm = (e * W[..., None]).sum((0, 1, 2)) / W.sum().clamp(min=1.0) * UNIT * 100.0
    return loss_pos + loss_rel + loss_u, mae_cm


@torch.no_grad()
def predict_clip_rel(net, points, conf, nlf_ub, nlf_p, nlf_d, fps=24.0, T=96, mc_passes=4, device="cuda"):
    """Predict 3D points, calibrated uncertainty (aleatoric + MC-dropout epistemic!), and relational probabilities."""
    p, _, _ = normal(points.astype(np.float64), conf)
    p = p.astype(np.float32)
    c = np.clip(conf / 6.0, 0.0, 1.0).astype(np.float32)
    n = len(p)
    on = nlf_ub is not None
    h2, hc = local_hand_2d(p, c)
    g_feat = anon_geom_features(p, nlf_ub if on else None, nlf_p if on else None)
    rcue = compute_rel_cues(p, c, nlf_ub if on else None, nlf_p if on else None, nlf_d if on else None)

    P = torch.from_numpy(p[:, ANON_2D]).to(device)
    C = torch.from_numpy(c[:, ANON_2D]).to(device)
    H2 = torch.from_numpy(h2).to(device); HC = torch.from_numpy(hc).to(device)
    G = torch.from_numpy(g_feat).to(device); RC = torch.from_numpy(rcue).to(device)
    N_xyz = torch.from_numpy(nlf_ub if on else np.zeros((n, 7, 3), np.float32)).to(device)
    Np_xyz = torch.from_numpy(nlf_p if on else np.zeros((n, 7, 3), np.float32)).to(device)
    N_d = torch.from_numpy(nlf_d if on else np.zeros((n, 7), np.float32)).to(device)
    on_t = torch.tensor([1.0 if on else 0.0], device=device)

    def _run_once(enable_drop=False):
        if enable_drop:
            net.train()
        else:
            net.eval()
        y = torch.zeros(n, 11, 3, device=device)
        s = torch.zeros(n, 11, 3, device=device)
        rl = torch.zeros(n, 4, device=device)
        w = torch.zeros(n, 1, 1, device=device)
        for a in range(0, max(1, n - T // 2), T // 2):
            s0 = max(0, min(a, n - T)); q = slice(s0, min(n, s0 + T))
            t = torch.arange(q.stop - q.start, device=device, dtype=torch.float32)[None] * 25.0 / fps
            u, ls, rlog = net(P[q][None], C[q][None], H2[q][None], HC[q][None], t, None, N_xyz[q][None], Np_xyz[q][None], N_d[q][None], on_t, G[q][None], RC[q][None])
            h = torch.hann_window(q.stop - q.start + 2, device=device)[1:-1, None, None] + 1e-3
            y[q] += u[0] * h
            s[q] += ls[0].exp() * h
            rl[q] += torch.sigmoid(rlog[0]) * h[..., 0]
            w[q] += h
        return (y / w * UNIT).cpu().numpy(), (s / w * UNIT).cpu().numpy(), (rl / w[..., 0]).cpu().numpy()

    y_det, s_ale, rel_p = _run_once(enable_drop=False)
    s_ep = np.zeros_like(s_ale)
    if mc_passes > 1:
        ys = np.stack([_run_once(enable_drop=True)[0] for _ in range(mc_passes)], axis=0)
        s_ep = ys.std(axis=0).astype(np.float32)
        net.eval()
    return y_det, s_ale, s_ep, rel_p, rcue[:, 0]


def calibrate_on_split(net, calib_rows, device="cuda"):
    T_all, P_all = [], []
    err_list, ale_list, ep_list = [], [], []
    for r in calib_rows:
        pred, s_ale, s_ep, _, _ = predict_clip_rel(net, r["p"], r["pc"].astype(np.float64), r["nlf"], r["nlf_p"], r["nlf_d"], mc_passes=4, device=device)
        y = r["x"] - r["x"][:, 5:7].mean(1, keepdims=True)
        p = pred - pred[:, 5:7].mean(1, keepdims=True)
        w = r["w"]; both = (w[:, 5] > 0) & (w[:, 6] > 0)
        for j in (9, 10):
            m = both & (w[:, j] > 0.25)
            if m.sum() > 24:
                T_all.append(y[m, j, 2] - y[m, j, 2].mean())
                P_all.append(p[m, j, 2] - p[m, j, 2].mean())
                err_list.append(np.abs(p[m, j] - y[m, j]))
                ale_list.append(s_ale[m, j])
                ep_list.append(s_ep[m, j])
    T_c, P_c = np.concatenate(T_all), np.concatenate(P_all)
    expl = float(1.0 - ((T_c - P_c) ** 2).mean() / (T_c ** 2).mean())
    E = np.concatenate(err_list); SA = np.concatenate(ale_list); SE = np.concatenate(ep_list)
    # Pick epistemic blend alpha_ep strictly maximizing calibration-split Spearman on Z!
    best_a, best_sp = 0.0, -1.0
    for alpha in (0.0, 0.5, 1.0, 2.0, 4.0):
        comb = np.sqrt(SA[:, 2] ** 2 + (alpha * SE[:, 2]) ** 2)
        sp = float(spearmanr(comb, E[:, 2]).statistic)
        if sp > best_sp:
            best_sp, best_a = sp, alpha
    S_comb = np.sqrt(SA ** 2 + (best_a * SE) ** 2)
    tau = [float(np.clip(np.percentile(E[:, a] / np.maximum(S_comb[:, a], 1e-4), 63.21), 0.5, 5.0)) for a in range(3)]
    return expl, tau, best_a, best_sp


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    all_rows = load_train_rows(use_nlf=True, phys_weight=False)  # clean unweighted multi-view supervision!

    vids_by_s = {}
    for r in all_rows:
        vids_by_s.setdefault(r["signer"], set()).add(r["video"])
    calib_vids = set(); rng_sp = np.random.default_rng(42)
    for s, vs in sorted(vids_by_s.items()):
        vs_l = sorted(vs)
        if len(vs_l) >= 4:
            calib_vids.update(rng_sp.choice(vs_l, max(1, int(round(0.10 * len(vs_l)))), replace=False).tolist())
    data = [r for r in all_rows if r["video"] not in calib_vids]
    calib_rows = [r for r in all_rows if r["video"] in calib_vids]

    by_s = {}
    for i, r in enumerate(data):
        by_s.setdefault(r["signer"], []).append(i)
    w = np.zeros(len(data), float)
    for s, idxs in by_s.items():
        tot_f = sum(len(data[i]["p"]) for i in idxs)
        # Stronger signer balancing (exponent 0.35) so ID 8 doesn't drown signers 4/5/9/11!
        s_share = tot_f ** 0.35
        for i in idxs:
            w[i] = s_share * (len(data[i]["p"]) / tot_f)
    w /= w.sum()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = RelDepthNet(d=args.d, n=args.layers).to(dev)
    eval_net = RelDepthNet(d=args.d, n=args.layers).to(dev).eval()
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), 3.5e-4, weight_decay=0.08, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, i / 300) * 0.5 * (1 + np.cos(np.pi * min(1.0, i / args.steps))))
    jw_t = torch.from_numpy(JOINT_W).to(dev)

    print(f"RelDepthNet (P1 H2) '{args.name}' ({sum(p.numel() for p in net.parameters())/1e6:.2f}M params) on {dev} | {len(data)} train / {len(calib_rows)} cal | rel={args.rel_loss} rank={args.rank_loss} seed={args.seed}", flush=True)

    def gather(L):
        return [torch.from_numpy(np.stack(a)).to(dev) for a in zip(*L)]

    def make_batch(sd):
        g = np.random.default_rng(sd); out = []
        while len(out) < args.batch_size:
            s = sample_window_rel(data[int(g.choice(len(data), p=w))], args.T, g)
            if s is not None:
                out.append(s)
        return out

    best_score, best_state, best_meta = -9.0, None, {}
    t0, log = time.time(), []
    with ThreadPoolExecutor(4) as pool:
        ahead = [pool.submit(make_batch, args.seed * 100000 + i) for i in range(8)]
        for i in range(args.steps):
            b = gather(ahead.pop(0).result())
            ahead.append(pool.submit(make_batch, args.seed * 100000 + i + 8))
            with torch.autocast(dev, torch.bfloat16, enabled=(dev == "cuda")):
                loss, mae = compute_rel_loss(net, b, jw_t, use_rel_loss=args.rel_loss, use_rank_loss=args.rank_loss)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            with torch.no_grad():
                decay = min(0.996, (1 + i) / (10 + i))
                for k, v in net.state_dict().items():
                    ema[k].lerp_(v, 1 - decay) if v.is_floating_point() else ema[k].copy_(v)
            log.append([float(loss.detach()), *mae.detach().tolist()])
            if (i + 1) % 500 == 0 or i + 1 == args.steps:
                eval_net.load_state_dict(ema)
                cal_expl, cal_tau, best_a, cal_sp = calibrate_on_split(eval_net, calib_rows, device=dev)
                m = np.mean(log[-300:], 0)
                score = cal_expl + 0.05 * cal_sp
                tag = ""
                if (i + 1) >= 1000 and (score > best_score or best_state is None):
                    best_score = score
                    best_state = {k: v.clone() for k, v in ema.items()}
                    best_meta = dict(best_step=i + 1, cal_expl=cal_expl, cal_spearman_z=cal_sp, alpha_ep=best_a, tau=cal_tau)
                    tag = " *BEST*"
                print(f"  step {i+1:4d}/{args.steps} | loss {m[0]:.3f} | tr_MAE {m[1]:.2f}/{m[2]:.2f}/{m[3]:.2f}cm | cal_expl={cal_expl:+.3f} cal_SpZ={cal_sp:+.3f} (a_ep={best_a}) | {(time.time()-t0)/60:.1f}m{tag}", flush=True)

    folder = OUT / "v10_p1/models" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(best_state or ema, folder / "model.pt")
    info = vars(args) | best_meta | dict(train_clips=len(data), calib_clips=len(calib_rows))
    (folder / "info.json").write_text(json.dumps(info, indent=2))
    print(f"Saved RelDepthNet -> {folder} ({best_meta})", flush=True)


def apply(args):
    fps = {"csl": 30.0, "how2sign": 24.0, "sgnify": 30.0}[args.corpus]
    folder = OUT / "v10_p1/models" / args.name
    info = json.loads((folder / "info.json").read_text())
    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    net = RelDepthNet(d=info["d"], n=info["layers"]).to(dev).eval()
    net.load_state_dict(torch.load(folder / "model.pt", map_location=dev, weights_only=True))
    tau = np.asarray(info.get("tau", [1.0, 1.0, 1.0]), np.float32).reshape(1, 1, 3)
    alpha_ep = float(info.get("alpha_ep", 0.0))

    base = OUT / "observations" / args.corpus / args.split
    to = base / args.name
    to.mkdir(parents=True, exist_ok=True)
    F_ = [f for f in sorted((base / "points").glob("*.npz")) if (base / "body" / f.name).exists()]
    for f in F_:
        k = np.load(f)
        zb = np.load(base / "body" / f.name)
        ub_full, ubp_full, du_full = extract_nlf_ub(zb, len(k["points"]))
        x, s_ale, s_ep, rel_p, iou_2d = predict_clip_rel(
            net, k["points"], k["conf"].astype(np.float64), smooth_nlf(ub_full, 7), smooth_nlf(ubp_full, 7), du_full,
            fps=fps, mc_passes=args.mc_passes, device=dev,
        )
        s_tot = np.sqrt(s_ale ** 2 + (alpha_ep * s_ep) ** 2) * tau
        np.savez(
            to / f.name,
            points=x.astype(np.float32), doubt=s_tot.astype(np.float16),
            doubt_ale=s_ale.astype(np.float16), doubt_ep=s_ep.astype(np.float16),
            p_zord=rel_p[:, 0].astype(np.float16), p_hh_near=rel_p[:, 1].astype(np.float16),
            p_lf_near=rel_p[:, 2].astype(np.float16), p_rf_near=rel_p[:, 3].astype(np.float16),
            iou_2d=iou_2d.astype(np.float16),
        )
    print(f"Applied RelDepthNet '{args.name}' -> {to} ({len(F_)} clips, dev={dev})", flush=True)


def eval_unseen(args):
    """Evaluate RelDepthNet vs KinFuse-v2 vs NLF+SG7 vs cheap IoU+Z on LOCKED 83-clip / 48-video H2S Unseen 1-3!"""
    manifest = get_h2s_unseen_manifest()
    base = OUT / "observations/how2sign/val"
    readers = [args.name]
    if args.compare_kinv2:
        readers.append(args.compare_kinv2)
    readers.append("__nlf_sg7__")

    print("=" * 150)
    print(f"P1 H2 JOINT-LEVEL & UNCERTAINTY BENCHMARK — LOCKED {manifest['n_clips']} CLIPS / {manifest['n_source_videos']} SOURCE VIDEOS (UNSEEN SIGNERS 1-3)")
    print("=" * 150)
    for rdr in readers:
        T_z, P_z, err_z, sig_z, err3_all = [], [], [], [], []
        zord_ok = zord_tot = ov_ok = ov_tot = 0
        hh_tp = hh_fp = hh_fn = hf_tp = hf_fp = hf_fn = 0
        brier_z = []

        for row in manifest["clips"]:
            cid = row.get("name", row.get("clip_id"))
            f_ref, Y_ref, ok_ref = reference(cid)
            kp = np.load(base / "points" / f"{cid}.npz")
            if rdr == "__nlf_sg7__":
                zb = np.load(base / "body" / f"{cid}.npz")
                ub, ubp, du = extract_nlf_ub(zb, len(kp["points"]))
                P7 = smooth_nlf(ub, 7) * UNIT  # [T, 7, 3] in COCO order [5,6,7,8,9,10,0]
                S7 = np.repeat(du[..., None] * UNIT, 3, axis=-1)
                # Cheap IoU+Z heuristic: P(z_L < z_R) from raw NLF Z difference!
                p_zord = 1.0 / (1.0 + np.exp((P7[:, 4, 2] - P7[:, 5, 2]) / 0.04))
                p_hh = ((np.linalg.norm(P7[:, 4] - P7[:, 5], axis=-1)) < 0.16).astype(np.float32)
                p_lf = ((np.linalg.norm(P7[:, 4] - P7[:, 6], axis=-1)) < 0.18).astype(np.float32)
                p_rf = ((np.linalg.norm(P7[:, 5] - P7[:, 6], axis=-1)) < 0.18).astype(np.float32)
                iou = compute_rel_cues(*normal(kp["points"].astype(np.float64), kp["conf"])[:1], np.clip(kp["conf"] / 6.0, 0, 1), None, None, None)[:, 0]
            else:
                z = np.load(base / rdr / f"{cid}.npz")
                P7 = z["points"][:, COCO].astype(np.float64)
                S7 = z["doubt"][:, COCO].astype(np.float64)
                if "p_zord" in z:
                    p_zord, p_hh, p_lf, p_rf, iou = z["p_zord"].astype(float), z["p_hh_near"].astype(float), z["p_lf_near"].astype(float), z["p_rf_near"].astype(float), z["iou_2d"].astype(float)
                else:
                    p_zord = 1.0 / (1.0 + np.exp((P7[:, 4, 2] - P7[:, 5, 2]) / 0.04))
                    p_hh = (np.linalg.norm(P7[:, 4] - P7[:, 5], axis=-1) < 0.16).astype(float)
                    p_lf = (np.linalg.norm(P7[:, 4] - P7[:, 6], axis=-1) < 0.18).astype(float)
                    p_rf = (np.linalg.norm(P7[:, 5] - P7[:, 6], axis=-1) < 0.18).astype(float)
                    iou = np.zeros(len(P7))

            at = {int(v): i for i, v in enumerate(f_ref)}
            keep = np.array([i for i in range(len(P7)) if i in at], int)
            if len(keep) < 30:
                continue
            jr = np.array([at[i] for i in keep])
            Pk, Sk, Yk, okk = P7[keep], S7[keep], Y_ref[jr], ok_ref[jr]
            if okk.mean() < 0.3:
                continue
            p_sh = Pk - Pk[:, :2].mean(1, keepdims=True)
            y_sh = Yk - Yk[:, :2].mean(1, keepdims=True)
            both = okk[:, :2].all(1)
            for wi in (4, 5):
                m = okk[:, wi] & both
                if m.sum() > 24:
                    T_z.append(y_sh[m, wi, 2] - y_sh[m, wi, 2].mean())
                    P_z.append(p_sh[m, wi, 2] - p_sh[m, wi, 2].mean())
                    err_z.append(np.abs(p_sh[m, wi, 2] - y_sh[m, wi, 2]))
                    sig_z.append(Sk[m, wi, 2])
                    err3_all.append(np.linalg.norm(p_sh[m, wi] - y_sh[m, wi], axis=-1))

            m_lr = okk[:, 4] & okk[:, 5] & both
            if m_lr.any():
                dz = Yk[m_lr, 4, 2] - Yk[m_lr, 5, 2]
                big = np.abs(dz) > 0.025
                if big.any():
                    gt_o = (dz[big] < 0)
                    pr_p = p_zord[keep][m_lr][big]
                    zord_tot += int(big.sum()); zord_ok += int(((pr_p > 0.5) == gt_o).sum())
                    brier_z.append((pr_p - gt_o.astype(float)) ** 2)
                    ov = iou[keep][m_lr][big] > 0.05
                    if ov.any():
                        ov_tot += int(ov.sum()); ov_ok += int(((pr_p[ov] > 0.5) == gt_o[ov]).sum())
                d_hh_gt = np.linalg.norm(Yk[m_lr, 4] - Yk[m_lr, 5], axis=-1) < 0.16
                d_hh_pr = p_hh[keep][m_lr] > 0.5
                hh_tp += int((d_hh_pr & d_hh_gt).sum()); hh_fp += int((d_hh_pr & ~d_hh_gt).sum()); hh_fn += int((~d_hh_pr & d_hh_gt).sum())
            for wi, phf in ((4, p_lf), (5, p_rf)):
                mf = okk[:, wi] & okk[:, 6] & both
                if mf.any():
                    gt_f = np.linalg.norm(Yk[mf, wi] - Yk[mf, 6], axis=-1) < 0.18
                    pr_f = phf[keep][mf] > 0.5
                    hf_tp += int((pr_f & gt_f).sum()); hf_fp += int((pr_f & ~gt_f).sum()); hf_fn += int((~pr_f & gt_f).sum())

        Tc, Pc = np.concatenate(T_z), np.concatenate(P_z)
        EZ, SZ = np.concatenate(err_z) * 100.0, np.concatenate(sig_z) * 100.0
        E3 = np.concatenate(err3_all) * 100.0
        expl = float(1.0 - ((Tc - Pc) ** 2).mean() / (Tc ** 2).mean())
        sp_z = float(spearmanr(SZ, EZ).statistic)
        cov = float((EZ <= SZ).mean() * 100.0)
        # Risk-Coverage: MAE when keeping top 100%, 80%, 50% most confident frames!
        ord_i = np.argsort(SZ)
        rc100, rc80, rc50 = float(EZ.mean()), float(EZ[ord_i[: int(0.8 * len(ord_i))]].mean()), float(EZ[ord_i[: int(0.5 * len(ord_i))]].mean())
        f1_hh = 200.0 * hh_tp / max(2 * hh_tp + hh_fp + hh_fn, 1)
        f1_hf = 200.0 * hf_tp / max(2 * hf_tp + hf_fp + hf_fn, 1)
        brier = float(np.concatenate(brier_z).mean()) if brier_z else np.nan
        print(
            f"  {rdr:22s} | expl={expl:+.3f} 3D={E3.mean():.2f}cm | Zord={100*zord_ok/max(zord_tot,1):5.1f}% (ov:{100*ov_ok/max(ov_tot,1):5.1f}% n={ov_tot}) Brier={brier:.3f} | "
            f"HH-F1={f1_hh:5.1f}% HF-F1={f1_hf:5.1f}% | SpZ={sp_z:+.3f} Cov={cov:4.1f}% | RC-MAE(100/80/50%)={rc100:.2f}/{rc80:.2f}/{rc50:.2f}cm",
            flush=True,
        )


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
    pt.add_argument("--no-rel-loss", dest="rel_loss", action="store_false")
    pt.add_argument("--no-rank-loss", dest="rank_loss", action="store_false")

    pa = sub.add_parser("apply")
    pa.add_argument("name"); pa.add_argument("corpus"); pa.add_argument("split")
    pa.add_argument("--mc-passes", type=int, default=4)
    pa.add_argument("--cpu", action="store_true")

    pe = sub.add_parser("eval")
    pe.add_argument("name")
    pe.add_argument("--compare-kinv2", default="kinv2_no_phys_w")

    args = p.parse_args()
    {"train": train, "apply": apply, "eval": eval_unseen}[args.cmd](args)


if __name__ == "__main__":
    main()
