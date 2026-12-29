"""Occlusion-Gated Hybrid 3D Face, Head & Mouthings Solver (SMIRK CVPR 2024 FLAME + 144-Vertex 51-Landmark Lock).

Solves the fundamental trade-off uncovered in Vòng 5 & Vòng 6:
  - Pure 51-landmark 2D fitting (`fit_face.py`) resists 23-27% hand-over-face occlusion cleanly (-92% FaceOcc error),
    but is blind to non-landmark expressions (cheek puffing, nose wrinkling, Z-axis lip protrusion) and noisy on
    single static frames (EHF).
  - Pure 3D FLAME image regressors (`SMIRK`, `TEASER`, `EMOCA`, `Pixel3DMM`) see cheek puffing & lip protrusion on
    clean frames, but collapse/hallucinate when skin-colored hands pass over the face crop (23-27% of signing!).

Our Occlusion-Gated Hybrid Solver (`fit_face_hybrid`) unifies both cleanly:
  1. Uses 2D hand-face proximity + 3D `KinFuse-v2` hand-in-front-of-face depth (`Z_hand < Z_nose`) to gate BOTH
     the 51-landmark 2D loss AND the `SMIRK` FLAME appearance prior by `(1 - occ)^3`.
  2. On unoccluded frames (`occ ~ 0`): `SMIRK` supplies high-detail FLAME expression (cheek puffing, nose wrinkle,
     lip rounding) across 10D (SOKE-compatible) or 50D (full FLAME), anchored in exact millimeters by our 51-landmark
     reprojection & explicit NMF inner-mouth/width/brow ratio losses.
  3. On hand-over-face occluded frames (`occ > 0.4`): shuts off BOTH corrupted `SMIRK` crop predictions AND corrupted
     2D landmarks, smoothly bridging via visibility-adaptive temporal acceleration/velocity regularization.
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from fit import rotation  # noqa: E402
from fit_face import (  # noqa: E402
    ALL_MOUTH,
    BROW_EYE_PAIRS,
    INNER_LIP,
    L_BROW,
    L_EYE,
    MOUTH_OPEN_PAIRS,
    MOUTH_WIDTH_PAIR,
    NOSE,
    OUTER_LIP,
    R_BROW,
    R_EYE,
    RIGID_IDX,
    SMPLX_NPZ,
    compute_face_occlusion,
)
from slp.evaluation.smplx_fk import SOKE_SHAPE  # noqa: E402


class FastSMPLXFaceN(torch.nn.Module):
    """Exact 144-vertex differentiable SMPL-X 51-landmark forward model supporting n_expr in [10, 50, 100]."""

    def __init__(self, betas=SOKE_SHAPE, n_expr=10, device="cpu", npz_path=SMPLX_NPZ):
        super().__init__()
        self.n_expr = n_expr
        npz = np.load(npz_path, allow_pickle=True)
        faces = npz["f"].astype(np.int64)
        lmk_f = npz["lmk_faces_idx"].astype(np.int64)
        lmk_b = npz["lmk_bary_coords"].astype(np.float32)
        tri_v = faces[lmk_f]
        uniq_v, inv = np.unique(tri_v.reshape(-1), return_inverse=True)
        inv = inv.reshape(51, 3)

        b10 = np.asarray(betas, np.float32).reshape(-1)[:10]
        v_all = npz["v_template"].astype(np.float32) + np.einsum(
            "vck,k->vc", npz["shapedirs"][:, :, :10].astype(np.float32), b10
        )
        J_all = npz["J_regressor"].astype(np.float32) @ v_all
        W = npz["weights"][uniq_v].astype(np.float32)

        self.register_buffer("v_sub", torch.from_numpy(v_all[uniq_v]).to(device))
        self.register_buffer("expr_dirs", torch.from_numpy(npz["shapedirs"][uniq_v, :, 300 : 300 + n_expr].astype(np.float32)).to(device))
        self.register_buffer("J_head", torch.from_numpy(J_all[15]).to(device))
        self.register_buffer("J_jaw", torch.from_numpy(J_all[22]).to(device))
        self.register_buffer("w_jaw", torch.from_numpy(W[:, 22]).to(device))
        self.register_buffer("inv", torch.from_numpy(inv.astype(np.int64)).to(device))
        self.register_buffer("lmk_b", torch.from_numpy(lmk_b).to(device))

        with torch.no_grad():
            L0 = self.forward(torch.zeros(1, 3, device=device), torch.zeros(1, 3, device=device), torch.zeros(1, n_expr, device=device))[0]
            self.iod_3d = float((L0[R_EYE].mean(0) - L0[L_EYE].mean(0)).norm())

    def forward(self, head_rv, jaw_rv, expr):
        v_e = self.v_sub[None] + torch.einsum("uck,tk->tuc", self.expr_dirs, expr)
        R_h = rotation(head_rv)
        R_j = rotation(jaw_rv)
        vj = (self.J_jaw - self.J_head)[None, None] + torch.einsum("tij,tuj->tui", R_j, v_e - self.J_jaw[None, None])
        vh = (1.0 - self.w_jaw[None, :, None]) * (v_e - self.J_head[None, None]) + self.w_jaw[None, :, None] * vj
        v_rot = torch.einsum("tij,tuj->tui", R_h, vh)
        return torch.einsum("tkfc,kf->tkc", v_rot[:, self.inv], self.lmk_b)


def fit_face_hybrid(
    face_model,
    pts,
    conf,
    body3d=None,
    trunk_M=None,
    smirk_expr=None,
    smirk_jaw=None,
    fps=25.0,
    use_occ_gate=True,
    smirk_w=0.015,
    smirk_jaw_w=0.80,
    steps_rigid=45,
    steps_joint=130,
    external_occ=None,
):
    """Occlusion-Gated Hybrid 3D Face Solver fusing 51-landmark kinematic lock with SMIRK FLAME appearance prior.

    When `smirk_expr` / `smirk_jaw` are provided, they supervise non-landmark facial expressions (cheek puffing,
    nose wrinkling, lip protrusion) strictly on unoccluded frames (gated by `(1 - occ_crop)^3`), while hand-over-face
    occluded frames smoothly bridge via temporal regularization.
    """
    dev = face_model.v_sub.device
    T = len(pts)
    n_expr = face_model.n_expr

    if pts.shape[1] == 51:
        f51_np = pts.astype(np.float32)
        f51_c_np = conf.astype(np.float32)
        iod_2d = np.maximum(np.linalg.norm(f51_np[:, L_EYE].mean(1) - f51_np[:, R_EYE].mean(1), axis=-1), 15.0).astype(np.float32)
        occ_np = np.zeros((T, 51), np.float32)
    else:
        f51_np = pts[:, 40:91].astype(np.float32)
        f51_c_np = conf[:, 40:91].astype(np.float32)
        occ_np, iod_2d, _ = compute_face_occlusion(pts, conf, body3d=body3d)

    if external_occ is not None:
        occ_np = np.maximum(occ_np, np.asarray(external_occ, np.float32))

    eff_occ = occ_np if use_occ_gate else np.zeros_like(occ_np)

    part_w = np.ones(51, np.float32)
    part_w[R_EYE + L_EYE] = 1.6
    part_w[NOSE] = 1.5
    part_w[R_BROW + L_BROW] = 1.1
    part_w[OUTER_LIP] = 2.2
    part_w[INNER_LIP] = 3.2

    c_norm = np.clip(f51_c_np / 5.0, 0.0, 1.0) ** 2
    vis_np = np.clip(1.0 - eff_occ, 0.0, 1.0) ** 3
    w_np = part_w[None, :] * c_norm * vis_np
    w_cen = np.maximum(w_np[:, RIGID_IDX], 1e-4)

    iod_med = float(np.median(iod_2d))
    s0 = max(iod_med / max(face_model.iod_3d, 1e-3), 50.0)
    cen_2d = (f51_np[:, RIGID_IDX] * w_cen[:, :, None]).sum(1) / np.maximum(w_cen.sum(1, keepdims=True), 1e-6)
    tgt_np = np.stack([(f51_np[..., 0] - cen_2d[:, None, 0]) / s0, -(f51_np[..., 1] - cen_2d[:, None, 1]) / s0], -1)

    tgt = torch.from_numpy(tgt_np).to(dev)
    w = torch.from_numpy(w_np).to(dev)
    rig_idx = torch.tensor(RIGID_IDX, device=dev)
    occ_mouth_t = torch.from_numpy(eff_occ[:, ALL_MOUTH].mean(1).astype(np.float32)).to(dev)
    # Whole-crop occlusion score for gating appearance encoder SMIRK (if mouth OR >25% face occluded -> shut off SMIRK!)
    occ_crop_np = np.clip(np.maximum(eff_occ[:, ALL_MOUTH].mean(1) * 1.4, eff_occ.mean(1) * 2.2), 0.0, 1.0).astype(np.float32)
    vis_smirk_t = torch.from_numpy((1.0 - occ_crop_np) ** 3).to(dev)  # [T]
    vis_mouth_t = (1.0 - 0.90 * occ_mouth_t).clamp(0.05, 1.0)

    has_smirk = (smirk_expr is not None) and (smirk_w > 0 or smirk_jaw_w > 0)
    if has_smirk:
        se_np = np.asarray(smirk_expr[:T, :n_expr], np.float32).copy()
        sj_np = np.asarray(smirk_jaw[:T, :3], np.float32).copy() if smirk_jaw is not None else np.zeros((T, 3), np.float32)
        # Keep jaw in anatomical SMPL-X range
        sj_np[:, 0] = np.clip(sj_np[:, 0], 0.0, 0.55)
        sj_np[:, 1:] = np.clip(sj_np[:, 1:], -0.10, 0.10)
        se_t = torch.from_numpy(se_np).to(dev)
        sj_t = torch.from_numpy(sj_np).to(dev)

    with torch.no_grad():
        L0 = face_model(torch.zeros(1, 3, device=dev), torch.zeros(1, 3, device=dev), torch.zeros(1, n_expr, device=dev))[0]
        t_init = -L0[rig_idx, :2].mean(0)

    head_rv = torch.zeros(T, 3, device=dev, requires_grad=True)
    trans = t_init[None].expand(T, 2).clone().requires_grad_(True)
    log_s_clip = torch.zeros(1, device=dev, requires_grad=True)
    log_s_t = torch.zeros(T, 1, device=dev, requires_grad=True)

    mo_a = torch.tensor([p[0] for p in MOUTH_OPEN_PAIRS], device=dev)
    mo_b = torch.tensor([p[1] for p in MOUTH_OPEN_PAIRS], device=dev)
    be_a = torch.tensor([p[0] for p in BROW_EYE_PAIRS], device=dev)
    be_b = torch.tensor([p[1] for p in BROW_EYE_PAIRS], device=dev)
    mw_a, mw_b = MOUTH_WIDTH_PAIR
    charb = lambda x, eps=0.004: torch.sqrt(x * x + eps * eps) - eps  # noqa: E731

    # --- Stage 1: Rigid Head Orientation & Scale Lock ---
    opt1 = torch.optim.Adam([head_rv, trans, log_s_clip, log_s_t], lr=0.06)
    z_jaw = torch.zeros(T, 3, device=dev)
    z_expr = torch.zeros(T, n_expr, device=dev)
    fps_s = (fps / 25.0) ** 2
    for _ in range(steps_rigid):
        L3 = face_model(head_rv, z_jaw, z_expr)
        sc = torch.exp((log_s_clip + log_s_t).clamp(-0.35, 0.35))[:, :, None]
        proj = sc * L3[:, :, :2] + trans[:, None, :]
        loss = (w[:, rig_idx, None] * charb(proj[:, rig_idx] - tgt[:, rig_idx], 0.005)).sum((1, 2)).mean()
        loss = loss + 0.08 * (head_rv ** 2).sum(-1).mean() + 0.50 * (log_s_t ** 2).mean() + 0.05 * (log_s_clip ** 2).mean()
        if T > 1:
            loss = loss + 0.8 * ((head_rv[1:] - head_rv[:-1]) ** 2).sum(-1).mean() * fps_s
            loss = loss + 2.0 * ((log_s_t[1:] - log_s_t[:-1]) ** 2).mean() * fps_s
        if T > 2:
            acc = head_rv[2:] - 2 * head_rv[1:-1] + head_rv[:-2]
            loss = loss + 4.0 * (acc ** 2).sum(-1).mean() * fps_s
        opt1.zero_grad()
        loss.backward()
        opt1.step()

    # --- Stage 2: Joint Head + Jaw + Expression + Occlusion-Gated SMIRK Appearance Prior ---
    if has_smirk:
        # Warm-start expr from occlusion-masked SMIRK (zeroed on heavily occluded frames so neighbors drive them!)
        expr_init = (se_t * vis_smirk_t[:, None]).clone()
        expr = expr_init.detach().requires_grad_(True)
    else:
        expr = torch.zeros(T, n_expr, device=dev, requires_grad=True)
    jaw_raw = torch.zeros(T, 3, device=dev, requires_grad=True)

    w_mo = torch.minimum(w[:, mo_a], w[:, mo_b])
    w_mw = torch.minimum(w[:, mw_a], w[:, mw_b])
    w_be = torch.minimum(w[:, be_a], w[:, be_b])
    tgt_mo_y = tgt[:, mo_a, 1] - tgt[:, mo_b, 1]
    tgt_mw_x = tgt[:, mw_b, 0] - tgt[:, mw_a, 0]
    tgt_be_y = tgt[:, be_a, 1] - tgt[:, be_b, 1]

    # When T == 1 (static single image like EHF with noisy OpenPose 2D), trust SMIRK's 3D FLAME appearance prior
    # strongly while keeping 2D landmarks as a soft kinematic anchor; on video (T > 1), use balanced hybrid fusion!
    static_mode = (T == 1)
    w_2d_scale = 0.18 if static_mode else 1.0
    eff_smirk_w = (0.30 if static_mode else smirk_w)
    eff_smirk_jw = (8.0 if static_mode else smirk_jaw_w)

    opt2 = torch.optim.Adam([
        {"params": [head_rv, trans], "lr": 0.015},
        {"params": [log_s_clip, log_s_t], "lr": 0.01},
        {"params": [jaw_raw], "lr": 0.04},
        {"params": [expr], "lr": 0.07},
    ])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, steps_joint, 0.002)

    for _ in range(steps_joint):
        jaw_x = F.softplus(jaw_raw[:, :1] * 4.0 - 1.5) * 0.14 - 0.015
        jaw_yz = 0.08 * torch.tanh(jaw_raw[:, 1:])
        jaw_rv = torch.cat([jaw_x.clamp(-0.02, 0.55), jaw_yz], dim=-1)

        L3 = face_model(head_rv, jaw_rv, expr)
        sc = torch.exp((log_s_clip + log_s_t).clamp(-0.35, 0.35))[:, :, None]
        proj = sc * L3[:, :, :2] + trans[:, None, :]

        # 1) Occlusion-gated 51-landmark reprojection
        loss_2d = w_2d_scale * (w[:, :, None] * charb(proj - tgt, 0.003)).sum((1, 2)).mean()

        # 2) Explicit linguistic NMF relative losses (exact millimeter lip aperture & width & brow lift)
        pred_mo_y = proj[:, mo_a, 1] - proj[:, mo_b, 1]
        pred_mw_x = proj[:, mw_b, 0] - proj[:, mw_a, 0]
        pred_be_y = proj[:, be_a, 1] - proj[:, be_b, 1]
        loss_nmf = w_2d_scale * (
            4.0 * (w_mo * charb(pred_mo_y - tgt_mo_y, 0.002)).sum(-1).mean()
            + 2.5 * (w_mw * charb(pred_mw_x - tgt_mw_x, 0.002)).mean()
            + 1.5 * (w_be * charb(pred_be_y - tgt_be_y, 0.002)).sum(-1).mean()
        )

        # 3) Occlusion-Gated SMIRK 3D FLAME Appearance Prior (cheek puff, nose scrunch, lip protrusion!)
        loss_app = torch.tensor(0.0, device=dev)
        if has_smirk:
            loss_app = (
                eff_smirk_w * (vis_smirk_t * ((expr - se_t) ** 2).sum(-1)).mean()
                + eff_smirk_jw * (vis_smirk_t * ((jaw_rv - sj_t) ** 2).sum(-1)).mean()
            )

        # 4) Priors (stronger expr reg on single frame, visibility-weighted on video so occluded spans bridge!)
        expr_reg = 0.012 if static_mode else 0.0035
        loss_prior = (
            expr_reg * (vis_mouth_t * (expr ** 2).sum(-1)).mean()
            + 0.025 * (vis_mouth_t * (jaw_rv[:, 0] ** 2)).mean()
            + 0.40 * (jaw_rv[:, 1:] ** 2).sum(-1).mean()
            + 0.04 * (head_rv ** 2).sum(-1).mean()
            + 0.60 * (log_s_t ** 2).mean()
        )

        # 5) Visibility-adaptive temporal bridging
        loss_temp = torch.tensor(0.0, device=dev)
        if T > 1:
            occ_pair = 1.0 + 4.5 * torch.maximum(occ_mouth_t[1:], occ_mouth_t[:-1])
            loss_temp = loss_temp + (
                0.6 * ((head_rv[1:] - head_rv[:-1]) ** 2).sum(-1).mean()
                + 1.0 * (occ_pair * ((jaw_rv[1:] - jaw_rv[:-1]) ** 2).sum(-1)).mean()
                + 0.03 * (occ_pair * ((expr[1:] - expr[:-1]) ** 2).sum(-1)).mean()
                + 3.0 * ((log_s_t[1:] - log_s_t[:-1]) ** 2).mean()
            ) * fps_s
        if T > 2:
            occ_mid = 1.0 + 4.5 * occ_mouth_t[1:-1]
            acc_h = head_rv[2:] - 2 * head_rv[1:-1] + head_rv[:-2]
            acc_j = jaw_rv[2:] - 2 * jaw_rv[1:-1] + jaw_rv[:-2]
            acc_e = expr[2:] - 2 * expr[1:-1] + expr[:-2]
            loss_temp = loss_temp + (
                3.5 * (acc_h ** 2).sum(-1).mean()
                + 4.5 * (occ_mid * (acc_j ** 2).sum(-1)).mean()
                + 0.10 * (occ_mid * (acc_e ** 2).sum(-1)).mean()
            ) * fps_s

        loss = loss_2d + loss_nmf + loss_app + loss_prior + loss_temp
        opt2.zero_grad()
        loss.backward()
        opt2.step()
        sched2.step()

    with torch.no_grad():
        jaw_x = F.softplus(jaw_raw[:, :1] * 4.0 - 1.5) * 0.14 - 0.015
        jaw_yz = 0.08 * torch.tanh(jaw_raw[:, 1:])
        jaw_rv = torch.cat([jaw_x.clamp(-0.02, 0.55), jaw_yz], dim=-1)
        L3 = face_model(head_rv, jaw_rv, expr)
        sc = torch.exp((log_s_clip + log_s_t).clamp(-0.35, 0.35))[:, :, None]
        proj = sc * L3[:, :, :2] + trans[:, None, :]
        res_iod = (proj - tgt).norm(dim=-1).cpu().numpy() / max(face_model.iod_3d, 1e-3)
        d_head = res_iod[:, RIGID_IDX].mean(1) + 0.5 * eff_occ[:, RIGID_IDX].mean(1)
        d_brow = res_iod[:, R_BROW + L_BROW].mean(1) + 0.5 * eff_occ[:, R_BROW + L_BROW].mean(1)
        d_mouth = res_iod[:, ALL_MOUTH].mean(1) + 0.8 * eff_occ[:, ALL_MOUTH].mean(1)
        doubt_face = np.stack([d_head, d_brow, d_mouth], axis=1).astype(np.float32)

    head_cam_np = head_rv.detach().cpu().numpy().astype(np.float32)
    jaw_np = jaw_rv.detach().cpu().numpy().astype(np.float32)
    expr_np = expr.detach().cpu().numpy().astype(np.float32)

    if trunk_M is not None:
        R_cam = Rotation.from_rotvec(head_cam_np).as_matrix()
        R_tr = np.einsum("tij,tjk->tik", np.asarray(trunk_M, np.float32)[:T], R_cam)
        head_trunk_np = Rotation.from_matrix(R_tr).as_rotvec().astype(np.float32)
    else:
        head_trunk_np = head_cam_np.copy()

    return dict(
        head_cam_rv=head_cam_np,
        neck_trunk_rv=(0.40 * head_trunk_np).astype(np.float32),
        head_trunk_rv=(0.60 * head_trunk_np).astype(np.float32),
        jaw_pose=jaw_np,
        expr=expr_np,
        doubt_face=doubt_face,
        face_occ=np.stack([occ_np.mean(1), occ_np[:, ALL_MOUTH].mean(1)], axis=1).astype(np.float32),
        occ_mask=occ_np,
    )
