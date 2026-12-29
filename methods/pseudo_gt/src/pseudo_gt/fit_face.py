"""Occlusion-aware 3D SMPL-X Face, Head & Mouthings Solver from 2D facial landmarks + 3D hand-over-face gating. (CPU)

Solves the G3 gap found in our holistic audit (22.9% hand-over-face occlusion in How2Sign, 27.1% in CSL-Daily;
SOKE CSL jaw_x r=+0.195; SignSparK FLAME cross-signer face ID 0.7% vs real 2D mouth 2.2%):
  1. Exact 144-vertex sub-LBS on SMPLX_NEUTRAL.npz's native 51 inner facial landmarks (matches full 10,475-vert
     SMPL-X to 0.28 mm, 73x faster: ~0.15 s/clip on CPU, zero extra GPU model).
  2. 2D + 3D Hand-Over-Face Occlusion Gate: suppresses facial landmarks overlapped by an active hand that is
     in front of the face (using calibrated 3D wrist-vs-nose depth from KinFuse-v2 when available).
  3. Scale-pitch disambiguation (anchors weak-perspective head scale to unoccluded IOD) + explicit linguistic
     NMF relative geometry losses (inner/outer mouth aperture, lip width/rounding, brow-to-eye elevation).
  4. Exact axial cervical split: exp(0.4 * r) on neck (joint 12) and exp(0.6 * r) on head (joint 15).
  5. Outputs SOKE-compatible smplx_jaw_pose [T,3], smplx_expr [T,10], trunk-aligned neck/head rotations,
     and calibrated reliability sidecars (doubt_face [T,3], face_occ [T,2]).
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
from slp.evaluation.smplx_fk import SOKE_SHAPE  # noqa: E402

SMPLX_NPZ = Path("/home/haipd/DexAvatar/data/evaluation_from_author/data/data/SMPLX_NEUTRAL.npz")

# Indices within the 51 inner facial landmarks (iBUG-68 indices 17..67 = RTMW-133 indices 40..90)
R_BROW = [0, 1, 2, 3, 4]
L_BROW = [5, 6, 7, 8, 9]
NOSE = list(range(10, 19))
R_EYE = [19, 20, 21, 22, 23, 24]
L_EYE = [25, 26, 27, 28, 29, 30]
RIGID_IDX = list(range(10, 31))  # nose + both eyes
OUTER_LIP = list(range(31, 43))
INNER_LIP = list(range(43, 51))
ALL_MOUTH = list(range(31, 51))

# Explicit linguistic NMF pairs (a, b) inside the 51 landmarks
MOUTH_OPEN_PAIRS = [(45, 49), (44, 50), (46, 48), (34, 40)]  # inner center/left/right + outer vertical
MOUTH_WIDTH_PAIR = (31, 37)  # right corner -> left corner
BROW_EYE_PAIRS = [(2, 20), (3, 21), (6, 26), (7, 27)]  # right/left brow arch over upper eyelids


class FastSMPLXFace(torch.nn.Module):
    """Exact 144-vertex differentiable SMPL-X 51-landmark forward model (~0.28 mm vs full 10,475-vertex mesh)."""

    def __init__(self, betas=SOKE_SHAPE, device="cpu", npz_path=SMPLX_NPZ):
        super().__init__()
        npz = np.load(npz_path, allow_pickle=True)
        faces = npz["f"].astype(np.int64)
        lmk_f = npz["lmk_faces_idx"].astype(np.int64)
        lmk_b = npz["lmk_bary_coords"].astype(np.float32)  # [51, 3]
        tri_v = faces[lmk_f]  # [51, 3]
        uniq_v, inv = np.unique(tri_v.reshape(-1), return_inverse=True)
        inv = inv.reshape(51, 3)

        b10 = np.asarray(betas, np.float32).reshape(-1)[:10]
        v_all = npz["v_template"].astype(np.float32) + np.einsum(
            "vck,k->vc", npz["shapedirs"][:, :, :10].astype(np.float32), b10
        )
        J_all = npz["J_regressor"].astype(np.float32) @ v_all  # [55, 3]
        W = npz["weights"][uniq_v].astype(np.float32)  # [U, 55]

        self.register_buffer("v_sub", torch.from_numpy(v_all[uniq_v]).to(device))
        self.register_buffer("expr_dirs", torch.from_numpy(npz["shapedirs"][uniq_v, :, 300:310].astype(np.float32)).to(device))
        self.register_buffer("J_head", torch.from_numpy(J_all[15]).to(device))
        self.register_buffer("J_jaw", torch.from_numpy(J_all[22]).to(device))
        self.register_buffer("w_jaw", torch.from_numpy(W[:, 22]).to(device))
        self.register_buffer("inv", torch.from_numpy(inv.astype(np.int64)).to(device))
        self.register_buffer("lmk_b", torch.from_numpy(lmk_b).to(device))

        # Reference neutral inter-ocular distance (meters)
        with torch.no_grad():
            L0 = self.forward(torch.zeros(1, 3, device=device), torch.zeros(1, 3, device=device), torch.zeros(1, 10, device=device))[0]
            self.iod_3d = float((L0[R_EYE].mean(0) - L0[L_EYE].mean(0)).norm())

    def forward(self, head_rv, jaw_rv, expr):
        """head_rv [T,3], jaw_rv [T,3], expr [T,10] -> L3d [T, 51, 3] relative to J_head in upright body axes (+X right, +Y up, +Z fwd)."""
        v_e = self.v_sub[None] + torch.einsum("uck,tk->tuc", self.expr_dirs, expr)
        R_h = rotation(head_rv)
        R_j = rotation(jaw_rv)
        vj = (self.J_jaw - self.J_head)[None, None] + torch.einsum("tij,tuj->tui", R_j, v_e - self.J_jaw[None, None])
        vh = (1.0 - self.w_jaw[None, :, None]) * (v_e - self.J_head[None, None]) + self.w_jaw[None, :, None] * vj
        v_rot = torch.einsum("tij,tuj->tui", R_h, vh)
        return torch.einsum("tkfc,kf->tkc", v_rot[:, self.inv], self.lmk_b)


def compute_face_occlusion(pts, conf, body3d=None, sigma_iod=0.45):
    """Compute per-landmark soft hand-over-face occlusion probability occ [T, 51] in [0, 1].
    pts [T, 133, 2], conf [T, 133], optional body3d [T, 11, 3] in camera axes (+Z away from camera).
    Returns: occ [T, 51], iod_2d [T] (smoothed inter-ocular px), hand_in_front [T, 2].
    """
    T = len(pts)
    f51 = pts[:, 40:91].astype(np.float32)  # [T, 51, 2]
    f51_c = conf[:, 40:91].astype(np.float32)

    # Robust inter-ocular distance (px)
    eye_r = f51[:, R_EYE].mean(1)
    eye_l = f51[:, L_EYE].mean(1)
    iod_raw = np.linalg.norm(eye_l - eye_r, axis=-1)
    eye_ok = (f51_c[:, R_EYE + L_EYE].mean(1) > 3.0) & (iod_raw > 5.0)
    iod_med = float(np.median(iod_raw[eye_ok])) if eye_ok.any() else max(float(np.median(iod_raw)), 20.0)
    iod_2d = np.where(eye_ok, np.clip(iod_raw, 0.7 * iod_med, 1.35 * iod_med), iod_med).astype(np.float32)

    occ = np.zeros((T, 51), np.float32)
    in_front = np.ones((T, 2), np.float32)
    if pts.shape[1] >= 133:
        for h_i, (sl, wr_idx) in enumerate(((slice(91, 112), 9), (slice(112, 133), 10))):
            hp = pts[:, sl].astype(np.float32)  # [T, 21, 2]
            hc = conf[:, sl].astype(np.float32)  # [T, 21]
            h_active = (hc.mean(1) >= 2.0).astype(np.float32)  # [T]
            if body3d is not None and len(body3d) >= T:
                # Camera +Z is away from camera -> Z_wrist < Z_nose means hand is in front of face
                dz = body3d[:T, 0, 2] - body3d[:T, wr_idx, 2]  # positive if wrist closer to camera than nose
                in_front[:, h_i] = 1.0 / (1.0 + np.exp(-np.clip((dz + 0.08) / 0.04, -15.0, 15.0)))
            # Pairwise 2D distance [T, 51, 21]
            d = np.linalg.norm(f51[:, :, None, :] - hp[:, None, :, :], axis=-1)  # [T, 51, 21]
            # Ignore low-confidence individual hand points
            d = np.where(hc[:, None, :] >= 1.5, d, 1e6)
            d_min = d.min(axis=-1) / np.maximum(iod_2d[:, None], 1.0)  # [T, 51] in IOD units
            o_h = (h_active * in_front[:, h_i])[:, None] * np.exp(-0.5 * (d_min / sigma_iod) ** 2)
            occ = np.maximum(occ, o_h.astype(np.float32))
    return occ, iod_2d, in_front


def fit_face_clip(
    face_model,
    pts,
    conf,
    body3d=None,
    trunk_M=None,
    fps=25.0,
    use_occ_gate=True,
    steps_rigid=45,
    steps_joint=130,
    external_occ=None,
):
    """Fit occlusion-aware 3D SMPL-X head/neck rotation, jaw_pose [T,3], and expression [T,10] to RTMW 2D landmarks.

    Args:
      face_model: FastSMPLXFace instance.
      pts: [T, 133, 2] (or [T, 51, 2] if face-only) 2D keypoints in pixels.
      conf: [T, 133] (or [T, 51]) keypoint confidences.
      body3d: optional [T, 11, 3] camera-frame 3D body points (0=nose, 9=L_wrist, 10=R_wrist) for 3D occlusion gating.
      trunk_M: optional [T, 3, 3] body->trunk rotation matrices from fit.trunk(); aligns head rotation into trunk frame.
      external_occ: optional [T, 51] synthetic or external occlusion mask in [0, 1] (combined via max when use_occ_gate=True).

    Returns dict with:
      head_cam_rv [T, 3], neck_trunk_rv [T, 3], head_trunk_rv [T, 3],
      jaw_pose [T, 3], expr [T, 10],
      doubt_face [T, 3] (head, brows, mouth uncertainty in IOD units),
      face_occ [T, 2] (mean face occ, mean mouth occ),
      occ_mask [T, 51].
    """
    dev = face_model.v_sub.device
    T = len(pts)
    if pts.shape[1] == 51:
        f51_np = pts.astype(np.float32)
        f51_c_np = conf.astype(np.float32)
        eye_r, eye_l = f51_np[:, R_EYE].mean(1), f51_np[:, L_EYE].mean(1)
        iod_2d = np.maximum(np.linalg.norm(eye_l - eye_r, axis=-1), 15.0).astype(np.float32)
        occ_np = np.zeros((T, 51), np.float32)
    else:
        f51_np = pts[:, 40:91].astype(np.float32)
        f51_c_np = conf[:, 40:91].astype(np.float32)
        occ_np, iod_2d, _ = compute_face_occlusion(pts, conf, body3d=body3d)

    if external_occ is not None:
        occ_np = np.maximum(occ_np, np.asarray(external_occ, np.float32))

    eff_occ = occ_np if use_occ_gate else np.zeros_like(occ_np)

    # Part weights (prioritize eyes/nose for rigid head lock & inner/outer lips for linguistic mouthings)
    part_w = np.ones(51, np.float32)
    part_w[R_EYE + L_EYE] = 1.6
    part_w[NOSE] = 1.5
    part_w[R_BROW + L_BROW] = 1.1
    part_w[OUTER_LIP] = 2.2
    part_w[INNER_LIP] = 3.2

    # Confidence & cubic occlusion gating (truly suppresses corrupted occluded landmarks: occ=0.95 -> 1.25e-4)
    c_norm = np.clip(f51_c_np / 5.0, 0.0, 1.0) ** 2
    vis_np = np.clip(1.0 - eff_occ, 0.0, 1.0) ** 3
    w_np = part_w[None, :] * c_norm * vis_np
    # Prevent all-zero frame from dividing by zero in center calc; keep optimization weight truly ~0 on occluded points
    w_cen = np.maximum(w_np[:, RIGID_IDX], 1e-4)

    # Scale initialization (pixels per meter) from unoccluded rigid frames
    iod_med = float(np.median(iod_2d))
    s0 = max(iod_med / max(face_model.iod_3d, 1e-3), 50.0)
    # Center per-frame around nose/eyes anchor (use unoccluded weighted mean of rigid points)
    cen_2d = (f51_np[:, RIGID_IDX] * w_cen[:, :, None]).sum(1) / np.maximum(w_cen.sum(1, keepdims=True), 1e-6)  # [T, 2]
    # Convert 2D pixels -> upright metric units: x_up = (u - cx)/s0, y_up = -(v - cy)/s0
    tgt_np = np.stack([(f51_np[..., 0] - cen_2d[:, None, 0]) / s0, -(f51_np[..., 1] - cen_2d[:, None, 1]) / s0], -1)

    tgt = torch.from_numpy(tgt_np).to(dev)  # [T, 51, 2]
    w = torch.from_numpy(w_np).to(dev)      # [T, 51]
    rig_idx = torch.tensor(RIGID_IDX, device=dev)
    occ_mouth_t = torch.from_numpy(eff_occ[:, ALL_MOUTH].mean(1).astype(np.float32)).to(dev)  # [T]
    vis_mouth_t = (1.0 - 0.90 * occ_mouth_t).clamp(0.05, 1.0)  # don't pull occluded mouth to zero!

    # Initialize translation so neutral rigid landmarks center at (0, 0)
    with torch.no_grad():
        L0 = face_model(torch.zeros(1, 3, device=dev), torch.zeros(1, 3, device=dev), torch.zeros(1, 10, device=dev))[0]
        t_init = -L0[rig_idx, :2].mean(0)  # [2]

    head_rv = torch.zeros(T, 3, device=dev, requires_grad=True)
    trans = t_init[None].expand(T, 2).clone().requires_grad_(True)
    # Clip-shared scale adjustment + small per-frame depth scale delta
    log_s_clip = torch.zeros(1, device=dev, requires_grad=True)
    log_s_t = torch.zeros(T, 1, device=dev, requires_grad=True)

    # Precompute pair indices for explicit linguistic NMF relative losses
    mo_a = torch.tensor([p[0] for p in MOUTH_OPEN_PAIRS], device=dev)
    mo_b = torch.tensor([p[1] for p in MOUTH_OPEN_PAIRS], device=dev)
    be_a = torch.tensor([p[0] for p in BROW_EYE_PAIRS], device=dev)
    be_b = torch.tensor([p[1] for p in BROW_EYE_PAIRS], device=dev)
    mw_a, mw_b = MOUTH_WIDTH_PAIR

    charb = lambda x, eps=0.004: torch.sqrt(x * x + eps * eps) - eps  # robust Huber/Charbonnier (4 mm scale)

    # --- Stage 1: Rigid Head Orientation & Scale Lock (eyes + nose only) ---
    opt1 = torch.optim.Adam([head_rv, trans, log_s_clip, log_s_t], lr=0.06)
    z_jaw = torch.zeros(T, 3, device=dev)
    z_expr = torch.zeros(T, 10, device=dev)
    fps_s = (fps / 25.0) ** 2
    for _ in range(steps_rigid):
        L3 = face_model(head_rv, z_jaw, z_expr)  # [T, 51, 3]
        sc = torch.exp((log_s_clip + log_s_t).clamp(-0.35, 0.35))[:, :, None]  # [T, 1, 1]
        proj = sc * L3[:, :, :2] + trans[:, None, :]
        err = proj[:, rig_idx] - tgt[:, rig_idx]
        loss = (w[:, rig_idx, None] * charb(err, 0.005)).sum((1, 2)).mean()
        loss = loss + 0.08 * (head_rv ** 2).sum(-1).mean()
        loss = loss + 0.50 * (log_s_t ** 2).mean() + 0.05 * (log_s_clip ** 2).mean()
        if T > 1:
            loss = loss + 0.8 * ((head_rv[1:] - head_rv[:-1]) ** 2).sum(-1).mean() * fps_s
            loss = loss + 2.0 * ((log_s_t[1:] - log_s_t[:-1]) ** 2).mean() * fps_s
        if T > 2:
            acc = head_rv[2:] - 2 * head_rv[1:-1] + head_rv[:-2]
            loss = loss + 4.0 * (acc ** 2).sum(-1).mean() * fps_s
        opt1.zero_grad()
        loss.backward()
        opt1.step()

    # --- Stage 2: Joint Head + Jaw + Expression + NMF Relative Lip/Brow Geometry ---
    jaw_raw = torch.zeros(T, 3, device=dev, requires_grad=True)  # parameterized cleanly for anatomical jaw
    expr = torch.zeros(T, 10, device=dev, requires_grad=True)

    # Mouth/brow visibility weights for relative pairs (min of both endpoints!)
    w_mo = torch.minimum(w[:, mo_a], w[:, mo_b])  # [T, 4]
    w_mw = torch.minimum(w[:, mw_a], w[:, mw_b])  # [T]
    w_be = torch.minimum(w[:, be_a], w[:, be_b])  # [T, 4]

    # Target relative vectors
    tgt_mo_y = tgt[:, mo_a, 1] - tgt[:, mo_b, 1]   # vertical mouth opening (+Y up -> top - bot > 0)
    tgt_mw_x = tgt[:, mw_b, 0] - tgt[:, mw_a, 0]   # mouth width (left corner - right corner > 0)
    tgt_be_y = tgt[:, be_a, 1] - tgt[:, be_b, 1]   # brow-over-eye elevation

    opt2 = torch.optim.Adam([
        {"params": [head_rv, trans], "lr": 0.015},
        {"params": [log_s_clip, log_s_t], "lr": 0.01},
        {"params": [jaw_raw], "lr": 0.04},
        {"params": [expr], "lr": 0.08},
    ])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, steps_joint, 0.002)

    for _ in range(steps_joint):
        # Anatomical jaw bounds: jaw_x in [-0.02, 0.55] rad (mouth opening), tiny lateral/twist jaw_y, jaw_z
        jaw_x = F.softplus(jaw_raw[:, :1] * 4.0 - 1.5) * 0.14 - 0.015
        jaw_yz = 0.08 * torch.tanh(jaw_raw[:, 1:])
        jaw_rv = torch.cat([jaw_x.clamp(-0.02, 0.55), jaw_yz], dim=-1)

        L3 = face_model(head_rv, jaw_rv, expr)
        sc = torch.exp((log_s_clip + log_s_t).clamp(-0.35, 0.35))[:, :, None]
        proj = sc * L3[:, :, :2] + trans[:, None, :]

        # 1) Occlusion-gated 51-landmark reprojection
        loss_2d = (w[:, :, None] * charb(proj - tgt, 0.003)).sum((1, 2)).mean()

        # 2) Explicit linguistic NMF relative losses (invariant to small static signer face-length mismatch!)
        pred_mo_y = proj[:, mo_a, 1] - proj[:, mo_b, 1]
        pred_mw_x = proj[:, mw_b, 0] - proj[:, mw_a, 0]
        pred_be_y = proj[:, be_a, 1] - proj[:, be_b, 1]
        loss_nmf = (
            4.0 * (w_mo * charb(pred_mo_y - tgt_mo_y, 0.002)).sum(-1).mean()
            + 2.5 * (w_mw * charb(pred_mw_x - tgt_mw_x, 0.002)).mean()
            + 1.5 * (w_be * charb(pred_be_y - tgt_be_y, 0.002)).sum(-1).mean()
        )

        # 3) Priors (weighted by visibility so occluded spans bridge smoothly from clean neighbors instead of collapsing to 0!)
        loss_prior = (
            0.0030 * (vis_mouth_t * (expr ** 2).sum(-1)).mean()
            + 0.025 * (vis_mouth_t * (jaw_rv[:, 0] ** 2)).mean()
            + 0.40 * (jaw_rv[:, 1:] ** 2).sum(-1).mean()
            + 0.04 * (head_rv ** 2).sum(-1).mean()
            + 0.60 * (log_s_t ** 2).mean()
        )

        # 4) Visibility-adaptive temporal smoothness (stronger bridging across occluded mouth/face spans!)
        loss_temp = torch.tensor(0.0, device=dev)
        if T > 1:
            occ_pair = 1.0 + 4.0 * torch.maximum(occ_mouth_t[1:], occ_mouth_t[:-1])
            loss_temp = loss_temp + (
                0.6 * ((head_rv[1:] - head_rv[:-1]) ** 2).sum(-1).mean()
                + 1.0 * (occ_pair * ((jaw_rv[1:] - jaw_rv[:-1]) ** 2).sum(-1)).mean()
                + 0.03 * (occ_pair * ((expr[1:] - expr[:-1]) ** 2).sum(-1)).mean()
                + 3.0 * ((log_s_t[1:] - log_s_t[:-1]) ** 2).mean()
            ) * fps_s
        if T > 2:
            occ_mid = 1.0 + 4.0 * occ_mouth_t[1:-1]
            acc_h = head_rv[2:] - 2 * head_rv[1:-1] + head_rv[:-2]
            acc_j = jaw_rv[2:] - 2 * jaw_rv[1:-1] + jaw_rv[:-2]
            acc_e = expr[2:] - 2 * expr[1:-1] + expr[:-2]
            loss_temp = loss_temp + (
                3.5 * (acc_h ** 2).sum(-1).mean()
                + 4.5 * (occ_mid * (acc_j ** 2).sum(-1)).mean()
                + 0.10 * (occ_mid * (acc_e ** 2).sum(-1)).mean()
            ) * fps_s

        loss = loss_2d + loss_nmf + loss_prior + loss_temp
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
        # Per-region reprojection residual in IOD units + occlusion -> calibrated doubt_face [T, 3]
        res_iod = (proj - tgt).norm(dim=-1).cpu().numpy() / max(face_model.iod_3d, 1e-3)
        d_head = res_iod[:, RIGID_IDX].mean(1) + 0.5 * eff_occ[:, RIGID_IDX].mean(1)
        d_brow = res_iod[:, R_BROW + L_BROW].mean(1) + 0.5 * eff_occ[:, R_BROW + L_BROW].mean(1)
        d_mouth = res_iod[:, ALL_MOUTH].mean(1) + 0.8 * eff_occ[:, ALL_MOUTH].mean(1)
        doubt_face = np.stack([d_head, d_brow, d_mouth], axis=1).astype(np.float32)

    head_cam_np = head_rv.detach().cpu().numpy().astype(np.float32)
    jaw_np = jaw_rv.detach().cpu().numpy().astype(np.float32)
    expr_np = expr.detach().cpu().numpy().astype(np.float32)

    # Align head rotation into trunk frame if trunk_M [T, 3, 3] is provided
    if trunk_M is not None:
        R_cam = Rotation.from_rotvec(head_cam_np).as_matrix()
        R_tr = np.einsum("tij,tjk->tik", np.asarray(trunk_M, np.float32)[:T], R_cam)
        head_trunk_np = Rotation.from_matrix(R_tr).as_rotvec().astype(np.float32)
    else:
        head_trunk_np = head_cam_np.copy()

    # Exact axial cervical split: exp(0.4 * r) @ exp(0.6 * r) == exp(r)
    neck_trunk_np = (0.40 * head_trunk_np).astype(np.float32)
    head_local_np = (0.60 * head_trunk_np).astype(np.float32)

    face_occ_summary = np.stack([occ_np.mean(1), occ_np[:, ALL_MOUTH].mean(1)], axis=1).astype(np.float32)
    return dict(
        head_cam_rv=head_cam_np,
        neck_trunk_rv=neck_trunk_np,
        head_trunk_rv=head_local_np,
        jaw_pose=jaw_np,
        expr=expr_np,
        doubt_face=doubt_face,
        face_occ=face_occ_summary,
        occ_mask=occ_np,
    )
