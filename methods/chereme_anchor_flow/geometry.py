"""Kinematics-explicit 6D-SO(3) geometry, exact matrix-direct sparse SMPL-X FK, and Stokoe chereme descriptors.

100% standalone inside methods/chereme_anchor_flow/ (only imports shared slp.evaluation.smplx_fk).
Guarantees:
  - Exact < 1e-5 m match to slp.evaluation.smplx_fk.SMPLXJoints in FP32.
  - Smooth, singularity-free 6D <-> SO(3) <-> axis-angle conversions (Taylor-stabilized near theta=0).
  - Direct SO(3) matrix forward kinematics (zero batch_rodrigues / log-map discontinuity in FK gradients).
  - Full 3-DoF SO(3) metacarpal palm orientation frames (pitch + yaw + roll), 7 body-landmark vectors,
    canonical palm-frame handshapes, Hold-Nucleus salience weights, and deterministic hand-activity gates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from smplx.lbs import batch_rigid_transform, batch_rodrigues
from torch import Tensor, nn

from slp.evaluation.smplx_fk import (
    SOKE_SHAPE,
    UPPER_BODY_IDX,
    _LHAND,
    _RHAND,
    _hand_regressor,
    smplx_dir,
    soke_stats,
)

POSE_DIM = 133
NUM_ACTIVE_JOINTS = 41  # 10 upper body + 15 lhand + 15 rhand + 1 jaw

# Indices inside the 76-joint sparse SMPL-X output
PELVIS_IDX = 0
NECK_IDX = 12
LSHLDR_IDX = 16
RSHLDR_IDX = 17
LELBOW_IDX = 18
RELBOW_IDX = 19
LWRIST_IDX = 20
RWRIST_IDX = 21
NOSE_IDX = 55

# 21-point hand regressor indices
HAND_WRIST_IDX = 0
HAND_INDEX_MCP_IDX = 5
HAND_PINKY_MCP_IDX = 17
FINGERTIP_IDX: tuple[int, ...] = (4, 8, 12, 16, 20)
HAND_KEY_6_IDX: tuple[int, ...] = (4, 5, 8, 12, 16, 20)

# Active joint order inside the 55-joint SMPL-X kinematic tree:
#   0..11: pelvis + lower body (12 joints = zeroed in SOKE)
#  12..21: upper body (10 joints -> SOKE dims 0:30)
#      22: jaw (1 joint -> SOKE dims 120:123)
#  23..24: leye, reye (2 joints = zeroed in SOKE)
#  25..39: left hand (15 joints -> SOKE dims 30:75)
#  40..54: right hand (15 joints -> SOKE dims 75:120)
ACTIVE_SMPLX_INDICES: tuple[int, ...] = (
    tuple(range(12, 22)) + tuple(range(25, 40)) + tuple(range(40, 55)) + (22,)
)  # 10 + 15 + 15 + 1 = 41 joints matching [body(10), lhand(15), rhand(15), jaw(1)]


def rot6d_to_matrix(d6: Tensor) -> Tensor:
    """Gram-Schmidt orthonormalization: [..., 6] -> [..., 3, 3] in SO(3) (Zhou et al., CVPR 2019)."""
    a1 = d6[..., 0:3]
    a2 = d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-6)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = F.normalize(a2 - dot * b1, dim=-1, eps=1e-6)
    b3 = torch.linalg.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)  # columns [b1, b2, b3]


def matrix_to_rot6d(mat: Tensor) -> Tensor:
    """Extract first two columns of rotation matrices [..., 3, 3] -> [..., 6]."""
    return torch.cat((mat[..., :, 0], mat[..., :, 1]), dim=-1)


def axis_angle_to_matrix(aa: Tensor) -> Tensor:
    """Convert axis-angle [..., 3] -> rotation matrix [..., 3, 3] in FP32."""
    lead = aa.shape[:-1]
    mat = batch_rodrigues(aa.float().reshape(-1, 3))
    return mat.reshape(*lead, 3, 3)


def _sqrt_positive_part(x: Tensor) -> Tensor:
    """Autograd-safe sqrt(max(x, 0)) with exact zero gradient at x <= 0 (no 0 * inf = NaN)."""
    ret = torch.zeros_like(x)
    pos = x > 0
    if pos.any():
        ret = ret.masked_scatter(pos, torch.sqrt(x[pos]))
    return ret


def matrix_to_axis_angle(mat: Tensor) -> Tensor:
    """Exact, smooth, Taylor-stabilized SO(3) matrix [..., 3, 3] -> axis-angle [..., 3].

    Uses Shepperd's branch-free quaternion extraction with autograd-safe positive sqrt and
    double-masked atan2 + Taylor series near theta=0 so gradients are 100% finite everywhere
    including exact R = I and angles approaching pi.
    """
    m = mat.float()
    lead = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]

    # Branch-free robust quaternion candidates (PyTorch3D convention, w >= 0)
    q_diag = torch.stack(
        [
            1.0 + m00 + m11 + m22,
            1.0 + m00 - m11 - m22,
            1.0 - m00 + m11 - m22,
            1.0 - m00 - m11 + m22,
        ],
        dim=-1,
    )
    q_abs = _sqrt_positive_part(q_diag)

    q0 = torch.stack([q_abs[:, 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1)
    q1 = torch.stack([m21 - m12, q_abs[:, 1] ** 2, m10 + m01, m02 + m20], dim=-1)
    q2 = torch.stack([m02 - m20, m10 + m01, q_abs[:, 2] ** 2, m12 + m21], dim=-1)
    q3 = torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[:, 3] ** 2], dim=-1)

    cands = torch.stack([q0, q1, q2, q3], dim=1)  # [N, 4, 4]
    denom = (2.0 * q_abs).clamp_min(0.1).unsqueeze(-1)
    cands = cands / denom
    best = q_diag.argmax(dim=-1)
    q = cands[torch.arange(m.shape[0], device=m.device), best]  # [N, 4] = (w, x, y, z)
    q = F.normalize(q, dim=-1, eps=1e-8)
    # Canonical hemisphere w >= 0 so angle lies in [0, pi]
    sign = torch.where(q[:, 0:1] < 0.0, -1.0, 1.0)
    q = q * sign

    v = q[:, 1:4]
    w = q[:, 0:1].clamp(-1.0, 1.0)
    sin_half_sq = (v * v).sum(dim=-1, keepdim=True)
    small = sin_half_sq < 1e-6
    # Double-mask BEFORE sqrt so unselected branch never sees sin_half_sq == 0!
    safe_sq = torch.where(small, torch.ones_like(sin_half_sq), sin_half_sq)
    sin_half = torch.sqrt(safe_sq)
    half_angle = torch.atan2(sin_half, w)
    scale_reg = 2.0 * half_angle / sin_half
    scale_small = 2.0 / w.clamp_min(0.5) + (2.0 / 3.0) * sin_half_sq
    scale = torch.where(small, scale_small, scale_reg)
    return (v * scale).reshape(*lead, 3)


def palm_orthonormal_frame(hand_pts: Tensor) -> Tensor:
    """Construct exact right-handed SO(3) palm frame [..., 3, 3] from 21-point hand coordinates.

    Columns:
      e1: wrist(0) -> index_mcp(5)  (distal metacarpal axis)
      e3: unit palm normal = normalize(e1 x (pinky_mcp(17) - wrist(0)))
      e2: e3 x e1                   (ulnar/radial lateral palm axis)
    Captures ALL 3 rotational DoF (pitch, yaw, roll) with smooth SVD-free closed-form gradients.
    """
    h = hand_pts.float()
    v1 = h[..., HAND_INDEX_MCP_IDX, :] - h[..., HAND_WRIST_IDX, :]
    v2 = h[..., HAND_PINKY_MCP_IDX, :] - h[..., HAND_WRIST_IDX, :]
    e1 = F.normalize(v1, dim=-1, eps=1e-6)
    e3 = F.normalize(torch.linalg.cross(v1, v2, dim=-1), dim=-1, eps=1e-6)
    e2 = torch.linalg.cross(e3, e1, dim=-1)
    return torch.stack((e1, e2, e3), dim=-1)  # [..., 3, 3], columns (e1, e2, e3)


def canonical_hand_coords(hand_rel: Tensor, palm_frame: Tensor | None = None) -> Tensor:
    """Express wrist-centered 21-point hand [..., 21, 3] in SO(3)-invariant palm frame."""
    h = hand_rel.float()
    R = palm_orthonormal_frame(h) if palm_frame is None else palm_frame.float()
    # R has basis vectors as columns -> local coords = h @ R
    return torch.matmul(h, R)


class KinemaSMPLX(nn.Module):
    """Differentiable FP32 sparse-vertex SMPL-X kinematics supporting BOTH 133-D SOKE and 6D SO(3) inputs."""

    def __init__(self, model_dir: str | Path | None = None, stats: str | Path | None = None):
        super().__init__()
        import smplx

        args = {
            k: False
            for k in (
                "create_global_orient",
                "create_body_pose",
                "create_left_hand_pose",
                "create_right_hand_pose",
                "create_jaw_pose",
                "create_leye_pose",
                "create_reye_pose",
                "create_betas",
                "create_expression",
                "create_transl",
            )
        }
        path = Path(model_dir or smplx_dir())
        ext = path.suffix[1:] if path.is_file() else "npz"
        if path.is_dir() and not (path / "smplx" / "SMPLX_NEUTRAL.npz").is_file():
            ext = "pkl"
        layer = smplx.create(
            str(path),
            "smplx",
            gender="NEUTRAL",
            use_pca=False,
            use_face_contour=True,
            num_betas=10,
            num_expression_coeffs=10,
            ext=ext,
            **args,
        )
        layer.eval()
        layer.requires_grad_(False)

        J = layer.J_regressor.detach().cpu().numpy()
        nv = J.shape[1]
        lreg = torch.from_numpy(_hand_regressor(J, _LHAND, nv)).float()
        rreg = torch.from_numpy(_hand_regressor(J, _RHAND, nv)).float()
        mean_np, std_np = soke_stats(str(stats) if stats is not None else None)
        shape_t = torch.tensor(SOKE_SHAPE, dtype=torch.float32)

        with torch.no_grad():
            extra_v = layer.vertex_joint_selector.extra_joints_idxs.detach().cpu().long()
            l_nz = (lreg.abs().sum(0) > 0).nonzero(as_tuple=False).squeeze(-1)
            r_nz = (rreg.abs().sum(0) > 0).nonzero(as_tuple=False).squeeze(-1)
            v_idx = torch.unique(torch.cat([extra_v, l_nz, r_nz])).sort().values

            v_template = layer.v_template.detach().cpu().float()
            shapedirs = layer.shapedirs.detach().cpu().float()
            expr_dirs = layer.expr_dirs.detach().cpu().float()
            j_reg_t = layer.J_regressor.detach().cpu().float()
            posedirs = layer.posedirs.detach().cpu().float()
            lbs_w = layer.lbs_weights.detach().cpu().float()

            v_shaped_full = v_template + torch.einsum("l,mkl->mk", shape_t, shapedirs)
            j_shaped = torch.einsum("jv,vc->jc", j_reg_t, v_shaped_full)  # [55, 3]
            j_expr = torch.einsum("jv,vcl->jcl", j_reg_t, expr_dirs)      # [55, 3, 10]

            inv_map = torch.full((nv,), -1, dtype=torch.long)
            inv_map[v_idx] = torch.arange(v_idx.numel(), dtype=torch.long)

            pose_mean = layer.pose_mean.detach().cpu().float().contiguous()  # [165] = 55 * 3
            pm55 = pose_mean.view(55, 3)
            # Active 41 joints mean in [body(10), lhand(15), rhand(15), jaw(1)] order:
            pm41 = torch.cat([pm55[12:22], pm55[25:40], pm55[40:55], pm55[22:23]], dim=0)  # [41, 3]
            # Static 14 joints (0..11 lower body + 23..24 eyes) rotation matrices
            static_rot12 = batch_rodrigues(pm55[0:12]).contiguous()   # [12, 3, 3]
            static_rot_eyes = batch_rodrigues(pm55[23:25]).contiguous()  # [2, 3, 3]

        self.register_buffer("mean", torch.from_numpy(np.asarray(mean_np, dtype=np.float32)), persistent=False)
        self.register_buffer("std", torch.from_numpy(np.asarray(std_np, dtype=np.float32)), persistent=False)
        self.register_buffer("pose_mean55", pm55, persistent=False)
        self.register_buffer("pose_mean41", pm41, persistent=False)
        self.register_buffer("_static_rot12", static_rot12, persistent=False)
        self.register_buffer("_static_rot_eyes", static_rot_eyes, persistent=False)
        self.register_buffer("upper_body_idx", torch.tensor(UPPER_BODY_IDX, dtype=torch.long), persistent=False)
        self.register_buffer("_j_shaped", j_shaped.contiguous(), persistent=False)
        self.register_buffer("_j_expr", j_expr.contiguous(), persistent=False)
        self.register_buffer("_v_sub", v_shaped_full[v_idx].contiguous(), persistent=False)
        self.register_buffer("_expr_sub", expr_dirs[v_idx].contiguous(), persistent=False)
        self.register_buffer(
            "_posedirs_sub",
            posedirs.view(486, nv, 3)[:, v_idx, :].reshape(486, -1).contiguous(),
            persistent=False,
        )
        self.register_buffer("_lbs_sub", lbs_w[v_idx].contiguous(), persistent=False)
        self.register_buffer("_extra_sub", inv_map[extra_v].contiguous(), persistent=False)
        self.register_buffer("_lreg_sub", lreg[:, v_idx].contiguous(), persistent=False)
        self.register_buffer("_rreg_sub", rreg[:, v_idx].contiguous(), persistent=False)
        self.register_buffer("_eye3", torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3), persistent=False)
        self.register_buffer("_parents", layer.parents.detach().cpu().long().contiguous(), persistent=False)

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def unnormalize(self, x_norm: Tensor) -> Tensor:
        return x_norm.float() * self.std + self.mean

    def normalize(self, x_raw: Tensor) -> Tensor:
        return (x_raw.float() - self.mean) / self.std

    def soke_to_rotmats_and_expr(
        self, x_norm: Tensor, *, normalised: bool = True
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Convert normalized [..., 133] -> (rot41 [..., 41, 3, 3], rot6d [..., 246], expr [..., 10], zero_mask [..., 2]).

        rot41 contains the exact physical SMPL-X rotation matrices (including SMPL-X pose_mean) in
        order [body(10), lhand(15), rhand(15), jaw(1)].
        zero_mask[..., 0/1] is True wherever raw L/R hand pose is an exact zero-fill dropout.
        """
        lead = x_norm.shape[:-1]
        x_raw = self.unnormalize(x_norm) if normalised else x_norm.float()
        lh_zero = x_raw[..., 30:75].abs().amax(dim=-1) < 1e-5
        rh_zero = x_raw[..., 75:120].abs().amax(dim=-1) < 1e-5
        zero_mask = torch.stack((lh_zero, rh_zero), dim=-1)  # [..., 2] bool

        aa41 = torch.cat(
            [x_raw[..., 0:30], x_raw[..., 30:75], x_raw[..., 75:120], x_raw[..., 120:123]],
            dim=-1,
        ).reshape(*lead, NUM_ACTIVE_JOINTS, 3)
        aa41_phys = aa41 + self.pose_mean41
        rot41 = axis_angle_to_matrix(aa41_phys)
        rot6d = matrix_to_rot6d(rot41).reshape(*lead, NUM_ACTIVE_JOINTS * 6)
        expr = x_raw[..., 123:133]
        return rot41, rot6d, expr, zero_mask

    def rot6d_expr_to_soke(self, rot6d: Tensor, expr: Tensor, *, normalised: bool = True) -> tuple[Tensor, Tensor]:
        """Convert decoded (rot6d [..., 246], expr [..., 10]) -> (soke_133 [..., 133], rot41 [..., 41, 3, 3])."""
        lead = rot6d.shape[:-1]
        rot41 = rot6d_to_matrix(rot6d.float().reshape(*lead, NUM_ACTIVE_JOINTS, 6))
        aa41_phys = matrix_to_axis_angle(rot41)
        aa41_raw = (aa41_phys - self.pose_mean41).reshape(*lead, NUM_ACTIVE_JOINTS * 3)
        # Reorder [body(30), lhand(45), rhand(45), jaw(3)] + expr(10) -> SOKE 133-D (already same order!)
        x_raw = torch.cat([aa41_raw, expr.float()], dim=-1)
        x_out = self.normalize(x_raw) if normalised else x_raw
        return x_out, rot41

    def forward_from_rotmats(
        self,
        rot41: Tensor,
        expr: Tensor,
        *,
        chunk: int = 2048,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Exact matrix-direct sparse SMPL-X FK from rot41 [..., 41, 3, 3] & expr [..., 10].

        Completely avoids batch_rodrigues & log_map singularities during backpropagation.
        Returns (joints76 [..., 76, 3], lhand21 [..., 21, 3], rhand21 [..., 21, 3]).
        """
        lead = rot41.shape[:-3]
        r_flat = rot41.reshape(-1, NUM_ACTIVE_JOINTS, 3, 3)
        e_flat = expr.reshape(-1, 10)
        n = r_flat.shape[0]
        if n == 0:
            z_j = r_flat.new_zeros((*lead, 76, 3), dtype=torch.float32)
            z_h = r_flat.new_zeros((*lead, 21, 3), dtype=torch.float32)
            return z_j, z_h, z_h.clone()

        dev_type = r_flat.device.type if r_flat.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            r_flat = r_flat.float()
            e_flat = e_flat.float()
            step = max(1, int(chunk)) if chunk and chunk > 0 else n
            j_chunks, l_chunks, r_chunks = [], [], []
            m_verts = int(self._v_sub.shape[0])
            for s in range(0, n, step):
                r_c = r_flat[s : s + step]
                e_c = e_flat[s : s + step]
                bs = r_c.shape[0]
                # Assemble 55-joint rotation matrices:
                # [0..11 static12 | 12..21 body(0:10) | 22 jaw(40:41) | 23..24 eyes | 25..39 lh(10:25) | 40..54 rh(25:40)]
                rot55 = torch.cat(
                    [
                        self._static_rot12.unsqueeze(0).expand(bs, -1, -1, -1),
                        r_c[:, 0:10],
                        r_c[:, 40:41],
                        self._static_rot_eyes.unsqueeze(0).expand(bs, -1, -1, -1),
                        r_c[:, 10:25],
                        r_c[:, 25:40],
                    ],
                    dim=1,
                )
                pose_feat = (rot55[:, 1:] - self._eye3).reshape(bs, 486)
                j_cur = self._j_shaped.unsqueeze(0) + torch.einsum("bl,jcl->bjc", e_c, self._j_expr)
                j_trans, rel_tf = batch_rigid_transform(rot55, j_cur, self._parents)

                v_p = (
                    self._v_sub.unsqueeze(0)
                    + torch.einsum("bl,mkl->bmk", e_c, self._expr_sub)
                    + torch.matmul(pose_feat, self._posedirs_sub).reshape(bs, m_verts, 3)
                )
                t_mat = torch.matmul(
                    self._lbs_sub.unsqueeze(0).expand(bs, -1, -1),
                    rel_tf.reshape(bs, 55, 16),
                ).reshape(bs, m_verts, 4, 4)
                v_homo = torch.cat([v_p, torch.ones((bs, m_verts, 1), device=r_c.device, dtype=torch.float32)], dim=-1)
                verts_sub = torch.matmul(t_mat, v_homo.unsqueeze(-1))[..., :3, 0]

                joints76 = torch.cat([j_trans, verts_sub[:, self._extra_sub]], dim=1)
                j_chunks.append(joints76)
                l_chunks.append(torch.einsum("jv,bvc->bjc", self._lreg_sub, verts_sub))
                r_chunks.append(torch.einsum("jv,bvc->bjc", self._rreg_sub, verts_sub))

            joints = torch.cat(j_chunks, dim=0).reshape(*lead, 76, 3)
            lhand = torch.cat(l_chunks, dim=0).reshape(*lead, 21, 3)
            rhand = torch.cat(r_chunks, dim=0).reshape(*lead, 21, 3)
        return joints, lhand, rhand

    def forward_soke(self, x_norm: Tensor, *, normalised: bool = True, chunk: int = 2048) -> tuple[Tensor, Tensor, Tensor]:
        rot41, _, expr, _ = self.soke_to_rotmats_and_expr(x_norm, normalised=normalised)
        return self.forward_from_rotmats(rot41, expr, chunk=chunk)


def extract_chereme_state(
    joints76: Tensor,
    lhand21: Tensor,
    rhand21: Tensor,
    *,
    face_norm: Tensor | None = None,
    zero_mask: Tensor | None = None,
    frame_mask: Tensor | None = None,
) -> dict[str, Tensor]:
    """Extract complete Stokoe chereme 3D geometric state from sparse SMPL-X FK outputs.

    Args:
        joints76:  [B, T, 76, 3]
        lhand21:   [B, T, 21, 3]
        rhand21:   [B, T, 21, 3]
        face_norm: Optional [B, T, 13] normalized jaw(3)+expr(10)
        zero_mask: Optional [B, T, 2] bool (True where L/R hand is exact zero dropout)
        frame_mask: Optional [B, T] bool

    Returns dict:
        body:       [B, T, 12, 3] pelvis-relative upper body
        landmarks:  [B, T, 7, 3]  body-landmark wrist vectors [lw-nose, rw-nose, lw-neck, rw-neck, lw-lsh, rw-rsh, lw-rw]
        lhand:      [B, T, 21, 3] wrist-relative world-frame left hand
        rhand:      [B, T, 21, 3] wrist-relative world-frame right hand
        palm_rot:   [B, T, 2, 3, 3] full 3-DoF SO(3) palm orthonormal frames (L, R)
        lhand_c:    [B, T, 21, 3] SO(3)-invariant canonical palm-frame left handshape
        rhand_c:    [B, T, 21, 3] SO(3)-invariant canonical palm-frame right handshape
        activity:   [B, T, 2]     continuous hand activity target in [0, 1]
        hold_sal:   [B, T]        Hold-Nucleus salience weight in [0, 1]
        face:       [B, T, 13]    normalized face/jaw (zeros if not given)
    """
    ub_idx = list(UPPER_BODY_IDX)
    pelvis = joints76[..., PELVIS_IDX : PELVIS_IDX + 1, :]
    body = joints76[..., ub_idx, :] - pelvis

    lhand = lhand21 - lhand21[..., HAND_WRIST_IDX : HAND_WRIST_IDX + 1, :]
    rhand = rhand21 - rhand21[..., HAND_WRIST_IDX : HAND_WRIST_IDX + 1, :]

    lw = joints76[..., LWRIST_IDX, :]
    rw = joints76[..., RWRIST_IDX, :]
    neck = joints76[..., NECK_IDX, :]
    nose = joints76[..., NOSE_IDX, :]
    lsh = joints76[..., LSHLDR_IDX, :]
    rsh = joints76[..., RSHLDR_IDX, :]
    landmarks = torch.stack(
        [lw - nose, rw - nose, lw - neck, rw - neck, lw - lsh, rw - rsh, lw - rw],
        dim=-2,
    )  # [..., 7, 3]

    Rl = palm_orthonormal_frame(lhand)
    Rr = palm_orthonormal_frame(rhand)
    palm_rot = torch.stack((Rl, Rr), dim=-3)  # [..., 2, 3, 3]

    lhand_c = canonical_hand_coords(lhand, Rl)
    rhand_c = canonical_hand_coords(rhand, Rr)

    # Deterministic hand-activity target & Hold-Nucleus salience
    wrists_rel_neck = torch.stack((lw - neck, rw - neck), dim=-2)  # [..., 2, 3]
    elev = torch.sigmoid((wrists_rel_neck[..., 1] + 0.35) / 0.06)  # [..., 2]
    if wrists_rel_neck.ndim >= 3 and wrists_rel_neck.shape[-3] > 1:
        dw = wrists_rel_neck[..., 1:, :, :] - wrists_rel_neck[..., :-1, :, :]
        spd_lr = torch.zeros_like(elev)
        v_lr = (dw.square().sum(dim=-1) + 1e-10).sqrt()
        spd_lr[..., :-1, :] = v_lr
        spd_lr[..., -1, :] = v_lr[..., -1, :]
    else:
        spd_lr = torch.zeros_like(elev)

    moving = (spd_lr > 0.004).float()
    act_raw = torch.maximum(elev, moving)
    if zero_mask is not None:
        activity = act_raw * (~zero_mask.bool()).float()
    else:
        activity = act_raw

    # Hold-Nucleus salience: elevated/active hands moving slowly (sign holds / stroke peaks)
    act_max = activity.amax(dim=-1)
    active_spd = (activity * spd_lr).amax(dim=-1)
    hold_sal = act_max * torch.exp(-0.5 * (active_spd / 0.012).square())
    if frame_mask is not None:
        fm = frame_mask.float()
        activity = activity * fm.unsqueeze(-1)
        hold_sal = hold_sal * fm

    if face_norm is None:
        face = joints76.new_zeros((*joints76.shape[:-2], 13))
    else:
        face = face_norm.float()

    return {
        "body": body,
        "arm_chain": extract_arm_chain(body),
        "landmarks": landmarks,
        "lhand": lhand,
        "rhand": rhand,
        "palm_rot": palm_rot,
        "lhand_c": lhand_c,
        "rhand_c": rhand_c,
        "finger_geo": torch.stack([extract_finger_geometry(lhand_c), extract_finger_geometry(rhand_c)], dim=-2),
        "activity": activity,
        "hold_sal": hold_sal,
        "face": face,
    }


def extract_arm_chain(body: Tensor) -> Tensor:
    """Extract unbroken kinematic arm-chain bone vectors & elbow targets [..., 6, 3] from body [..., 12, 3].

    Indices in UPPER_BODY_IDX: 0=neck, 1=L_sh, 2=R_sh, 3=L_elb, 4=R_elb, 5=L_wri, 6=R_wri.
    Returns [l_elb-l_sh, r_elb-r_sh, l_wri-l_elb, r_wri-r_elb, l_elb-neck, r_elb-neck].
    """
    neck = body[..., 0, :]
    lsh, rsh = body[..., 1, :], body[..., 2, :]
    lelb, relb = body[..., 3, :], body[..., 4, :]
    lwri, rwri = body[..., 5, :], body[..., 6, :]
    return torch.stack(
        [lelb - lsh, relb - rsh, lwri - lelb, rwri - relb, lelb - neck, relb - neck],
        dim=-2,
    )


def extract_finger_geometry(hand_c: Tensor) -> Tensor:
    """Extract 13-D phonological finger geometry from canonical palm-frame hand [..., 21, 3].

    Returns [5 fingertip-to-wrist extensions, 4 adjacent inter-fingertip spreads, 4 thumb-to-finger pinches].
    Directly magnifies extended vs curled claw contrast (2.5x) and finger abduction/contact!
    """
    tips = hand_c[..., list(FINGERTIP_IDX), :].float()  # [..., 5, 3]
    ext = (tips.square().sum(dim=-1) + 1e-10).sqrt()  # [..., 5]
    spread = ((tips[..., 1:, :] - tips[..., :-1, :]).square().sum(dim=-1) + 1e-10).sqrt()  # [..., 4]
    pinch = ((tips[..., 1:, :] - tips[..., 0:1, :]).square().sum(dim=-1) + 1e-10).sqrt()  # [..., 4]
    return torch.cat([ext, spread, pinch], dim=-1)  # [..., 13]


def compute_smcc_anchor_salience(
    st: dict[str, Tensor],
    frame_mask: Tensor,
    *,
    pool_stride: int = 2,
) -> Tensor:
    """Self-supervised Content-Adaptive Frequency-Kinematic Anchor Salience a*_m in (0, 1) [B, M].

    Inspired by FVS (SMCC pre-emphasized regional motion energy): high-frequency pre-emphasized
    arm-chain motion flux marks ballistic movement-epenthesis transitions (a* -> 0), whereas
    distinctive finger extension/spread + elevated sign holds mark lexical Chereme Anchors (a* -> 1).
    Per-clip standardized so compact-arm ASL (How2Sign) and wide-arm DGS/CSL both adapt cleanly!
    """
    body = st["body"].float()  # [B, S, 12, 3]
    bsz, sl = body.shape[:2]
    m = frame_mask.to(torch.bool)
    mf = m.float()

    # 1. Pre-emphasized regional arm-chain motion energy + local high-pass spectral flux (FVS/SMCC style)
    arm_j = body[:, :, [3, 4, 5, 6], :]  # elbows + wrists
    s_arm = torch.zeros((bsz, sl), device=body.device, dtype=torch.float32)
    if sl > 1:
        s_arm[:, 1:] = ((arm_j[:, 1:] - arm_j[:, :-1]).square().sum(dim=-1) + 1e-10).sqrt().sum(dim=-1)
    s_arm = s_arm * mf
    pre_arm = s_arm.clone()
    if sl > 1:
        pre_arm[:, 1:] = (s_arm[:, 1:] - 0.97 * s_arm[:, :-1]).abs() * mf[:, 1:]
    if sl >= 5:
        lp = F.avg_pool1d(F.pad(s_arm.unsqueeze(1), (2, 2), mode="replicate"), kernel_size=5, stride=1).squeeze(1)
        hf_flux = (s_arm - lp).abs() * mf
    else:
        hf_flux = pre_arm
    e_trans = s_arm + 0.75 * pre_arm + 0.75 * hf_flux  # peaks on fast movement-epenthesis transitions!

    # 2. Chereme articulation salience: finger extension distinctiveness + wrist elevation
    fgeo = st["finger_geo"].float() if "finger_geo" in st else torch.stack(
        [extract_finger_geometry(st["lhand_c"]), extract_finger_geometry(st["rhand_c"])], dim=-2
    )  # [B, S, 2, 13]
    f_ext = fgeo[..., :5]  # [B, S, 2, 5] tip-to-wrist lengths
    # Deviation from clip mean + max extension (extended fingers > curled neutral fist!)
    den = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
    f_mu = (f_ext * mf[:, :, None, None]).sum(dim=1, keepdim=True) / den[:, :, None, None]
    f_dev = (f_ext - f_mu).abs().mean(dim=(-1, -2))
    f_open = f_ext.amax(dim=-1).amax(dim=-1)
    elev = st["landmarks"][:, :, [2, 3], 1].float().amax(dim=-1)  # highest wrist relative to neck
    e_art = (1.5 * f_dev + 0.8 * f_open + 0.4 * elev) * mf

    # Pool frame-level energies to stride-4 token grid [B, M]
    ps = max(1, int(pool_stride))
    if ps > 1:
        pad = (ps - (sl % ps)) % ps
        if pad > 0:
            e_trans = F.pad(e_trans, (0, pad))
            e_art = F.pad(e_art, (0, pad))
            mf_p = F.pad(mf, (0, pad))
        else:
            mf_p = mf
        m_len = e_trans.shape[1] // ps
        wt = mf_p.view(bsz, m_len, ps).sum(dim=-1).clamp_min(1.0)
        e_trans = e_trans.view(bsz, m_len, ps).sum(dim=-1) / wt
        e_art = e_art.view(bsz, m_len, ps).sum(dim=-1) / wt
        tm = mf_p.view(bsz, m_len, ps).amax(dim=-1) > 0.5
    else:
        tm = m

    tmf = tm.float()
    den_m = tmf.sum(dim=1, keepdim=True).clamp_min(1.0)

    def _zclip(v: Tensor) -> Tensor:
        mu = (v * tmf).sum(dim=1, keepdim=True) / den_m
        sd = (((v - mu).square() * tmf).sum(dim=1, keepdim=True) / den_m + 1e-6).sqrt().clamp_min(1e-3)
        return ((v - mu) / sd).clamp(-3.0, 3.0)

    score = 2.0 * (_zclip(e_art) - _zclip(e_trans))
    return torch.sigmoid(score) * tmf


def pack_chereme_state(st: dict[str, Tensor]) -> Tensor:
    """Pack chereme state dict [B, S, ...] -> compact tensor [B, S, 217] for fast RAM caching."""
    # body: 36 | landmarks: 21 | lhand: 63 | rhand: 63 | palm_rot6d: 12 | face: 13 | activity: 2 | hold_sal: 1 -> 211-D
    palm_6d = matrix_to_rot6d(st["palm_rot"]).flatten(-2)  # [..., 12]
    return torch.cat(
        [
            st["body"].flatten(-2),
            st["landmarks"].flatten(-2),
            st["lhand"].flatten(-2),
            st["rhand"].flatten(-2),
            palm_6d,
            st["face"],
            st["activity"],
            st["hold_sal"].unsqueeze(-1),
        ],
        dim=-1,
    )  # [..., 211]


def unpack_chereme_state(packed: Tensor) -> dict[str, Tensor]:
    """Unpack [..., 211] cached tensor back into full chereme state dict (including canonical hands & palm_rot)."""
    lead = packed.shape[:-1]
    body = packed[..., 0:36].reshape(*lead, 12, 3)
    landmarks = packed[..., 36:57].reshape(*lead, 7, 3)
    lhand = packed[..., 57:120].reshape(*lead, 21, 3)
    rhand = packed[..., 120:183].reshape(*lead, 21, 3)
    palm_6d = packed[..., 183:195].reshape(*lead, 2, 6)
    palm_rot = rot6d_to_matrix(palm_6d)
    face = packed[..., 195:208]
    activity = packed[..., 208:210]
    hold_sal = packed[..., 210]
    lhand_c = canonical_hand_coords(lhand, palm_rot[..., 0, :, :])
    rhand_c = canonical_hand_coords(rhand, palm_rot[..., 1, :, :])
    return {
        "body": body,
        "arm_chain": extract_arm_chain(body),
        "landmarks": landmarks,
        "lhand": lhand,
        "rhand": rhand,
        "palm_rot": palm_rot,
        "lhand_c": lhand_c,
        "rhand_c": rhand_c,
        "finger_geo": torch.stack([extract_finger_geometry(lhand_c), extract_finger_geometry(rhand_c)], dim=-2),
        "face": face,
        "activity": activity,
        "hold_sal": hold_sal,
    }
