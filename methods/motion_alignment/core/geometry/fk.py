"""Differentiable FP32 SMPL-X forward kinematics matching slp.evaluation.smplx_fk.SMPLXJoints.

Provides both:
  - ``forward(feats)``: full 144 SMPL-X joints + 2x21 regressed hand joints.
  - ``forward_sparse(feats)``: exact sparse-vertex LBS over only the ~1,490 vertices needed
    for joints [0..75] (including pelvis, 12 upper-body joints, Uni-Sign 9 joints, MotionBERT
    17 joints) and both 21-point hand regressors. Matches ``SMPLXJoints`` within < 1e-6 m
    while running ~7-20x faster with < 1 GB VRAM even at 2,048 frames/batch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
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

PELVIS_JOINT_IDX = 0
NECK_JOINT_IDX = 12
LWRIST_JOINT_IDX = 20
RWRIST_JOINT_IDX = 21
NOSE_JOINT_IDX = 55

# 21-point hand regressor layout (matching SMPLXJoints _LHAND / _RHAND):
#   0: wrist
#   1..4: thumb (4 = tip)
#   5..8: index (5 = MCP, 8 = tip)
#   9..12: middle (12 = tip)
#  13..16: ring (16 = tip)
#  17..20: pinky (17 = MCP, 20 = tip)
HAND_WRIST_IDX = 0
HAND_INDEX_MCP_IDX = 5
HAND_PINKY_MCP_IDX = 17
FINGERTIP_IDX: tuple[int, ...] = (4, 8, 12, 16, 20)


class DifferentiableSMPLXFK(nn.Module):
    """Differentiable SMPL-X FK layer identical in convention to ``SMPLXJoints``.

    - Neutral SMPL-X, ``use_pca=False``, ``use_face_contour=True``, fixed ``SOKE_SHAPE``.
    - Layer weights are frozen (``requires_grad=False``), while input pose tensors
      retain full autograd connectivity through joints and regressed 21-point hands.
    - Always runs in FP32 (autocast disabled internally) with optional chunking.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        stats: str | Path | None = None,
    ):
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
        self.layer = smplx.create(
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
        self.layer.eval()
        self.layer.requires_grad_(False)

        J = self.layer.J_regressor.detach().cpu().numpy()
        nv = J.shape[1]
        lreg = torch.from_numpy(_hand_regressor(J, _LHAND, nv)).float()
        rreg = torch.from_numpy(_hand_regressor(J, _RHAND, nv)).float()
        mean_np, std_np = soke_stats(str(stats) if stats is not None else None)
        shape_t = torch.tensor(SOKE_SHAPE, dtype=torch.float32)

        self.register_buffer("lreg", lreg, persistent=False)
        self.register_buffer("rreg", rreg, persistent=False)
        self.register_buffer("shape", shape_t, persistent=False)
        self.register_buffer("mean", torch.from_numpy(np.asarray(mean_np, dtype=np.float32)), persistent=False)
        self.register_buffer("std", torch.from_numpy(np.asarray(std_np, dtype=np.float32)), persistent=False)
        self.register_buffer(
            "upper_body_idx", torch.tensor(UPPER_BODY_IDX, dtype=torch.long), persistent=False
        )

        # Pre-bake sparse-vertex exact LBS tables for fixed SOKE_SHAPE (~1,490 vertices vs 10,475)
        with torch.no_grad():
            extra_v = self.layer.vertex_joint_selector.extra_joints_idxs.detach().cpu().long()
            l_nz = (lreg.abs().sum(0) > 0).nonzero(as_tuple=False).squeeze(-1)
            r_nz = (rreg.abs().sum(0) > 0).nonzero(as_tuple=False).squeeze(-1)
            v_idx = torch.unique(torch.cat([extra_v, l_nz, r_nz])).sort().values

            v_template = self.layer.v_template.detach().cpu().float()
            shapedirs = self.layer.shapedirs.detach().cpu().float()
            expr_dirs = self.layer.expr_dirs.detach().cpu().float()
            j_reg_t = self.layer.J_regressor.detach().cpu().float()
            posedirs = self.layer.posedirs.detach().cpu().float()
            lbs_w = self.layer.lbs_weights.detach().cpu().float()

            v_shaped_full = v_template + torch.einsum("l,mkl->mk", shape_t, shapedirs)
            j_shaped = torch.einsum("jv,vc->jc", j_reg_t, v_shaped_full)  # [55, 3]
            j_expr = torch.einsum("jv,vcl->jcl", j_reg_t, expr_dirs)      # [55, 3, 10]

            inv_map = torch.full((nv,), -1, dtype=torch.long)
            inv_map[v_idx] = torch.arange(v_idx.numel(), dtype=torch.long)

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
            self.register_buffer("_pose_mean", self.layer.pose_mean.detach().cpu().float().contiguous(), persistent=False)
            self.register_buffer("_parents", self.layer.parents.detach().cpu().long().contiguous(), persistent=False)

    @property
    def left_hand_mean(self) -> Tensor:
        return self.layer.left_hand_mean.detach().float()

    @property
    def right_hand_mean(self) -> Tensor:
        return self.layer.right_hand_mean.detach().float()

    def train(self, mode: bool = True):
        # Always keep frozen SMPL-X layer in eval mode.
        super().train(False)
        return self

    def forward_sparse(
        self,
        feats: Tensor,
        *,
        normalised: bool = True,
        chunk: int = 2048,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Fast exact sparse-vertex LBS -> (joints [..., 76, 3], lhand [..., 21, 3], rhand [..., 21, 3]).

        Matches ``SMPLXJoints`` joints[:, :76], lhand, and rhand to < 1e-6 m in FP32.
        """
        if feats.shape[-1] != 133:
            raise ValueError(f"Expected 133-D SOKE features, got shape {tuple(feats.shape)}")
        lead_shape = feats.shape[:-1]
        flat = feats.reshape(-1, 133)
        n = flat.shape[0]
        if n == 0:
            empty_j = flat.new_zeros((*lead_shape, 76, 3), dtype=torch.float32)
            empty_h = flat.new_zeros((*lead_shape, 21, 3), dtype=torch.float32)
            return empty_j, empty_h, empty_h.clone()

        device_type = flat.device.type if flat.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            f = flat.float()
            if normalised:
                f = f * self.std + self.mean
            step = max(1, int(chunk)) if chunk and chunk > 0 else n
            j_chunks: list[Tensor] = []
            l_chunks: list[Tensor] = []
            r_chunks: list[Tensor] = []
            m_verts = int(self._v_sub.shape[0])
            for start in range(0, n, step):
                x = f[start : start + step]
                bs = x.shape[0]
                zeros36 = torch.zeros((bs, 36), device=x.device, dtype=torch.float32)
                z3 = torch.zeros((bs, 3), device=x.device, dtype=torch.float32)
                # SMPL-X full pose order: global(3) + body(63) + jaw(3) + leye(3) + reye(3) + lhand(45) + rhand(45)
                full_pose = torch.cat(
                    [zeros36, x[:, :30], x[:, 120:123], z3, z3, x[:, 30:75], x[:, 75:120]],
                    dim=-1,
                ) + self._pose_mean.unsqueeze(0)
                expr = x[:, 123:133]

                rot_mats = batch_rodrigues(full_pose.reshape(-1, 3)).reshape(bs, 55, 3, 3)
                pose_feat = (rot_mats[:, 1:] - self._eye3).reshape(bs, 486)

                j_cur = self._j_shaped.unsqueeze(0) + torch.einsum("bl,jcl->bjc", expr, self._j_expr)
                j_transformed, rel_transforms = batch_rigid_transform(rot_mats, j_cur, self._parents)

                v_p = (
                    self._v_sub.unsqueeze(0)
                    + torch.einsum("bl,mkl->bmk", expr, self._expr_sub)
                    + torch.matmul(pose_feat, self._posedirs_sub).reshape(bs, m_verts, 3)
                )
                t_mat = torch.matmul(
                    self._lbs_sub.unsqueeze(0).expand(bs, -1, -1),
                    rel_transforms.reshape(bs, 55, 16),
                ).reshape(bs, m_verts, 4, 4)
                v_homo = torch.cat(
                    [v_p, torch.ones((bs, m_verts, 1), device=x.device, dtype=torch.float32)], dim=-1
                )
                verts_sub = torch.matmul(t_mat, v_homo.unsqueeze(-1))[..., :3, 0]

                joints76 = torch.cat([j_transformed, verts_sub[:, self._extra_sub]], dim=1)
                j_chunks.append(joints76)
                l_chunks.append(torch.einsum("jv,bvc->bjc", self._lreg_sub, verts_sub))
                r_chunks.append(torch.einsum("jv,bvc->bjc", self._rreg_sub, verts_sub))

            joints = torch.cat(j_chunks, dim=0).reshape(*lead_shape, 76, 3)
            lhand = torch.cat(l_chunks, dim=0).reshape(*lead_shape, 21, 3)
            rhand = torch.cat(r_chunks, dim=0).reshape(*lead_shape, 21, 3)
        return joints, lhand, rhand

    def forward(
        self,
        feats: Tensor,
        *,
        normalised: bool = True,
        chunk: int = 512,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run full 144-joint differentiable FP32 FK on [..., 133] -> (joints [..., 144, 3], lhand [..., 21, 3], rhand [..., 21, 3])."""
        if feats.shape[-1] != 133:
            raise ValueError(f"Expected 133-D SOKE features, got shape {tuple(feats.shape)}")
        lead_shape = feats.shape[:-1]
        flat = feats.reshape(-1, 133)
        n = flat.shape[0]
        if n == 0:
            empty_j = flat.new_zeros((*lead_shape, 144, 3), dtype=torch.float32)
            empty_h = flat.new_zeros((*lead_shape, 21, 3), dtype=torch.float32)
            return empty_j, empty_h, empty_h.clone()

        device_type = flat.device.type if flat.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            f = flat.float()
            if normalised:
                f = f * self.std + self.mean
            step = max(1, int(chunk)) if chunk and chunk > 0 else n
            j_chunks: list[Tensor] = []
            l_chunks: list[Tensor] = []
            r_chunks: list[Tensor] = []
            for start in range(0, n, step):
                x = f[start : start + step]
                bs = x.shape[0]
                zeros36 = torch.zeros((bs, 36), device=x.device, dtype=torch.float32)
                full = torch.cat([zeros36, x], dim=-1)
                z3 = torch.zeros((bs, 3), device=x.device, dtype=torch.float32)
                o = self.layer(
                    betas=self.shape.expand(bs, -1),
                    global_orient=full[:, :3],
                    body_pose=full[:, 3:66],
                    left_hand_pose=full[:, 66:111],
                    right_hand_pose=full[:, 111:156],
                    jaw_pose=full[:, 156:159],
                    leye_pose=z3,
                    reye_pose=z3,
                    expression=full[:, 159:169],
                )
                j_chunks.append(o.joints)
                l_chunks.append(torch.einsum("jv,tvc->tjc", self.lreg, o.vertices))
                r_chunks.append(torch.einsum("jv,tvc->tjc", self.rreg, o.vertices))

            joints = torch.cat(j_chunks, dim=0).reshape(*lead_shape, 144, 3)
            lhand = torch.cat(l_chunks, dim=0).reshape(*lead_shape, 21, 3)
            rhand = torch.cat(r_chunks, dim=0).reshape(*lead_shape, 21, 3)
        return joints, lhand, rhand
