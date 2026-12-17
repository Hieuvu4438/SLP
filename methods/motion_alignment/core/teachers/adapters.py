"""Frozen teacher adapters (MaDiS/SOKE, Uni-Sign, MotionBERT), controls, stats, and sharded cache.

Implements docs/proposal11_motion_alignment/02_teachers.md, 04_codec.md §4, and 06_experiments.md §2–3.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import pickle
import sys
from functools import partial
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from slp.paths import PROJECT_ROOT

from ..data.pose import BODY_PART_DIM, LHAND_PART_DIM, RHAND_PART_DIM, split_pose_parts
from .stgcn import Graph, get_stgcn_chain

TEACHER_SHA256: dict[str, str] = {
    "tokenizer.ckpt": "fcc63962aa3c6451fde09c4c8c8236b2b2bde2d37cc1e17b1131eb8d70aae8a9",
    "csl_stage1_weight.pth": "3c81cf4a087e9e81581e57a2f33f8f0acf87b518a1ada540a660a76cdb144ced",
    "latest_epoch.bin": "02a9ee017e5c9d688b5dd41e0055bddb75b6eee7f5eed326a8cdc6e5bf08eaf8",
    "siclip.ckpt": "bddb5a789951af7c9a9fa22a3e75f7b96f0327e229edb0d12ccd669280988a94",
}

# Uni-Sign COCO WholeBody [0, 3..10] -> SMPL-X 144 joints
UNISIGN_BODY_SMPLX_IDX: tuple[int, ...] = (55, 59, 58, 16, 17, 18, 19, 20, 21)

# MotionBERT H36M 17-joint approximation from SMPL-X 144 joints (02_teachers.md §2)
MOTIONBERT_H36M_SMPLX_IDX: tuple[int, ...] = (
    0, 2, 5, 8, 1, 4, 7, 6, 12, 55, 15, 16, 18, 20, 17, 19, 21
)
MOTIONBERT_UPPER_BODY_SLICE: tuple[int, ...] = (8, 9, 10, 11, 12, 13, 14, 15, 16)


def verify_file_sha256(path: str | Path, expected_sha256: str) -> str:
    """Compute SHA-256 digest of ``path`` and assert it equals ``expected_sha256``."""
    p = Path(path)
    with open(p, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {p}: got {digest}, expected {expected_sha256}")
    return digest


def _resolve_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


# ---------------------------------------------------------------------------
# MaDiS / SOKE ResNet1D pre-quantization encoder (exact key match to tokenizer.ckpt)
# ---------------------------------------------------------------------------


class _LegacyWordVectorizer:
    """Placeholder matching MaDiS's legacy Lightning checkpoint unpickler."""


class _MaDiSUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith("mGPT."):
            return _LegacyWordVectorizer
        return super().find_class(module, name)


class _MaDiSPickleModule:
    __name__ = "madis_checkpoint_pickle"
    Unpickler = _MaDiSUnpickler
    Pickler = pickle.Pickler
    load = staticmethod(pickle.load)
    loads = staticmethod(pickle.loads)
    dump = staticmethod(pickle.dump)
    dumps = staticmethod(pickle.dumps)


def _load_madis_state_dict(path: Path, verify_sha256: bool = False) -> dict[str, Tensor]:
    if verify_sha256 and path.name in TEACHER_SHA256:
        verify_file_sha256(path, TEACHER_SHA256[path.name])
    ckpt = torch.load(
        path,
        map_location="cpu",
        mmap=True,
        pickle_module=_MaDiSPickleModule,
        weights_only=False,
    )
    return ckpt["state_dict"]


class _ResConv1DBlock(nn.Module):
    def __init__(self, n_in: int, n_state: int, dilation: int = 1):
        super().__init__()
        self.norm1 = nn.Identity()
        self.norm2 = nn.Identity()
        self.activation1 = nn.ReLU()
        self.activation2 = nn.ReLU()
        self.conv1 = nn.Conv1d(n_in, n_state, 3, 1, dilation, dilation)
        self.conv2 = nn.Conv1d(n_state, n_in, 1, 1, 0)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(self.activation1(self.norm1(x)))
        h = self.conv2(self.activation2(self.norm2(h)))
        return h + x


class _Resnet1D(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_depth: int = 3,
        dilation_growth_rate: int = 3,
        reverse_dilation: bool = True,
    ):
        super().__init__()
        blocks = [
            _ResConv1DBlock(n_in, n_in, dilation=dilation_growth_rate**d) for d in range(n_depth)
        ]
        if reverse_dilation:
            blocks = blocks[::-1]
        self.model = nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)


class MaDiSResNetEncoder(nn.Module):
    """Exact replica of MaDiS/SOKE ``mGPT.archs.mgpt_vq.Encoder`` (down_t=2, width=512)."""

    def __init__(
        self,
        input_emb_width: int,
        output_emb_width: int = 512,
        down_t: int = 2,
        stride_t: int = 2,
        width: int = 512,
        depth: int = 3,
        dilation_growth_rate: int = 3,
    ):
        super().__init__()
        filter_t, pad_t = stride_t * 2, stride_t // 2
        blocks: list[nn.Module] = [
            nn.Conv1d(input_emb_width, width, 3, 1, 1),
            nn.ReLU(),
        ]
        for _ in range(down_t):
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(width, width, filter_t, stride_t, pad_t),
                    _Resnet1D(width, depth, dilation_growth_rate, reverse_dilation=True),
                )
            )
        blocks.append(nn.Conv1d(width, output_emb_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward_s2(self, x_bct: Tensor) -> Tensor:
        """Tap ``encoder.model[:3]`` -> [B, 512, T/2]."""
        return self.model[:3](x_bct)

    def forward_s4(self, x_bct: Tensor) -> Tensor:
        """Full pre-VQ encoder output -> [B, 512, T/4]."""
        return self.model(x_bct)


def _reset_all_learnable_layers(module: nn.Module, seed: int) -> None:
    """Re-initialize all learnable layers & reset BatchNorm running stats deterministically."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        for m in module.modules():
            if hasattr(m, "reset_parameters") and callable(m.reset_parameters):
                m.reset_parameters()
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.reset_running_stats()
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


class MaDiSTeacher(nn.Module):
    """Frozen MaDiS/SOKE pre-quantization 3-part encoder teacher (body/lhand/rhand -> 512D)."""

    OUTPUT_DIMS = {"body": 512, "lhand": 512, "rhand": 512}

    def __init__(
        self,
        ckpt_path: str | Path | None = "third_party/MaDiS/hf_assets/tokenizer.ckpt",
        *,
        tap: str = "s2",
        random_init: bool = False,
        random_seed: int = 17,
        verify_sha256: bool = False,
    ):
        super().__init__()
        if tap not in ("s2", "s4"):
            raise ValueError(f"MaDiS tap must be 's2' or 's4', got {tap!r}")
        self.tap = tap
        self.native_stride = 2 if tap == "s2" else 4
        self.encoders = nn.ModuleDict(
            {
                "body": MaDiSResNetEncoder(BODY_PART_DIM),
                "lhand": MaDiSResNetEncoder(LHAND_PART_DIM),
                "rhand": MaDiSResNetEncoder(RHAND_PART_DIM),
            }
        )
        if random_init:
            _reset_all_learnable_layers(self.encoders, seed=random_seed)
        elif ckpt_path is not None:
            path = _resolve_path(ckpt_path)
            sd = _load_madis_state_dict(path, verify_sha256=verify_sha256)
            for part, prefix in (
                ("body", "vae.encoder."),
                ("lhand", "hand_vae.encoder."),
                ("rhand", "rhand_vae.encoder."),
            ):
                if part == "body" and not any(k.startswith(prefix) for k in sd):
                    prefix = "motion_vae.encoder."
                sub = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
                if not sub:
                    raise KeyError(f"No keys with prefix {prefix!r} in {path}")
                self.encoders[part].load_state_dict(sub, strict=True)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def extract_clip(self, pose_norm: Tensor) -> dict[str, Tensor]:
        """Extract exact-length features for one normalized clip [T, 133] -> {body, lhand, rhand}: [S, 512]."""
        if pose_norm.ndim != 2 or pose_norm.shape[1] != 133:
            raise ValueError(f"Expected [T, 133], got {tuple(pose_norm.shape)}")
        dev = next(self.parameters()).device
        x = pose_norm.to(device=dev, dtype=torch.float32)
        xb, xl, xr = split_pose_parts(x)
        out: dict[str, Tensor] = {}
        for part, feat in (("body", xb), ("lhand", xl), ("rhand", xr)):
            inp = feat.transpose(0, 1).unsqueeze(0)  # [1, C, T]
            enc: MaDiSResNetEncoder = self.encoders[part]  # type: ignore[assignment]
            h = enc.forward_s2(inp) if self.tap == "s2" else enc.forward_s4(inp)
            seq = h[0].transpose(0, 1).contiguous()  # [S, 512]
            if not torch.isfinite(seq).all():
                raise RuntimeError(f"Non-finite MaDiS feature for part {part}")
            out[part] = seq
        return out


# ---------------------------------------------------------------------------
# Uni-Sign Stage 1 pose-only ST-GCN teacher
# ---------------------------------------------------------------------------


class UniSignTeacher(nn.Module):
    """Frozen Uni-Sign Stage-1 pose-only ST-GCN teacher (body/lhand/rhand 256D, coord 768D)."""

    OUTPUT_DIMS = {"body": 256, "lhand": 256, "rhand": 256, "coord": 768}

    def __init__(
        self,
        ckpt_path: str | Path | None = "third_party/unisign_ckpt/csl_stage1_weight.pth",
        *,
        pool: int = 2,
        random_init: bool = False,
        random_seed: int = 17,
        verify_sha256: bool = False,
    ):
        super().__init__()
        self.pool = int(pool)
        self.proj_linear = nn.ModuleDict()
        self.gcn_modules = nn.ModuleDict()
        self.fusion_gcn_modules = nn.ModuleDict()
        for part in ("body", "left", "right"):
            adj = torch.tensor(
                Graph(layout=part, strategy="distance", max_hop=1).A, dtype=torch.float32
            )
            g_mod, d_out = get_stgcn_chain(64, "spatial", (1, len(adj)), adj.clone(), True)
            t_mod, _ = get_stgcn_chain(d_out, "temporal", (5, len(adj)), adj.clone(), True)
            self.proj_linear[part] = nn.Linear(3, 64)
            self.gcn_modules[part] = g_mod
            self.fusion_gcn_modules[part] = t_mod

        if random_init:
            _reset_all_learnable_layers(self, seed=random_seed)
        elif ckpt_path is not None:
            path = _resolve_path(ckpt_path)
            if verify_sha256 and path.name in TEACHER_SHA256:
                verify_file_sha256(path, TEACHER_SHA256[path.name])
            raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
            for part in ("body", "left", "right"):
                for prefix, mod in (
                    ("proj_linear", self.proj_linear[part]),
                    ("gcn_modules", self.gcn_modules[part]),
                    ("fusion_gcn_modules", self.fusion_gcn_modules[part]),
                ):
                    p = f"{prefix}.{part}."
                    sub = {k[len(p) :]: v for k, v in sd.items() if k.startswith(p)}
                    if not sub:
                        raise KeyError(f"No keys with prefix {p!r} in {path}")
                    mod.load_state_dict(sub, strict=True)

        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @staticmethod
    def _rotate_yaw(pts: Tensor, yaw_deg: float) -> Tensor:
        if yaw_deg == 0.0:
            return pts
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
        return torch.stack([c * x + s * z, y, -s * x + c * z], dim=-1)

    @torch.no_grad()
    def extract_clip_from_fk(
        self,
        joints: Tensor,
        lhand: Tensor,
        rhand: Tensor,
        *,
        pool: int | None = None,
        camera_yaw_deg: float = 0.0,
        confidence: float = 1.0,
    ) -> tuple[dict[str, Tensor], bool]:
        """Extract Uni-Sign ST-GCN features from SMPL-X FK outputs for one clip.

        Args:
            joints: [T, 144, 3] SMPL-X 3D joints.
            lhand:  [T, 21, 3] regressed left hand 3D joints.
            rhand:  [T, 21, 3] regressed right hand 3D joints.

        Returns:
            (features_dict, valid) where features_dict has keys ``body`` [S, 256],
            ``lhand`` [S, 256], ``rhand`` [S, 256], ``coord`` [S, 768].
            If bbox scale < 1e-6 or non-finite, returns zero tensors and ``valid=False``.
        """
        dev = next(self.parameters()).device
        p_stride = self.pool if pool is None else int(pool)
        t_len = int(joints.shape[0])
        s_len = t_len // p_stride if p_stride > 1 else t_len

        j = self._rotate_yaw(joints.to(device=dev, dtype=torch.float32).clone(), camera_yaw_deg)
        lh = self._rotate_yaw(lhand.to(device=dev, dtype=torch.float32).clone(), camera_yaw_deg)
        rh = self._rotate_yaw(rhand.to(device=dev, dtype=torch.float32).clone(), camera_yaw_deg)
        if not (torch.isfinite(j).all() and torch.isfinite(lh).all() and torch.isfinite(rh).all()):
            return self._zero_output(s_len, dev), False

        # Orthographic (X, -Y, confidence)
        j[..., 1].neg_()
        lh[..., 1].neg_()
        rh[..., 1].neg_()

        b = j[:, list(UNISIGN_BODY_SMPLX_IDX), :2]  # [T, 9, 2]
        b_max = b.amax(dim=(0, 1))
        b_min = b.amin(dim=(0, 1))
        scale = (b_max - b_min).max()
        if not torch.isfinite(scale) or float(scale.item()) < 1e-6:
            return self._zero_output(s_len, dev), False

        b_norm = (2.0 * b - b_max - b_min) / scale
        l_norm = (lh[:, :, :2] - lh[:, :1, :2]) / scale
        r_norm = (rh[:, :, :2] - rh[:, :1, :2]) / scale

        per_part: dict[str, Tensor] = {}
        body_spatial: Tensor | None = None
        for part, coords in (("body", b_norm), ("left", l_norm), ("right", r_norm)):
            conf = torch.full_like(coords[:, :, :1], float(confidence))
            inp = torch.cat([coords.clamp(-1.0, 1.0), conf], dim=-1)  # [T, V, 3]
            h = self.proj_linear[part](inp.unsqueeze(0)).permute(0, 3, 1, 2)  # [1, 64, T, V]
            h = self.gcn_modules[part](h)  # [1, 256, T, V]
            if part == "body":
                body_spatial = h
            else:
                assert body_spatial is not None
                wrist_idx = -2 if part == "left" else -1
                h = h + body_spatial[..., wrist_idx].unsqueeze(-1)
            y = self.fusion_gcn_modules[part](h).mean(dim=-1).transpose(1, 2)[0]  # [T, 256]
            if not torch.isfinite(y).all():
                return self._zero_output(s_len, dev), False
            per_part[part] = y

        def _pool_seq(seq: Tensor) -> Tensor:
            if p_stride <= 1:
                return seq.contiguous()
            usable = (seq.shape[0] // p_stride) * p_stride
            return seq[:usable].reshape(-1, p_stride, seq.shape[-1]).mean(dim=1).contiguous()

        body_f = _pool_seq(per_part["body"])
        lhand_f = _pool_seq(per_part["left"])
        rhand_f = _pool_seq(per_part["right"])
        coord_f = torch.cat([body_f, lhand_f, rhand_f], dim=-1)  # [S, 768]
        return {"body": body_f, "lhand": lhand_f, "rhand": rhand_f, "coord": coord_f}, True

    @staticmethod
    def _zero_output(s_len: int, device: torch.device) -> dict[str, Tensor]:
        return {
            "body": torch.zeros((s_len, 256), device=device, dtype=torch.float32),
            "lhand": torch.zeros((s_len, 256), device=device, dtype=torch.float32),
            "rhand": torch.zeros((s_len, 256), device=device, dtype=torch.float32),
            "coord": torch.zeros((s_len, 768), device=device, dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# MotionBERT DSTformer upper-body teacher (A5 control, 02_teachers.md §2)
# ---------------------------------------------------------------------------


def _motionbert_crop_scale(motion: np.ndarray) -> np.ndarray:
    """Deterministic equivalent of MotionBERT ``crop_scale(motion, scale_range=[1, 1])``."""
    result = motion.copy()
    valid = motion[motion[..., 2] != 0][:, :2]
    if len(valid) < 4:
        return np.zeros_like(motion)
    xmin, ymin = valid[:, 0].min(), valid[:, 1].min()
    xmax, ymax = valid[:, 0].max(), valid[:, 1].max()
    scale = max(float(xmax - xmin), float(ymax - ymin))
    if scale <= 1e-12:
        return np.zeros_like(motion)
    xs = (xmin + xmax - scale) / 2.0
    ys = (ymin + ymax - scale) / 2.0
    result[..., :2] = (motion[..., :2] - np.array([xs, ys], dtype=motion.dtype)) / scale
    result[..., :2] = (result[..., :2] - 0.5) * 2.0
    return np.clip(result, -1.0, 1.0)


def _triangular_window_weights(length: int, floor: float = 0.1, device: torch.device | str = "cpu") -> Tensor:
    """Triangular window weights peaking at 1.0 in center with floor 0.1 at edges."""
    if length <= 1:
        return torch.ones(length, device=device, dtype=torch.float32)
    pos = torch.linspace(0.0, 1.0, steps=length, device=device, dtype=torch.float32)
    tri = 1.0 - 2.0 * (pos - 0.5).abs()  # 0 at edges, 1 at center
    return floor + (1.0 - floor) * tri


class MotionBERTTeacher(nn.Module):
    """Frozen MotionBERT DSTformer teacher for upper-body control A5 (02_teachers.md §2)."""

    WINDOW = 243
    STRIDE = 192
    OUTPUT_DIM = 512

    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        *,
        pool: int = 2,
        random_init: bool = False,
        random_seed: int = 17,
        verify_sha256: bool = False,
    ):
        super().__init__()
        self.pool = int(pool)
        mb_root = str(PROJECT_ROOT / "third_party" / "MotionBERT")
        if mb_root not in sys.path:
            sys.path.insert(0, mb_root)
        from lib.model.DSTformer import DSTformer  # type: ignore[import-not-found]

        self.model = DSTformer(
            dim_feat=512,
            mlp_ratio=2,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        if random_init:
            _reset_all_learnable_layers(self.model, seed=random_seed)
        elif ckpt_path is not None:
            path = _resolve_path(ckpt_path)
            if verify_sha256 and path.name in TEACHER_SHA256:
                verify_file_sha256(path, TEACHER_SHA256[path.name])
            raw = torch.load(path, map_location="cpu", weights_only=True)
            sd = raw["model_pos"] if isinstance(raw, dict) and "model_pos" in raw else raw
            cleaned = {k.removeprefix("module."): v for k, v in sd.items()}
            self.model.load_state_dict(cleaned, strict=True)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def extract_clip_from_fk(self, joints: Tensor, *, pool: int | None = None) -> tuple[Tensor, bool]:
        """Extract upper-body [S, 512] features using clip-level crop_scale + 243/192 sliding window."""
        dev = next(self.parameters()).device
        p_stride = self.pool if pool is None else int(pool)
        t_len = int(joints.shape[0])
        s_len = t_len // p_stride if p_stride > 1 else t_len

        if not torch.isfinite(joints).all():
            return torch.zeros((s_len, self.OUTPUT_DIM), device=dev), False

        # Approximate H36M 17 joints, (X, -Y, 1.0)
        x = joints[:, list(MOTIONBERT_H36M_SMPLX_IDX)].detach().cpu().float().clone()
        x[..., 1].neg_()
        x[..., 2] = 1.0
        normed = _motionbert_crop_scale(x.numpy()).astype(np.float32)  # [T, 17, 3]
        inp = torch.from_numpy(normed).to(device=dev)

        if t_len <= self.WINDOW:
            rep = self.model.get_representation(inp.unsqueeze(0))[0]  # [T, 17, 512]
        else:
            starts = list(range(0, t_len - self.WINDOW + 1, self.STRIDE))
            if starts[-1] != t_len - self.WINDOW:
                starts.append(t_len - self.WINDOW)
            win_w = _triangular_window_weights(self.WINDOW, floor=0.1, device=dev)
            acc = torch.zeros((t_len, 17, self.OUTPUT_DIM), device=dev, dtype=torch.float32)
            wsum = torch.zeros((t_len, 1, 1), device=dev, dtype=torch.float32)
            for st in starts:
                chunk = inp[st : st + self.WINDOW].unsqueeze(0)
                sub_rep = self.model.get_representation(chunk)[0]  # [243, 17, 512]
                w = win_w[:, None, None]
                acc[st : st + self.WINDOW] += sub_rep * w
                wsum[st : st + self.WINDOW] += w
            rep = acc / wsum.clamp_min(1e-8)

        if not torch.isfinite(rep).all():
            return torch.zeros((s_len, self.OUTPUT_DIM), device=dev), False

        upper = rep[:, list(MOTIONBERT_UPPER_BODY_SLICE)].mean(dim=1)  # [T, 512]
        if p_stride > 1:
            usable = (upper.shape[0] // p_stride) * p_stride
            upper = upper[:usable].reshape(-1, p_stride, self.OUTPUT_DIM).mean(dim=1)
        return upper.contiguous(), True


# ---------------------------------------------------------------------------
# Teacher feature FP64 stats, sharded FP16 cache, and control transforms
# ---------------------------------------------------------------------------


class TeacherFeatureStats:
    """Per-group FP64 mean/std statistics with std floor 1e-4 and active-channel mask."""

    def __init__(self, std_floor: float = 1e-4):
        self.std_floor = float(std_floor)
        self._count: dict[str, int] = {}
        self._sum: dict[str, np.ndarray] = {}
        self._sq_sum: dict[str, np.ndarray] = {}
        self.mean: dict[str, Tensor] = {}
        self.raw_std: dict[str, Tensor] = {}
        self.std: dict[str, Tensor] = {}
        self.active_mask: dict[str, Tensor] = {}

    def update(self, group: str, feats: Tensor) -> None:
        """Accumulate valid token vectors [S, D] in FP64."""
        arr = feats.detach().cpu().numpy().astype(np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return
        if group not in self._sum:
            d = arr.shape[1]
            self._count[group] = 0
            self._sum[group] = np.zeros(d, dtype=np.float64)
            self._sq_sum[group] = np.zeros(d, dtype=np.float64)
        self._count[group] += arr.shape[0]
        self._sum[group] += arr.sum(axis=0)
        self._sq_sum[group] += np.square(arr).sum(axis=0)

    def finalize(self) -> None:
        for group, n in self._count.items():
            if n <= 0:
                continue
            mu = self._sum[group] / n
            var = np.maximum(self._sq_sum[group] / n - np.square(mu), 0.0)
            raw_std = np.sqrt(var)
            floored = np.maximum(raw_std, self.std_floor)
            active = raw_std >= self.std_floor
            self.mean[group] = torch.from_numpy(mu.astype(np.float32))
            self.raw_std[group] = torch.from_numpy(raw_std.astype(np.float32))
            self.std[group] = torch.from_numpy(floored.astype(np.float32))
            self.active_mask[group] = torch.from_numpy(active)

    def standardize(self, group: str, feat: Tensor) -> Tensor:
        mu = self.mean[group].to(device=feat.device, dtype=torch.float32)
        sd = self.std[group].to(device=feat.device, dtype=torch.float32)
        return (feat.float() - mu) / sd

    def state_dict(self) -> dict[str, Any]:
        return {
            "std_floor": self.std_floor,
            "count": dict(self._count),
            "mean": {k: v.cpu() for k, v in self.mean.items()},
            "raw_std": {k: v.cpu() for k, v in self.raw_std.items()},
            "std": {k: v.cpu() for k, v in self.std.items()},
            "active_mask": {k: v.cpu() for k, v in self.active_mask.items()},
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> TeacherFeatureStats:
        obj = cls(std_floor=float(state["std_floor"]))
        obj._count = dict(state.get("count", {}))
        obj.mean = {k: v.float().clone() for k, v in state["mean"].items()}
        obj.raw_std = {k: v.float().clone() for k, v in state["raw_std"].items()}
        obj.std = {k: v.float().clone() for k, v in state["std"].items()}
        obj.active_mask = {k: v.bool().clone() for k, v in state["active_mask"].items()}
        return obj


def build_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a fixed-point-free permutation of range(n) for n >= 2 (or [0] if n == 1)."""
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    if n == 2:
        return np.array([1, 0], dtype=np.int64)
    for _ in range(128):
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm.astype(np.int64)
    # Guaranteed fallback: random cycle
    order = rng.permutation(n)
    perm = np.empty(n, dtype=np.int64)
    perm[order[:-1]] = order[1:]
    perm[order[-1]] = order[0]
    return perm


def resample_sequence(seq: Tensor, target_len: int) -> Tensor:
    """Resample [S_src, D] feature sequence along time to [target_len, D]."""
    if seq.shape[0] == target_len:
        return seq
    x = seq.float().transpose(0, 1).unsqueeze(0)  # [1, D, S_src]
    out = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
    return out[0].transpose(0, 1).contiguous()


def circular_shift_half(seq: Tensor) -> Tensor:
    """Circularly shift [S, D] feature sequence by S // 2 along time (phase control)."""
    shift = seq.shape[0] // 2
    if shift == 0:
        return seq
    return torch.roll(seq, shifts=shift, dims=0)


class ShardedTeacherCache:
    """Sharded FP16 teacher feature cache (512 clips/shard) with atomic writes, FP64 stats, and LRU RAM cache."""

    def __init__(self, cache_dir: str | Path, shard_size: int = 512, max_cached_shards: int = 32):
        self.cache_dir = Path(cache_dir)
        self.shard_size = int(shard_size)
        self.max_cached_shards = max(1, int(max_cached_shards))
        self.index: dict[tuple[str, str, str], tuple[int, int, bool]] = {}
        self.stats: TeacherFeatureStats | None = None
        self.metadata: dict[str, Any] = {}
        self._shard_lru: OrderedDict[int, list[dict[str, Tensor]]] = OrderedDict()

    def write_all(
        self,
        entries: Iterable[tuple[tuple[str, str, str], dict[str, Tensor], bool]],
        *,
        std_floor: float = 1e-4,
        metadata: dict[str, Any] | None = None,
    ) -> TeacherFeatureStats:
        """Compute FP64 stats BEFORE FP16 cast, then write shards and index atomically."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        stats = TeacherFeatureStats(std_floor=std_floor)
        index_rows: list[dict[str, Any]] = []

        shard_buf: list[dict[str, Tensor]] = []
        shard_id = 0

        def _flush(sid: int, buf: list[dict[str, Tensor]]) -> None:
            tmp = self.cache_dir / f"shard_{sid:04d}.pt.tmp"
            final = self.cache_dir / f"shard_{sid:04d}.pt"
            torch.save(buf, tmp)
            tmp.replace(final)

        for key, feats, valid in entries:
            fp16_feats: dict[str, Tensor] = {}
            for g, tensor in feats.items():
                t_f32 = tensor.detach().cpu().float()
                if not torch.isfinite(t_f32).all():
                    raise RuntimeError(f"Non-finite teacher feature {g} for clip {key}")
                if valid:
                    stats.update(g, t_f32)
                fp16_feats[g] = t_f32.half()
            offset = len(shard_buf)
            shard_buf.append(fp16_feats)
            index_rows.append(
                {
                    "key": list(key),
                    "shard": shard_id,
                    "offset": offset,
                    "valid": bool(valid),
                }
            )
            if len(shard_buf) >= self.shard_size:
                _flush(shard_id, shard_buf)
                shard_buf = []
                shard_id += 1

        if shard_buf:
            _flush(shard_id, shard_buf)

        stats.finalize()
        self.stats = stats

        stats_tmp = self.cache_dir / "stats.pt.tmp"
        torch.save(stats.state_dict(), stats_tmp)
        stats_tmp.replace(self.cache_dir / "stats.pt")

        meta = {
            "shard_size": self.shard_size,
            "num_clips": len(index_rows),
            **(metadata or {}),
        }
        self.metadata = meta
        idx_tmp = self.cache_dir / "index.json.tmp"
        idx_tmp.write_text(json.dumps({"metadata": meta, "entries": index_rows}))
        idx_tmp.replace(self.cache_dir / "index.json")

        self.index = {
            (r["key"][0], r["key"][1], r["key"][2]): (r["shard"], r["offset"], r["valid"])
            for r in index_rows
        }
        return stats

    def load(self) -> None:
        payload = json.loads((self.cache_dir / "index.json").read_text())
        self.metadata = payload["metadata"]
        self.index = {
            (r["key"][0], r["key"][1], r["key"][2]): (r["shard"], r["offset"], r["valid"])
            for r in payload["entries"]
        }
        stats_state = torch.load(
            self.cache_dir / "stats.pt", map_location="cpu", weights_only=True
        )
        self.stats = TeacherFeatureStats.from_state_dict(stats_state)

    def validate_training_config(self, cfg: dict[str, Any]) -> None:
        """A cached real teacher cannot stand in for a different or random arm."""
        control = cfg.get("control", "none")
        # Shuffle operates online on unmodified teacher features.
        expected = {"split": "train", "control": "none" if control == "shuffle" else control}
        if control == "random":
            expected["control_seed"] = cfg.get("control_seed", 17)
        for key in ("body_target", "hand_target", "coordination_target"):
            expected[key] = cfg.get(key)
        # The original A4 index predates tap metadata and used the default stride.
        actual = {"madis_tap": "s2", "unisign_pool": 2, **self.metadata}
        for key in ("madis_tap", "unisign_pool"):
            if key in cfg:
                expected[key] = cfg[key]
        for key, value in expected.items():
            if actual.get(key) != value:
                raise ValueError(f"Teacher cache {key}={actual.get(key)!r}, expected {value!r}")

    def get(self, key: tuple[str, str, str]) -> dict[str, Any] | None:
        loc = self.index.get(key)
        if loc is None:
            return None
        shard_id, offset, valid = loc
        shard = self._shard_lru.get(shard_id)
        if shard is None:
            shard = torch.load(
                self.cache_dir / f"shard_{shard_id:04d}.pt",
                map_location="cpu",
                weights_only=True,
            )
            self._shard_lru[shard_id] = shard
            if len(self._shard_lru) > self.max_cached_shards:
                self._shard_lru.popitem(last=False)
        else:
            self._shard_lru.move_to_end(shard_id)
        feats = {g: t.float() for g, t in shard[offset].items()}
        return {"features": feats, "valid": valid}

    def __len__(self) -> int:
        return len(self.index)


class TeacherBundle(nn.Module):
    """Unified interface routing body/lhand/rhand/coord targets to configured teachers & controls."""

    def __init__(
        self,
        *,
        madis: MaDiSTeacher | None = None,
        unisign: UniSignTeacher | None = None,
        motionbert: MotionBERTTeacher | None = None,
        thmr: nn.Module | None = None,
        fk: nn.Module | None = None,
        body_target: str | None = "madis",
        hand_target: str | None = "madis",
        coordination_target: str | None = "unisign",
        control: str = "none",
    ):
        super().__init__()
        self.madis = madis
        self.unisign = unisign
        self.motionbert = motionbert
        self.thmr = thmr
        self.fk = fk
        self.body_target = body_target
        self.hand_target = hand_target
        self.coordination_target = coordination_target
        self.control = control
        self.requires_grad_(False)
        self.eval()

    @property
    def target_dims(self) -> dict[str, int]:
        dims: dict[str, int] = {}
        if self.control == "swapped":
            # 04_codec.md §5 swapped-teacher control: hands <- Uni-Sign 256D, coord <- MaDiS 1536D
            if self.body_target is not None:
                dims["body"] = 512 if self.body_target in ("madis", "motionbert") else 256
            dims["lhand"] = 256
            dims["rhand"] = 256
            dims["coord"] = 1536
            return dims
        if self.body_target == "madis":
            dims["body"] = 512
        elif self.body_target == "motionbert":
            dims["body"] = 512
        elif self.body_target == "unisign":
            dims["body"] = 256
        if self.hand_target == "madis":
            dims["lhand"] = 512
            dims["rhand"] = 512
        elif self.hand_target == "unisign":
            dims["lhand"] = 256
            dims["rhand"] = 256
        if self.coordination_target == "unisign":
            dims["coord"] = 768
        elif self.coordination_target == "thmr":
            dims["coord"] = 256
        elif self.coordination_target == "madis":
            dims["coord"] = 1536
        return dims

    @torch.no_grad()
    def extract_clip(self, pose_norm: Tensor) -> tuple[dict[str, Tensor], bool]:
        """Extract all configured teacher features for a single exact-length clip [T, 133]."""
        need_madis = (
            self.control == "swapped"
            or "madis" in (self.body_target, self.hand_target, self.coordination_target)
        )
        need_unisign = (
            self.control == "swapped"
            or "unisign" in (self.body_target, self.hand_target, self.coordination_target)
        )
        need_mb = self.body_target == "motionbert"

        madis_f: dict[str, Tensor] = {}
        uni_f: dict[str, Tensor] = {}
        mb_f: Tensor | None = None
        valid = True

        if need_madis:
            if self.madis is None:
                raise RuntimeError("MaDiS teacher required by config but not initialized")
            madis_f = self.madis.extract_clip(pose_norm)

        if need_unisign or need_mb:
            if self.fk is None:
                raise RuntimeError("SMPL-X FK required for Uni-Sign/MotionBERT teacher")
            fk_fn = getattr(self.fk, "forward_sparse", self.fk)
            j, lh, rh = fk_fn(pose_norm, normalised=True, chunk=512)
            if need_unisign:
                if self.unisign is None:
                    raise RuntimeError("Uni-Sign teacher required by config but not initialized")
                uni_f, u_ok = self.unisign.extract_clip_from_fk(j, lh, rh)
                valid = valid and u_ok
            if need_mb:
                if self.motionbert is None:
                    raise RuntimeError("MotionBERT teacher required by config but not initialized")
                mb_f, mb_ok = self.motionbert.extract_clip_from_fk(j)
                valid = valid and mb_ok

        out: dict[str, Tensor] = {}
        if self.control == "swapped":
            if self.body_target == "madis":
                out["body"] = madis_f["body"]
            elif self.body_target == "motionbert" and mb_f is not None:
                out["body"] = mb_f
            elif self.body_target == "unisign":
                out["body"] = uni_f["body"]
            out["lhand"] = uni_f["lhand"]
            out["rhand"] = uni_f["rhand"]
            out["coord"] = torch.cat([madis_f["body"], madis_f["lhand"], madis_f["rhand"]], dim=-1)
        else:
            if self.body_target == "madis":
                out["body"] = madis_f["body"]
            elif self.body_target == "motionbert" and mb_f is not None:
                out["body"] = mb_f
            elif self.body_target == "unisign":
                out["body"] = uni_f["body"]

            if self.hand_target == "madis":
                out["lhand"] = madis_f["lhand"]
                out["rhand"] = madis_f["rhand"]
            elif self.hand_target == "unisign":
                out["lhand"] = uni_f["lhand"]
                out["rhand"] = uni_f["rhand"]

            if self.coordination_target == "unisign":
                out["coord"] = uni_f["coord"]
            elif self.coordination_target == "thmr":
                if self.thmr is None or self.fk is None:
                    raise RuntimeError("THMR requires its encoder and SMPL-X hand means")
                out["coord"] = self.thmr.extract_clip(pose_norm, self.fk)
            elif self.coordination_target == "madis":
                out["coord"] = torch.cat([madis_f["body"], madis_f["lhand"], madis_f["rhand"]], dim=-1)

        if self.control == "circular_shift":
            out = {k: circular_shift_half(v) for k, v in out.items()}

        return out, valid
