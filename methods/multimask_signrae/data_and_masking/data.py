"""Signing data contract for Multi-Mask SignRAE (R0, R0N, R1, R2).

SOKE 133-D pose layout:
    upper body 0:30 (10 joints, SMPL-X 12..21)
    left hand  30:75 (15 joints, SMPL-X 25..39)
    right hand 75:120 (15 joints, SMPL-X 40..54)
    jaw        120:123 (1 joint, SMPL-X 22)
    expression 123:133 (10 coeffs)

Manual motion uses the first 40 rotation groups (120 axis-angle channels = 240 rot6d).
In neutral face policy (R0N/R1/R2), raw jaw and expression are fixed to 0.0 before
SOKE release normalization, velocity on face channels is zero, face groups are never
masked, and face channels are excluded from autoencoder loss.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

POSE_DIM = 133
MANUAL_DIM = 120
FACE_DIM = 13
N_MANUAL_GROUPS = 40
N_JOINTS = 41
JAW_GROUP = 40
EXPR_GROUP = 41
N_GROUPS = 42

LANGUAGES = ("de_DGS", "zh_CSL", "en_ASL")
SOURCES = {"phoenix": "de_DGS", "csl": "zh_CSL", "how2sign": "en_ASL"}
DEFAULT_FPS = {"phoenix": 25.0, "csl": 30.0, "how2sign": 24.0}

PART_SLICES = {
    "body": slice(0, 30),
    "lhand": slice(30, 75),
    "rhand": slice(75, 120),
    "face": slice(120, 133),
}
MANUAL_PART_SLICES = {
    "body": slice(0, 30),
    "lhand": slice(30, 75),
    "rhand": slice(75, 120),
}
MANUAL_PART_GROUPS = (slice(0, 10), slice(10, 25), slice(25, 40))

# Upper-body joints are SMPL-X 12..21 in this exact order.
BODY_JOINTS = (
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
# Hand joints are SMPL-X 25..39 (left) and 40..54 (right): 3 joints per finger.
FINGERS = ("index", "middle", "pinky", "ring", "thumb")

_BODY = {name: i for i, name in enumerate(BODY_JOINTS)}
LHAND_GROUPS = tuple(range(10, 25))
RHAND_GROUPS = tuple(range(25, 40))
MANUAL_GROUPS = tuple(range(N_MANUAL_GROUPS))

# Verified nested arm chains from BODY_JOINTS lookup (proximal -> distal).
ARM_CHAINS: tuple[tuple[int, ...], tuple[int, ...]] = (
    (_BODY["left_shoulder"], _BODY["left_elbow"], _BODY["left_wrist"]),
    (_BODY["right_shoulder"], _BODY["right_elbow"], _BODY["right_wrist"]),
)
FULL_ARM_CHAINS: tuple[tuple[int, ...], tuple[int, ...]] = (
    (_BODY["left_collar"], _BODY["left_shoulder"], _BODY["left_elbow"], _BODY["left_wrist"]),
    (_BODY["right_collar"], _BODY["right_shoulder"], _BODY["right_elbow"], _BODY["right_wrist"]),
)


def _joint_channels(k: int) -> list[int]:
    if k < N_JOINTS:
        return list(range(3 * k, 3 * k + 3))
    return list(range(123, 133))


GROUPS: tuple[tuple[int, ...], ...] = tuple(tuple(_joint_channels(k)) for k in range(N_GROUPS))


def _fingers(first: int) -> list[list[int]]:
    return [list(range(first + 3 * f, first + 3 * f + 3)) for f in range(len(FINGERS))]


def _singletons(groups) -> list[list[int]]:
    return [[g] for g in groups]


FINGER_CHAINS: tuple[tuple[int, ...], ...] = tuple(
    tuple(chain) for chain in (*_fingers(LHAND_GROUPS[0]), *_fingers(RHAND_GROUPS[0]))
)

# Legacy SignRAE 42-group partitions (R0 exact parity).
UNITS: dict[str, tuple[tuple[int, ...], ...]] = {
    "joint": tuple((g,) for g in range(N_GROUPS)),
    "chain": tuple(
        tuple(u)
        for u in (
            list(FULL_ARM_CHAINS[0]),
            list(FULL_ARM_CHAINS[1]),
            [_BODY["neck"], _BODY["head"], JAW_GROUP],
            [EXPR_GROUP],
            *_fingers(LHAND_GROUPS[0]),
            *_fingers(RHAND_GROUPS[0]),
        )
    ),
    "hand": tuple(
        tuple(u)
        for u in (
            list(LHAND_GROUPS),
            list(RHAND_GROUPS),
            *_singletons(range(10)),
            [JAW_GROUP],
            [EXPR_GROUP],
        )
    ),
}

# Manual-only 40-group partitions (R0N controlled manual bridge).
MANUAL_UNITS: dict[str, tuple[tuple[int, ...], ...]] = {
    "joint": tuple((g,) for g in range(N_MANUAL_GROUPS)),
    "chain": tuple(
        tuple(u)
        for u in (
            list(FULL_ARM_CHAINS[0]),
            list(FULL_ARM_CHAINS[1]),
            [_BODY["neck"], _BODY["head"]],
            *_fingers(LHAND_GROUPS[0]),
            *_fingers(RHAND_GROUPS[0]),
        )
    ),
    "hand": tuple(
        tuple(u)
        for u in (
            list(LHAND_GROUPS),
            list(RHAND_GROUPS),
            *_singletons(range(10)),
        )
    ),
}


def group_channel_matrix() -> Tensor:
    """[42, 266] boolean membership of pose + delta channels in masking groups."""
    member = torch.zeros(N_GROUPS, 2 * POSE_DIM, dtype=torch.bool)
    for g, idx in enumerate(GROUPS):
        member[g, list(idx)] = True
        member[g, [POSE_DIM + i for i in idx]] = True
    return member


def pose_group_channel_matrix() -> Tensor:
    """[42, 133] boolean membership of pose channels only in masking groups."""
    member = torch.zeros(N_GROUPS, POSE_DIM, dtype=torch.bool)
    for g, idx in enumerate(GROUPS):
        member[g, list(idx)] = True
    return member


def neutral_face_normalized(mean: np.ndarray | Tensor, std: np.ndarray | Tensor,
                            eps: float = 1e-10) -> np.ndarray:
    """Normalized 13-D face vector corresponding to exact raw jaw=0 and expr=0."""
    m = np.asarray(mean, dtype=np.float32)[MANUAL_DIM:]
    s = np.asarray(std, dtype=np.float32)[MANUAL_DIM:]
    return ((0.0 - m) / (s + eps)).astype(np.float32)


def neutralize_raw_poses(raw: np.ndarray) -> np.ndarray:
    """Set raw jaw (120:123) and expression (123:133) to exact physical 0.0."""
    out = np.array(raw, dtype=np.float32, copy=True)
    out[..., MANUAL_DIM:] = 0.0
    return out


def neutralize_normalized_poses(poses: Tensor, neutral_face: Tensor) -> Tensor:
    """Clamp normalized face channels to exact raw-zero neutral constants."""
    out = poses.clone()
    out[..., MANUAL_DIM:] = neutral_face.to(device=poses.device, dtype=poses.dtype)
    return out


def valid_frames(lengths: Tensor, size: int) -> Tensor:
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def with_velocity(poses: Tensor, lengths: Tensor) -> Tensor:
    """[B, T, 133] -> [B, T, 266]: poses and first differences (0 at frame 0 and padding)."""
    valid = valid_frames(lengths, poses.shape[1]).unsqueeze(-1)
    poses = poses * valid
    delta = torch.zeros_like(poses)
    delta[:, 1:] = poses[:, 1:] - poses[:, :-1]
    return torch.cat([poses, delta * valid], dim=-1)


def text_input(item: dict) -> tuple[str, int]:
    lang = item.get("lang") or SOURCES.get(item.get("src"))
    if lang not in LANGUAGES:
        raise ValueError(f"Unknown signing language {lang!r} for {item.get('name')!r}")
    text = item.get("text")
    if not isinstance(text, str):
        raise ValueError(f"{item.get('name')!r}: text must be a string")
    return text, LANGUAGES.index(lang)


def canonical_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stats_hash(stats_dir: str | Path) -> str:
    mean, std = load_stats(stats_dir)
    h = hashlib.sha256()
    h.update(np.asarray(mean, dtype=np.float32).tobytes())
    h.update(np.asarray(std, dtype=np.float32).tobytes())
    return h.hexdigest()


class ConcatSplit:
    """Read-only union of several splits for multi-dataset self-supervised pretraining."""

    def __init__(self, splits: list[Split]):
        if not splits:
            raise ValueError("ConcatSplit needs at least one split")
        self.splits = splits
        self.offsets = np.cumsum([0] + [len(s) for s in splits])
        self.inputs = _ConcatView(self, "inputs")
        self.targets = _ConcatView(self, "targets")

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def locate(self, i: int) -> tuple[Split, int]:
        if not 0 <= i < len(self):
            raise IndexError(i)
        s = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return self.splits[s], i - int(self.offsets[s])

    def frame_metadata(self, i: int) -> dict[str, Any]:
        split, j = self.locate(i)
        return split.frame_metadata(j)

    def raw_pose(self, i: int) -> tuple[np.ndarray, dict[str, Any]]:
        split, j = self.locate(i)
        return split.raw_pose(j)

    def corpus_sizes(self) -> list[int]:
        return [len(s) for s in self.splits]


class _ConcatView:
    def __init__(self, owner: ConcatSplit, attr: str):
        self.owner, self.attr = owner, attr

    def __len__(self) -> int:
        return len(self.owner)

    def __getitem__(self, i: int):
        split, j = self.owner.locate(i)
        return getattr(split, self.attr)[j]


class BalancedCorpusSampler(Sampler[int]):
    """Sample across union corpora with p_d proportional to N_d^alpha (default alpha=0.5)."""

    def __init__(self, concat_split: ConcatSplit, num_samples: int, seed: int,
                 alpha: float = 0.5):
        self.offsets = concat_split.offsets.tolist()
        self.sizes = concat_split.corpus_sizes()
        weights = np.array([max(1, n) ** alpha for n in self.sizes], dtype=np.float64)
        self.probs = weights / weights.sum()
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003)
        corpora = rng.choice(len(self.sizes), size=self.num_samples, p=self.probs)
        indices = [
            int(self.offsets[c] + rng.integers(0, self.sizes[c]))
            for c in corpora
        ]
        self.epoch += 1
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples


def subset_indices(count: int, limit: int | None) -> list[int]:
    if limit is not None and limit < count:
        return np.linspace(0, count - 1, limit, dtype=int).tolist()
    return list(range(count))


def stratified_cohort(split: Split | ConcatSplit, limit: int | None, seed: int,
                      tag: str = "cohort", n_bins: int = 8) -> list[int]:
    """Deterministic corpus + length stratified subset (fixed across all candidates)."""
    total = len(split)
    if limit is None or limit >= total:
        return list(range(total))
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")

    # Group indices by corpus so multi-corpus splits stay balanced.
    by_corpus: dict[str, list[int]] = {}
    for idx in range(total):
        item = split.inputs[idx]
        corpus = str(item.get("src", "default")) if isinstance(item, dict) else "default"
        by_corpus.setdefault(corpus, []).append(idx)

    corpora = sorted(by_corpus)
    base_quota = limit // len(corpora)
    rem = limit % len(corpora)
    selected: list[int] = []

    for c_idx, corpus in enumerate(corpora):
        pool = by_corpus[corpus]
        quota = min(len(pool), base_quota + (1 if c_idx < rem else 0))
        if quota >= len(pool):
            selected.extend(pool)
            continue
        # Sort by known num_frames / text length proxy + stable clip name so we don't have
        # to load every pose file just to form deterministic length strata.
        def _sort_key(i: int):
            item = split.inputs[i]
            if isinstance(item, dict):
                nf = item.get("num_frames")
                length_proxy = int(nf) if nf is not None else len(str(item.get("text", "")))
                name = str(item.get("name", i))
            else:
                length_proxy, name = 0, str(i)
            return (length_proxy, name)

        ordered = sorted(pool, key=_sort_key)
        bins = np.array_split(np.asarray(ordered, dtype=int), min(n_bins, max(1, quota)))
        digest = hashlib.sha256(f"{seed}|{tag}|{corpus}".encode()).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(digest, "little"))

        per_bin = quota // len(bins)
        extra = quota % len(bins)
        chosen: list[int] = []
        leftovers: list[int] = []
        for b_idx, b in enumerate(bins):
            k = min(len(b), per_bin + (1 if b_idx < extra else 0))
            perm = rng.permutation(b)
            chosen.extend(int(x) for x in perm[:k])
            leftovers.extend(int(x) for x in perm[k:])
        if len(chosen) < quota and leftovers:
            rng.shuffle(leftovers)
            chosen.extend(leftovers[: quota - len(chosen)])
        selected.extend(chosen)

    return sorted(selected)


def load_pose(split, index: int) -> np.ndarray:
    pose = np.asarray(split.targets[index], dtype=np.float32)
    if pose.ndim != 2 or pose.shape[1] != POSE_DIM or len(pose) == 0 or not np.isfinite(pose).all():
        item = split.inputs[index]
        name = item.get("name", index) if isinstance(item, dict) else index
        if pose.ndim != 2 or pose.shape[1] != POSE_DIM or len(pose) == 0:
            raise ValueError(f"{name}: expected non-empty [T,{POSE_DIM}] clip, got {pose.shape}")
        raise ValueError(f"{name}: non-finite poses")
    return pose


class PoseDataset(Dataset):
    """Clips for self-supervised / codec stages with full metadata propagation."""

    def __init__(self, split, limit: int | None = None, crop: tuple[int, int] | None = None,
                 indices: list[int] | None = None, motion_bank: dict | None = None,
                 seed: int = 0):
        self.split = split
        self.indices = list(indices) if indices is not None else subset_indices(len(split), limit)
        if not self.indices:
            raise ValueError("Empty split")
        if crop is not None and not 1 <= crop[0] <= crop[1]:
            raise ValueError(f"Invalid crop range {crop}")
        self.crop = crop
        self.motion_bank = motion_bank or {}
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = self.indices[i]
        pose = load_pose(self.split, idx)
        full_len = len(pose)
        crop_offset = 0
        if self.crop is not None:
            size = int(torch.randint(self.crop[0], self.crop[1] + 1, (1,)))
            if full_len > size:
                crop_offset = int(torch.randint(0, full_len - size + 1, (1,)))
                pose = pose[crop_offset : crop_offset + size]

        item = self.split.inputs[idx] if hasattr(self.split, "inputs") else {}
        sample_id = str(item.get("name", idx)) if isinstance(item, dict) else str(idx)
        corpus = str(item.get("src", "phoenix")) if isinstance(item, dict) else "phoenix"
        lang_str = item.get("lang") if isinstance(item, dict) else None
        lang = LANGUAGES.index(lang_str) if lang_str in LANGUAGES else 0

        if hasattr(self.split, "frame_metadata"):
            fmeta = self.split.frame_metadata(idx)
        else:
            fps = DEFAULT_FPS.get(corpus, 25.0)
            fmeta = {
                "sample_id": sample_id,
                "corpus": corpus,
                "source_fps": fps,
                "effective_fps": fps,
                "source_indices": np.arange(full_len, dtype=int),
                "raw_length": full_len,
                "is_resampled_by_crop": False,
            }

        src_indices = np.asarray(fmeta["source_indices"], dtype=int)
        if len(src_indices) >= crop_offset + len(pose):
            cropped_src = src_indices[crop_offset : crop_offset + len(pose)]
        else:
            cropped_src = np.arange(crop_offset, crop_offset + len(pose), dtype=int)

        clip_key = f"{corpus}/{sample_id}"
        clip_motion = self.motion_bank.get("clips", {}).get(clip_key)
        events = ()
        energy = None
        if clip_motion is not None:
            raw_events = clip_motion.get("events", ())
            events = tuple(
                int(e - crop_offset)
                for e in raw_events
                if crop_offset < e < crop_offset + len(pose)
            )
            full_energy = clip_motion.get("frame_energy")
            if full_energy is not None and len(full_energy) >= crop_offset + len(pose):
                energy = np.asarray(full_energy[crop_offset : crop_offset + len(pose)],
                                    dtype=np.float32)

        meta = {
            "sample_id": sample_id,
            "clip_key": clip_key,
            "corpus": corpus,
            "dataset_index": idx,
            "crop_offset": crop_offset,
            "full_length": full_len,
            "source_fps": float(fmeta["source_fps"]),
            "effective_fps": float(fmeta["effective_fps"]),
            "source_indices": cropped_src,
            "is_resampled_by_crop": bool(fmeta.get("is_resampled_by_crop", False)),
            "events": events,
            "energy": energy,
        }
        return (torch.from_numpy(np.ascontiguousarray(pose)), "", lang, meta)


class LatentDataset(Dataset):
    """Cached, standardized motion latents paired with text and language."""

    def __init__(self, latents: list[Tensor], items: list[dict]):
        if len(latents) != len(items) or not latents:
            raise ValueError("LatentDataset needs one latent per text item")
        self.latents = latents
        self.texts = [text_input(item) for item in items]
        self.items = items

    def __len__(self) -> int:
        return len(self.latents)

    def __getitem__(self, i: int):
        return self.latents[i].float(), *self.texts[i], self.items[i]


class Batch(NamedTuple):
    values: Tensor
    lengths: Tensor
    texts: list[str]
    languages: Tensor
    meta: list[dict[str, Any]] | None = None

    def to(self, device: torch.device) -> Batch:
        return Batch(
            self.values.to(device, non_blocking=True),
            self.lengths.to(device, non_blocking=True),
            self.texts,
            self.languages.to(device, non_blocking=True),
            self.meta,
        )


def collate_microbatches(items: list, microbatch: int) -> list[Batch]:
    """Sort each shuffled optimizer batch by length before splitting into microbatches."""
    from torch.nn.utils.rnn import pad_sequence

    items = sorted(items, key=lambda item: len(item[0]))
    out = []
    for start in range(0, len(items), microbatch):
        chunk = items[start : start + microbatch]
        has_meta = len(chunk[0]) >= 4
        if has_meta:
            values, texts, languages, metas = zip(*chunk)
            meta_list = list(metas)
        else:
            values, texts, languages = zip(*chunk)
            meta_list = None
        out.append(
            Batch(
                pad_sequence(values, batch_first=True),
                torch.tensor([len(v) for v in values], dtype=torch.long),
                list(texts),
                torch.tensor(languages, dtype=torch.long),
                meta_list,
            )
        )
    return out


SMPLX_KEYS = (
    "smplx_root_pose",
    "smplx_body_pose",
    "smplx_lhand_pose",
    "smplx_rhand_pose",
    "smplx_jaw_pose",
    "smplx_shape",
    "smplx_expr",
)


def feats133(poses: dict) -> np.ndarray:
    """Stacked SMPL-X params -> SOKE 133-D feature (drop root+lower body and shape)."""
    f = np.concatenate([np.asarray(poses[k]) for k in SMPLX_KEYS], 1)[:, 36:]
    return np.concatenate([f[:, :-20], f[:, -10:]], 1).astype(np.float32)


def madis_crop_indices(n: int, lo: int = 40, hi: int = 400, unit: int = 4) -> tuple[np.ndarray, bool]:
    """Return exact frame indices of SOKE/MaDiS benchmark crop and whether resampling occurred."""
    if n < lo:
        return np.linspace(0, n - 1, lo, dtype=int), True
    if n > hi:
        return np.linspace(0, n - 1, hi, dtype=int), True
    u = (n // unit) * unit
    s = (n - u) // 2
    return np.arange(s, s + u, dtype=int), False


def madis_crop(f: np.ndarray, lo: int = 40, hi: int = 400, unit: int = 4) -> np.ndarray:
    """SOKE/MaDiS benchmark crop: resample into [lo, hi], else center-crop to multiple of unit."""
    idx, _ = madis_crop_indices(len(f), lo=lo, hi=hi, unit=unit)
    return f[idx]


def load_stats(stats_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    out = []
    root = Path(stats_dir).expanduser()
    for n in ("mean", "std"):
        t = torch.load(root / f"{n}.pt", weights_only=True).float()
        if t.numel() == 179:
            t = t[36:]
            t = torch.cat([t[:-20], t[-10:]])
        out.append(t.numpy().astype(np.float32))
    return out[0], out[1]


# How2Sign clips whose SMPL-X fitting failed; SOKE drops them from every split.
SOKE_BAD_HOW2SIGN_IDS = frozenset(
    """
0DU7wWLK-QU_0-8-rgb_front 0ICZi26jdaQ_28-5-rgb_front 0vNfEYst_tQ_11-8-rgb_front 13X0vEMNm7M_8-5-rgb_front
14weIYQswlE_23-8-rgb_front 1B56XMJ-j1Q_13-8-rgb_front 1P0oKY4FNyI_0-8-rgb_front 1dpRaxOTfZs_0-8-rgb_front
1ei1kVTw23A_29-8-rgb_front 1spCnuBmWYk_0-8-rgb_front 2-vXO7MMLJc_0-5-rgb_front 21PbS6wnHtY_0-5-rgb_front
3tyfxL2wO-M_0-8-rgb_front BpYDl3AO4B8_0-1-rgb_front CH7AviIr0-0_14-8-rgb_front CJ8RyW9pzKU_6-8-rgb_front
D0T7ho08Q3o_25-2-rgb_front Db5SUQvNsHc_18-1-rgb_front Eh697LCFjTw_0-3-rgb_front F-p1IdedNbg_23-8-rgb_front
aUBQCNegrYc_13-1-rgb_front cvn7htBA8Xc_9-8-rgb_front czBrBQgZIuc_19-5-rgb_front dbSAB8F8GYc_11-9-rgb_front
doMosV-zfCI_7-2-rgb_front dvBdWGLzayI_10-8-rgb_front eBrlZcccILg_26-3-rgb_front 39FN42e41r0_17-1-rgb_front
a4Nxq0QV_WA_9-3-rgb_front fzrJBu2qsM8_11-8-rgb_front g3Cc_1-V31U_12-3-rgb_front""".split()
)


def fps24_indices(n: int, fps: float, rule: str = "soke") -> np.ndarray:
    """Subsample How2Sign to 24 fps with SOKE (floor) or MaDiS (linspace) frame selection."""
    count = int(24 * n / fps)
    if rule == "soke":
        ss = float(n) / count
        return np.array([int(np.floor(i * ss)) for i in range(count)], dtype=int)
    if rule == "madis":
        return np.linspace(0, n - 1, count, dtype=int)
    raise ValueError(f"Unknown fps24 rule {rule!r}; expected 'soke' or 'madis'")


class LazyPoses:
    """Lazy SOKE pose accessor supporting neutral face policy and exact source index tracking."""

    def __init__(self, files: list[Path], mean: np.ndarray, std: np.ndarray,
                 fps: list[float] | None = None, *, source: str = "phoenix",
                 default_fps: float = 25.0, face_policy: str = "neutral",
                 apply_madis_crop: bool = True, subsample_rule: str = "soke",
                 eps: float = 1e-10):
        if face_policy not in ("full", "neutral"):
            raise ValueError(f"Unsupported face_policy={face_policy!r}; expected 'full' or 'neutral'")
        self.files = files
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.fps = fps
        self.source = source
        self.default_fps = float(default_fps)
        self.face_policy = face_policy
        self.apply_madis_crop = bool(apply_madis_crop)
        self.subsample_rule = str(subsample_rule)
        self.eps = float(eps)
        self._meta_cache: dict[int, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self.files)

    def raw_with_meta(self, i: int) -> tuple[np.ndarray, dict[str, Any]]:
        """Load raw 133-D features (after How2Sign 24fps & optional madis_crop) plus cadence metadata."""
        with self.files[i].open("rb") as handle:
            raw = feats133(pickle.load(handle))
        raw_len = len(raw)
        source_fps = float(self.fps[i]) if self.fps is not None else self.default_fps
        indices = np.arange(raw_len, dtype=int)
        effective_fps = source_fps

        if self.fps is not None and source_fps > 24.0:
            sub = fps24_indices(raw_len, source_fps, rule=self.subsample_rule)
            raw = raw[sub]
            indices = indices[sub]
            effective_fps = source_fps * (len(sub) / max(1, raw_len))

        is_resampled = False
        if self.apply_madis_crop:
            crop_idx, is_resampled = madis_crop_indices(len(raw))
            raw = raw[crop_idx]
            indices = indices[crop_idx]

        meta = {
            "source_fps": source_fps,
            "effective_fps": float(effective_fps),
            "source_indices": indices,
            "raw_length": raw_len,
            "duration_seconds": float(raw_len / max(source_fps, 1e-6)),
            "is_resampled_by_crop": is_resampled,
        }
        self._meta_cache[i] = meta
        return raw, meta

    def frame_metadata(self, i: int) -> dict[str, Any]:
        if i not in self._meta_cache:
            _, meta = self.raw_with_meta(i)
            return meta
        return self._meta_cache[i]

    def __getitem__(self, i: int) -> np.ndarray:
        raw, _ = self.raw_with_meta(i)
        if self.face_policy == "neutral":
            raw = neutralize_raw_poses(raw)
        return ((raw - self.mean) / (self.std + self.eps)).astype(np.float32)


@dataclass
class Split:
    inputs: list[dict]
    targets: Any
    name: str = ""
    split_name: str = ""

    def __len__(self) -> int:
        return len(self.inputs)

    def frame_metadata(self, i: int) -> dict[str, Any]:
        item = self.inputs[i]
        base = {
            "sample_id": str(item.get("name", i)),
            "corpus": str(item.get("src", self.name or "phoenix")),
        }
        if isinstance(self.targets, LazyPoses):
            return {**base, **self.targets.frame_metadata(i)}
        pose = np.asarray(self.targets[i])
        fps = DEFAULT_FPS.get(base["corpus"], 25.0)
        return {
            **base,
            "source_fps": fps,
            "effective_fps": fps,
            "source_indices": np.arange(len(pose), dtype=int),
            "raw_length": len(pose),
            "duration_seconds": float(len(pose) / fps),
            "is_resampled_by_crop": False,
        }

    def raw_pose(self, i: int) -> tuple[np.ndarray, dict[str, Any]]:
        if isinstance(self.targets, LazyPoses):
            raw, meta = self.targets.raw_with_meta(i)
            item = self.inputs[i]
            return raw, {
                "sample_id": str(item.get("name", i)),
                "corpus": str(item.get("src", self.name or "phoenix")),
                **meta,
            }
        raise TypeError("raw_pose requires LazyPoses targets")

    def manifest_hash(self) -> str:
        keys = [str(item.get("name", i)) for i, item in enumerate(self.inputs)]
        return canonical_hash({"name": self.name, "split": self.split_name, "keys": keys})


def _phoenix(root: Path, split: str):
    tag = {"train": "train", "val": "dev", "test": "test"}[split]
    rows = []
    for a in pickle.load(gzip.open(root / f"phoenix14t.{tag}", "rb")):
        p = root / "poses_video_level" / f"{a['name']}.pkl"
        if not p.is_file():
            p = root / "poses_video_level" / tag / p.name
        if p.exists():
            rows.append(
                (
                    {
                        "name": a["name"],
                        "text": a["text"],
                        "src": "phoenix",
                        "lang": "de_DGS",
                        "num_frames": a.get("num_frames"),
                    },
                    p,
                    None,
                )
            )
    return rows


def _csl(root: Path, split: str):
    rows = []
    for a in pickle.load(gzip.open(root / f"csl_clean.{split}", "rb")):
        p = root / "poses_video_level" / f"{a['name']}.pkl"
        if p.exists():
            rows.append(
                (
                    {
                        "name": a["name"],
                        "text": a["text"],
                        "src": "csl",
                        "lang": "zh_CSL",
                        "num_frames": a.get("num_frames"),
                    },
                    p,
                    None,
                )
            )
    return rows


def _how2sign(root: Path, split: str, *, max_duration: float | None = None):
    rows = []
    fn = root / split / "re_aligned" / f"how2sign_realigned_{split}_preprocessed_fps.csv"
    with open(fn, newline="", encoding="utf-8") as h:
        for r in csv.DictReader(h):
            name = r["SENTENCE_NAME"]
            if max_duration is not None:
                dur = float(r["END_REALIGNED"]) - float(r["START_REALIGNED"])
                if dur >= float(max_duration):
                    continue
            p = root / "poses_video_level" / split / "poses" / f"{name}.pkl"
            if p.exists() and name not in SOKE_BAD_HOW2SIGN_IDS:
                rows.append(
                    (
                        {
                            "name": name,
                            "text": r["SENTENCE"],
                            "src": "how2sign",
                            "lang": "en_ASL",
                            "fps": float(r["fps"]),
                        },
                        p,
                        float(r["fps"]),
                    )
                )
    return rows


LOADERS = {"phoenix": _phoenix, "csl": _csl, "how2sign": _how2sign}


def load_split(dataset: dict, split: str, stats_dir: str | Path, *,
               face_policy: str = "neutral", apply_madis_crop: bool = True,
               fps_overrides: dict[str, float] | None = None,
               h2s_max_duration: float | None = None,
               subsample_rule: str = "soke",
               eps: float = 1e-10) -> Split:
    """Read one official split and lazily normalize its packed SOKE poses."""
    root = Path(dataset["root"]).expanduser()
    source = dataset["source"]
    if source == "how2sign":
        if h2s_max_duration is not None:
            max_dur = h2s_max_duration
        elif "max_duration" in dataset:
            max_dur = dataset["max_duration"]
        else:
            max_dur = 30.0  # Upstream SOKE DURATION < 30s default
        rows = _how2sign(root, split, max_duration=max_dur)
    else:
        rows = LOADERS[source](root, split)
    if not rows:
        raise FileNotFoundError(f"No packed {source} poses for {split} under {root}")
    mean, std = load_stats(stats_dir)
    fps = [row[2] for row in rows] if source == "how2sign" else None
    default_fps = float((fps_overrides or {}).get(source, DEFAULT_FPS[source]))
    return Split(
        inputs=[row[0] for row in rows],
        targets=LazyPoses(
            [row[1] for row in rows],
            mean,
            std,
            fps=fps,
            source=source,
            default_fps=default_fps,
            face_policy=face_policy,
            apply_madis_crop=apply_madis_crop,
            subsample_rule=subsample_rule,
            eps=eps,
        ),
        name=source,
        split_name=split,
    )
