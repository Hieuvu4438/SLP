"""Signing data for SignRAE: joint groups, masking units, datasets and batches.

The repository's 133-D SMPL-X layout  is

    upper body 0:30 | left hand 30:75 | right hand 75:120 | jaw 120:123 | expression 123:133

Each of the 41 rotated joints owns three axis-angle channels, and the expression coefficients
form one more group, so there are 42 masking groups. MoRAE masks whole joint trajectories
(every channel of a joint in every frame); here a "unit" can also be a kinematic chain or a hand.
"""

from __future__ import annotations

import csv
import gzip
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset



POSE_DIM = 133
LANGUAGES = ("de_DGS", "zh_CSL", "en_ASL")
SOURCES = {"phoenix": "de_DGS", "csl": "zh_CSL", "how2sign": "en_ASL"}
PART_SLICES = {"body": slice(0, 30), "lhand": slice(30, 75), "rhand": slice(75, 120),
               "face": slice(120, 133)}

# Upper-body joints are SMPL-X 12..21 in this order.
BODY_JOINTS = ("neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
               "left_elbow", "right_elbow", "left_wrist", "right_wrist")
# Hand joints are SMPL-X 25..39 (left) and 40..54 (right): three joints per finger in this order.
FINGERS = ("index", "middle", "pinky", "ring", "thumb")
N_JOINTS = 41
JAW_GROUP = 40
EXPR_GROUP = 41
N_GROUPS = 42


def _joint_channels(k: int) -> list[int]:
    if k < N_JOINTS:
        return list(range(3 * k, 3 * k + 3))  # body 0..9, lhand 10..24, rhand 25..39, jaw 40
    return list(range(123, 133))


GROUPS: tuple[tuple[int, ...], ...] = tuple(tuple(_joint_channels(k)) for k in range(N_GROUPS))
LHAND_GROUPS = tuple(range(10, 25))
RHAND_GROUPS = tuple(range(25, 40))


def _fingers(first: int) -> list[list[int]]:
    return [list(range(first + 3 * f, first + 3 * f + 3)) for f in range(len(FINGERS))]


def _singletons(groups) -> list[list[int]]:
    return [[g] for g in groups]


_BODY = {name: i for i, name in enumerate(BODY_JOINTS)}
UNITS: dict[str, tuple[tuple[int, ...], ...]] = {
    "joint": tuple((g,) for g in range(N_GROUPS)),
    "chain": tuple(tuple(u) for u in (
        [_BODY["left_collar"], _BODY["left_shoulder"], _BODY["left_elbow"], _BODY["left_wrist"]],
        [_BODY["right_collar"], _BODY["right_shoulder"], _BODY["right_elbow"], _BODY["right_wrist"]],
        [_BODY["neck"], _BODY["head"], JAW_GROUP],
        [EXPR_GROUP],
        *_fingers(LHAND_GROUPS[0]), *_fingers(RHAND_GROUPS[0]),
    )),
    "hand": tuple(tuple(u) for u in (
        list(LHAND_GROUPS), list(RHAND_GROUPS),
        *_singletons(range(10)), [JAW_GROUP], [EXPR_GROUP],
    )),
}


def group_channel_matrix() -> Tensor:
    """[G, C] membership of input channels in masking groups (C = 133, or 266 with velocities)."""
    member = torch.zeros(N_GROUPS, 2 * POSE_DIM, dtype=torch.bool)
    for g, idx in enumerate(GROUPS):
        member[g, list(idx)] = True
        member[g, [POSE_DIM + i for i in idx]] = True
    return member


def sample_group_mask(batch: int, ratio: float, unit_probs: dict[str, float],
                      generator: torch.Generator | None = None) -> Tensor:
    """Boolean [batch, 42] mask. Per sample: choose a granularity, then mask random units of it
    until at least round(ratio * 42) groups are hidden. Every granularity partitions the groups,
    so a mask never hides part of a joint."""
    names = [n for n, p in unit_probs.items() if p > 0]
    if not names or any(n not in UNITS for n in names):
        raise ValueError(f"unit_probs must use units from {sorted(UNITS)}")
    probs = torch.tensor([float(unit_probs[n]) for n in names])
    target = max(1, min(N_GROUPS - 1, round(ratio * N_GROUPS)))
    mask = torch.zeros(batch, N_GROUPS, dtype=torch.bool)
    choice = torch.multinomial(probs / probs.sum(), batch, replacement=True, generator=generator)
    for b in range(batch):
        units = UNITS[names[int(choice[b])]]
        for u in torch.randperm(len(units), generator=generator).tolist():
            mask[b, list(units[u])] = True
            if int(mask[b].sum()) >= target:
                break
        if bool(mask[b].all()):  # never hide the whole body; keep one random unit visible
            keep = units[int(torch.randint(len(units), (1,), generator=generator))]
            mask[b, list(keep)] = False
    return mask


BODY_ARMS = ((4, 6, 8), (5, 7, 9))  # (shoulder, elbow, wrist) group ids of the left / right arm
JCW_FAMILIES = ("J", "C_h", "W")


def _span(length: int, generator: torch.Generator | None) -> int:
    """Hidden time span: a .20-.50 fraction of the clip (at least one frame, never all)."""
    fraction = .20 + .30 * float(torch.rand((), generator=generator))
    return int(min(length - 1, max(1, round(length * fraction))))


def sample_jcw_mask(lengths: Tensor, size: int, generator: torch.Generator | None = None
                    ) -> Tensor:
    """Boolean [batch, size, 42] hidden-group mask: J, C_h and W with probability 1/3 each.

    The 07/08 masking-study definitions, rebuilt on this package's joint groups (jaw and
    expression are never masked): J hides whole trajectories of 8-12 body/hand joints for the
    whole clip (2-3 body joints, the rest split over the hands); C_h hides all 15 finger
    rotations of one hand over a .20-.50 clip fraction with visible context before and after;
    W hides the wrist, elbow+wrist or shoulder+elbow+wrist of one arm over a .20-.50 fraction.
    """
    def draw(high: int) -> int:
        return int(torch.randint(high, (1,), generator=generator))

    mask = torch.zeros(len(lengths), size, N_GROUPS, dtype=torch.bool)
    for b, length in enumerate(int(n) for n in lengths):
        family = JCW_FAMILIES[draw(3)]
        if family == "J" or length < 3:
            count = 8 + draw(5)
            body = 2 + (count >= 11)
            left = (count - body) // 2
            counts = [body, left, count - body - left]
            if draw(2):
                counts[1], counts[2] = counts[2], counts[1]
            for groups, k in zip((range(10), LHAND_GROUPS, RHAND_GROUPS), counts, strict=True):
                picked = torch.randperm(len(groups), generator=generator)[:k].tolist()
                mask[b, :length, [list(groups)[i] for i in picked]] = True
            continue
        side = draw(2)
        span = _span(length, generator)
        if family == "C_h":
            joints = list((LHAND_GROUPS, RHAND_GROUPS)[side])
            start = 1 + draw(length - span - 1) if length - span >= 2 else draw(length - span + 1)
        else:
            joints = list(BODY_ARMS[side][-(1 + draw(3)):])
            start = draw(length - span + 1)
        mask[b, start:start + span, joints] = True
    return mask


def valid_frames(lengths: Tensor, size: int) -> Tensor:
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def with_velocity(poses: Tensor, lengths: Tensor) -> Tensor:
    """[B,T,133] -> [B,T,266]: poses and first differences (0 at frame 0 and on padding)."""
    valid = valid_frames(lengths, poses.shape[1]).unsqueeze(-1)
    poses = poses * valid
    delta = torch.zeros_like(poses)
    delta[:, 1:] = poses[:, 1:] - poses[:, :-1]
    # A valid frame t >= 1 always has a valid predecessor; the first padded frame would see
    # 0 - x[len-1], which the valid mask removes.
    return torch.cat([poses, delta * valid], dim=-1)


def text_input(item: dict) -> tuple[str, int]:
    lang = item.get("lang") or SOURCES.get(item.get("src"))
    if lang not in LANGUAGES:
        raise ValueError(f"Unknown signing language {lang!r} for {item.get('name')!r}")
    text = item.get("text")
    if not isinstance(text, str):
        raise ValueError(f"{item.get('name')!r}: text must be a string")
    return text, LANGUAGES.index(lang)


class ConcatSplit:
    """Read-only union of several splits (multi-dataset self-supervised pretraining)."""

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


class _ConcatView:
    def __init__(self, owner: ConcatSplit, attr: str):
        self.owner, self.attr = owner, attr

    def __len__(self) -> int:
        return len(self.owner)

    def __getitem__(self, i: int):
        split, j = self.owner.locate(i)
        return getattr(split, self.attr)[j]


def subset_indices(count: int, limit: int | None) -> list[int]:
    if limit is not None and limit < count:
        return np.linspace(0, count - 1, limit, dtype=int).tolist()
    return list(range(count))


def load_pose(split, index: int) -> np.ndarray:
    pose = np.asarray(split.targets[index], dtype=np.float32)
    if pose.ndim != 2 or pose.shape[1] != POSE_DIM or len(pose) == 0 or not np.isfinite(pose).all():
        item = split.inputs[index]
        name = item.get("name", index) if isinstance(item, dict) else index
    if pose.ndim != 2 or pose.shape[1] != POSE_DIM or len(pose) == 0:
        raise ValueError(f"{name}: expected a non-empty [T,{POSE_DIM}] clip, got {pose.shape}")
    if not np.isfinite(pose).all():
        raise ValueError(f"{name}: non-finite poses")
    return pose


class PoseDataset(Dataset):
    """Clips for the self-supervised stages (no text). ``crop=(lo, hi)`` takes a random window
    of U[lo, hi] frames (clips shorter than the drawn length are used whole)."""

    def __init__(self, split, limit: int | None = None, crop: tuple[int, int] | None = None):
        self.split = split
        self.indices = subset_indices(len(split), limit)
        if not self.indices:
            raise ValueError("Empty split")
        if crop is not None and not 1 <= crop[0] <= crop[1]:
            raise ValueError(f"Invalid crop range {crop}")
        self.crop = crop

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        pose = load_pose(self.split, self.indices[i])
        if self.crop is not None:
            size = int(torch.randint(self.crop[0], self.crop[1] + 1, (1,)))
            if len(pose) > size:
                start = int(torch.randint(0, len(pose) - size + 1, (1,)))
                pose = pose[start:start + size]
        return (torch.from_numpy(np.ascontiguousarray(pose)), "", 0)


class LatentDataset(Dataset):
    """Cached, standardized motion latents paired with text and language."""

    def __init__(self, latents: list[Tensor], items: list[dict]):
        if len(latents) != len(items) or not latents:
            raise ValueError("LatentDataset needs one latent per text item")
        self.latents = latents
        self.texts = [text_input(item) for item in items]

    def __len__(self) -> int:
        return len(self.latents)

    def __getitem__(self, i: int):
        return self.latents[i].float(), *self.texts[i]


class Batch(NamedTuple):
    values: Tensor
    lengths: Tensor
    texts: list[str]
    languages: Tensor

    def to(self, device: torch.device) -> Batch:
        return Batch(self.values.to(device, non_blocking=True),
                     self.lengths.to(device, non_blocking=True), self.texts,
                     self.languages.to(device, non_blocking=True))


def collate_microbatches(items: list, microbatch: int) -> list[Batch]:
    """Sort each shuffled optimizer batch by length before splitting into microbatches."""
    from torch.nn.utils.rnn import pad_sequence

    items = sorted(items, key=lambda item: len(item[0]))
    out = []
    for start in range(0, len(items), microbatch):
        values, texts, languages = zip(*items[start:start + microbatch])
        out.append(Batch(pad_sequence(values, batch_first=True),
                         torch.tensor([len(v) for v in values]), list(texts),
                         torch.tensor(languages)))
    return out


@dataclass
class Split:
    inputs: list[dict]
    targets: LazyPoses

    def __len__(self):
        return len(self.inputs)


SMPLX_KEYS = ("smplx_root_pose", "smplx_body_pose", "smplx_lhand_pose",
              "smplx_rhand_pose", "smplx_jaw_pose", "smplx_shape", "smplx_expr")


def feats133(poses: dict) -> np.ndarray:
    """Stacked SMPL-X params -> SOKE 133-D feature (drop root+lower body and shape)."""
    f = np.concatenate([np.asarray(poses[k]) for k in SMPLX_KEYS], 1)[:, 36:]
    return np.concatenate([f[:, :-20], f[:, -10:]], 1).astype(np.float32)


def madis_crop(f: np.ndarray, lo: int = 40, hi: int = 400, unit: int = 4) -> np.ndarray:
    """MaDiS evaluation crop: resample into [lo, hi] frames, else centre-crop to a multiple of unit."""
    n = len(f)
    if n < lo:
        return f[np.linspace(0, n - 1, lo, dtype=int)]
    if n > hi:
        return f[np.linspace(0, n - 1, hi, dtype=int)]
    u = (n // unit) * unit
    s = (n - u) // 2
    return f[s:s + u]


def load_stats(stats_dir: str) -> tuple[np.ndarray, np.ndarray]:
    out = []
    for n in ("mean", "std"):
        t = torch.load(Path(stats_dir).expanduser() / f"{n}.pt", weights_only=True)[36:]
        out.append(torch.cat([t[:-20], t[-10:]]).float().numpy())
    return out[0], out[1]


# How2Sign clips whose SMPL-X fitting failed; SOKE drops them from every split
# (third_party/SOKE/mGPT/data/humanml/dataset_t2m_token.py, ``bad_how2sign_ids``).
SOKE_BAD_HOW2SIGN_IDS = frozenset("""
0DU7wWLK-QU_0-8-rgb_front 0ICZi26jdaQ_28-5-rgb_front 0vNfEYst_tQ_11-8-rgb_front 13X0vEMNm7M_8-5-rgb_front
14weIYQswlE_23-8-rgb_front 1B56XMJ-j1Q_13-8-rgb_front 1P0oKY4FNyI_0-8-rgb_front 1dpRaxOTfZs_0-8-rgb_front
1ei1kVTw23A_29-8-rgb_front 1spCnuBmWYk_0-8-rgb_front 2-vXO7MMLJc_0-5-rgb_front 21PbS6wnHtY_0-5-rgb_front
3tyfxL2wO-M_0-8-rgb_front BpYDl3AO4B8_0-1-rgb_front CH7AviIr0-0_14-8-rgb_front CJ8RyW9pzKU_6-8-rgb_front
D0T7ho08Q3o_25-2-rgb_front Db5SUQvNsHc_18-1-rgb_front Eh697LCFjTw_0-3-rgb_front F-p1IdedNbg_23-8-rgb_front
aUBQCNegrYc_13-1-rgb_front cvn7htBA8Xc_9-8-rgb_front czBrBQgZIuc_19-5-rgb_front dbSAB8F8GYc_11-9-rgb_front
doMosV-zfCI_7-2-rgb_front dvBdWGLzayI_10-8-rgb_front eBrlZcccILg_26-3-rgb_front 39FN42e41r0_17-1-rgb_front
a4Nxq0QV_WA_9-3-rgb_front fzrJBu2qsM8_11-8-rgb_front g3Cc_1-V31U_12-3-rgb_front""".split())


def fps24_indices(n: int, fps: float) -> np.ndarray:
    """Subsample How2Sign to 24 fps with SOKE's frame selection rule."""
    count = int(24 * n / fps)
    ss = float(n) / count
    return np.array([int(np.floor(i * ss)) for i in range(count)], dtype=int)


class LazyPoses:
    """Sequence of pose arrays loaded on access (How2Sign does not fit in RAM comfortably)."""

    def __init__(self, files, mean, std, fps=None):
        self.files, self.mean, self.std, self.fps = files, mean, std, fps

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with self.files[i].open("rb") as handle:
            f = feats133(pickle.load(handle))
        if self.fps is not None and self.fps[i] > 24:  # How2Sign: subsample to 24 fps
            f = f[fps24_indices(len(f), self.fps[i])]
        f = (f - self.mean) / self.std
        return madis_crop(f)


def _phoenix(root, split):
    tag = {"train": "train", "val": "dev", "test": "test"}[split]
    rows = []
    for a in pickle.load(gzip.open(root / f"phoenix14t.{tag}", "rb")):
        p = root / "poses_video_level" / f"{a['name']}.pkl"
        if not p.is_file():
            p = root / "poses_video_level" / tag / p.name
        if p.exists():
            rows.append(({"name": a["name"], "text": a["text"], "src": "phoenix", "lang": "de_DGS"}, p, None))
    return rows


def _csl(root, split):
    rows = []
    for a in pickle.load(gzip.open(root / f"csl_clean.{split}", "rb")):
        p = root / "poses_video_level" / f"{a['name']}.pkl"
        if p.exists():
            rows.append(({"name": a["name"], "text": a["text"], "src": "csl", "lang": "zh_CSL"}, p, None))
    return rows


def _how2sign(root, split):
    rows = []
    fn = root / split / "re_aligned" / f"how2sign_realigned_{split}_preprocessed_fps.csv"
    with open(fn, newline="") as h:
        for r in csv.DictReader(h):
            name = r["SENTENCE_NAME"]
            p = root / "poses_video_level" / split / "poses" / f"{name}.pkl"
            if p.exists() and name not in SOKE_BAD_HOW2SIGN_IDS:
                rows.append(({"name": name, "text": r["SENTENCE"], "src": "how2sign", "lang": "en_ASL"},
                             p, float(r["fps"])))
    return rows


LOADERS = {"phoenix": _phoenix, "csl": _csl, "how2sign": _how2sign}


def load_split(dataset: dict, split: str, stats_dir: str | Path) -> Split:
    """Read one official split and lazily normalize its packed SOKE poses."""
    root = Path(dataset["root"]).expanduser()
    source = dataset["source"]
    rows = LOADERS[source](root, split)
    if not rows:
        raise FileNotFoundError(f"No packed {source} poses for {split} under {root}")
    mean, std = load_stats(stats_dir)
    fps = [row[2] for row in rows] if source == "how2sign" else None
    return Split([row[0] for row in rows],
                 LazyPoses([row[1] for row in rows], mean, std, fps=fps))
