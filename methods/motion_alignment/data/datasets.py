"""Multilingual union dataset, length-bucketed source sampler, and variable-length collation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import yaml
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from slp.data.base import Split
from slp.data.sign_smplx import load_sign_smplx_split
from slp.paths import CONFIGS_DIR

from .pose import POSE_DIM, make_length_mask

LANGUAGES: tuple[str, ...] = ("de_DE", "zh_CN", "en_XX")

_LANG_ALIAS: dict[str, int] = {
    "de_de": 0,
    "de_dgs": 0,
    "phoenix": 0,
    "phoenix_smplx": 0,
    "zh_cn": 1,
    "zh_csl": 1,
    "csl": 1,
    "csl_smplx": 1,
    "en_xx": 2,
    "en_asl": 2,
    "how2sign": 2,
    "how2sign_smplx": 2,
    "how2sign_smplx_soke": 2,
}


def lang_to_id(lang: str | None = None, src: str | None = None) -> int:
    """Map dataset language / source tag to canonical index in {0: de_DE, 1: zh_CN, 2: en_XX}."""
    for candidate in (lang, src):
        if candidate is None:
            continue
        key = str(candidate).strip().lower()
        if key in _LANG_ALIAS:
            return _LANG_ALIAS[key]
    raise ValueError(f"Unknown language/source: lang={lang!r}, src={src!r}")


@dataclass(frozen=True)
class ClipRecord:
    """Unique metadata for one clip. Unique key is (source, split, name)."""

    key: tuple[str, str, str]
    clip_id: str
    text: str
    source: str
    split: str
    name: str
    lang_id: int
    length: int
    split_idx: int
    item_idx: int


@dataclass
class MotionBatch:
    """Padded variable-length batch of SOKE 133-D motion clips and metadata."""

    poses: Tensor                           # [B, T, 133] float32
    mask: Tensor                            # [B, T] bool
    lengths: Tensor                         # [B] int64
    lang_ids: Tensor                        # [B] int64
    texts: list[str]
    keys: list[tuple[str, str, str]]
    clip_ids: list[str]
    sources: list[str]
    teacher_features: dict[str, Tensor] = field(default_factory=dict)  # group -> [B, S, D_g]
    teacher_valid: Tensor | None = None     # [B] bool

    def to(self, device: torch.device | str, non_blocking: bool = False) -> MotionBatch:
        return MotionBatch(
            poses=self.poses.to(device, non_blocking=non_blocking),
            mask=self.mask.to(device, non_blocking=non_blocking),
            lengths=self.lengths.to(device, non_blocking=non_blocking),
            lang_ids=self.lang_ids.to(device, non_blocking=non_blocking),
            texts=self.texts,
            keys=self.keys,
            clip_ids=self.clip_ids,
            sources=self.sources,
            teacher_features={
                k: v.to(device, non_blocking=non_blocking)
                for k, v in self.teacher_features.items()
            },
            teacher_valid=(
                None
                if self.teacher_valid is None
                else self.teacher_valid.to(device, non_blocking=non_blocking)
            ),
        )


class MotionClipDataset(Dataset):
    """Dataset over one or multiple official Splits with unique (source, split, name) keys.

    Does not cache full pose arrays in RAM unless targets are already in memory.
    """

    def __init__(
        self,
        splits: Sequence[Split],
        *,
        limit_per_split: int | None = None,
        teacher_cache: Any = None,
        precompute_lengths: bool = True,
        preload_poses: bool = False,
    ):
        if not splits:
            raise ValueError("splits must be non-empty")
        self.splits: list[Split] = list(splits)
        self.teacher_cache = teacher_cache
        self.records: list[ClipRecord] = []
        self.indices_by_source: dict[str, list[int]] = defaultdict(list)
        self._pose_ram: list[Tensor] | None = [] if preload_poses else None
        seen_keys: set[tuple[str, str, str]] = set()

        for split_idx, sp in enumerate(self.splits):
            meta_src = str(sp.meta.get("source", "unknown"))
            meta_split = str(sp.meta.get("split", "unknown"))
            n = len(sp.inputs)
            if limit_per_split is not None:
                n = min(n, int(limit_per_split))
            for item_idx in range(n):
                inp = sp.inputs[item_idx]
                src = str(inp.get("src", meta_src))
                name = str(inp.get("name", f"item_{item_idx}"))
                key = (src, meta_split, name)
                if key in seen_keys:
                    raise ValueError(f"Duplicate clip key detected: {key}")
                seen_keys.add(key)
                lid = lang_to_id(inp.get("lang"), src)
                if preload_poses and sp.targets is not None:
                    arr = np.asarray(sp.targets[item_idx], dtype=np.float32)
                    length = int(arr.shape[0])
                    assert self._pose_ram is not None
                    self._pose_ram.append(torch.from_numpy(np.ascontiguousarray(arr)))
                elif precompute_lengths and sp.targets is not None:
                    length = int(len(sp.targets[item_idx]))
                else:
                    length = 0
                rec_idx = len(self.records)
                self.records.append(
                    ClipRecord(
                        key=key,
                        clip_id=f"{src}:{meta_split}:{name}",
                        text=str(inp.get("text", "")),
                        source=src,
                        split=meta_split,
                        name=name,
                        lang_id=lid,
                        length=length,
                        split_idx=split_idx,
                        item_idx=item_idx,
                    )
                )
                self.indices_by_source[src].append(rec_idx)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        if self._pose_ram is not None:
            pose_t = self._pose_ram[idx]
        else:
            sp = self.splits[rec.split_idx]
            pose_arr = np.asarray(sp.targets[rec.item_idx], dtype=np.float32)
            if pose_arr.ndim != 2 or pose_arr.shape[1] != POSE_DIM:
                raise ValueError(
                    f"Clip {rec.clip_id} expected [T, {POSE_DIM}], got {tuple(pose_arr.shape)}"
                )
            pose_t = torch.from_numpy(np.ascontiguousarray(pose_arr))
        item: dict[str, Any] = {
            "pose": pose_t,
            "length": int(pose_t.shape[0]),
            "lang_id": rec.lang_id,
            "text": rec.text,
            "key": rec.key,
            "clip_id": rec.clip_id,
            "source": rec.source,
        }
        if self.teacher_cache is not None:
            feat_entry = self.teacher_cache.get(rec.key)
            if feat_entry is not None:
                item["teacher_features"] = feat_entry["features"]
                item["teacher_valid"] = bool(feat_entry.get("valid", True))
        return item


class UnionBucketBatchSampler(Sampler[list[int]]):
    """Multi-corpus source-balanced + length-bucketed batch sampler (03_data_benchmark.md §1).

    1. Source probabilities: p_d = N_d^alpha / sum_j N_j^alpha (default alpha=0.5).
    2. Uniform clip selection within each chosen source.
    3. Pre-generate epoch clip indices, assign to ceiling buckets (default
       [64, 96, 128, 192, 256, 320, 400]), shuffle inside each bucket, group into
       batches of ``batch_size`` without dropping rare tail buckets, and shuffle batch order.
    4. Tracks total frames seen per source across epochs.
    """

    def __init__(
        self,
        dataset: MotionClipDataset,
        batch_size: int,
        *,
        sampler_exponent: float = 0.5,
        bucket_ends: Sequence[int] = (64, 96, 128, 192, 256, 320, 400),
        epoch_size: int | None = None,
        seed: int = 0,
    ):
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not dataset.records:
            raise ValueError("dataset must be non-empty")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.sampler_exponent = float(sampler_exponent)
        self.bucket_ends = tuple(sorted(int(b) for b in bucket_ends))
        self.epoch_size = int(epoch_size) if epoch_size is not None else len(dataset)
        self.seed = int(seed)
        self.epoch = 0

        self.sources = sorted(dataset.indices_by_source.keys())
        counts = np.array([len(dataset.indices_by_source[s]) for s in self.sources], dtype=np.float64)
        weights = np.power(counts, self.sampler_exponent)
        self.source_probs = weights / weights.sum()
        self.frames_seen_per_source: dict[str, int] = {s: 0 for s in self.sources}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _bucket_id(self, length: int) -> int:
        for i, ceiling in enumerate(self.bucket_ends):
            if length <= ceiling:
                return i
        return len(self.bucket_ends)

    def build_batches(self, epoch: int) -> list[list[int]]:
        rng = np.random.default_rng(self.seed + epoch * 1000003)
        if len(self.sources) == 1 and self.epoch_size == len(self.dataset):
            sampled = rng.permutation(len(self.dataset)).tolist()
        else:
            src_choices = rng.choice(len(self.sources), size=self.epoch_size, p=self.source_probs)
            sampled = []
            for src_idx in src_choices:
                src_name = self.sources[int(src_idx)]
                pool = self.dataset.indices_by_source[src_name]
                pick = pool[int(rng.integers(0, len(pool)))]
                sampled.append(pick)

        buckets: dict[int, list[int]] = defaultdict(list)
        for idx in sampled:
            rec = self.dataset.records[idx]
            buckets[self._bucket_id(rec.length)].append(idx)

        batches: list[list[int]] = []
        for b_id in sorted(buckets.keys()):
            items = buckets[b_id]
            rng.shuffle(items)
            for start in range(0, len(items), self.batch_size):
                batches.append(items[start : start + self.batch_size])

        order = rng.permutation(len(batches))
        return [batches[int(i)] for i in order]

    def __iter__(self) -> Iterator[list[int]]:
        batches = self.build_batches(self.epoch)
        self.epoch += 1
        for batch in batches:
            for idx in batch:
                rec = self.dataset.records[idx]
                self.frames_seen_per_source[rec.source] += rec.length
            yield batch

    def __len__(self) -> int:
        # Upper-bound estimate (exact batch count depends slightly on per-bucket remainders).
        return max(1, (self.epoch_size + self.batch_size - 1) // self.batch_size)


def collate_motion_clips(
    items: Sequence[dict[str, Any]],
    *,
    multiple: int = 4,
) -> MotionBatch:
    """Collate variable-length motion clips with zero-padding to a multiple of ``multiple``."""
    if not items:
        raise ValueError("Cannot collate an empty batch")
    lengths = torch.tensor([int(it["length"]) for it in items], dtype=torch.long)
    max_t = int(lengths.max().item())
    if multiple > 1:
        max_t = ((max_t + multiple - 1) // multiple) * multiple
    bsz = len(items)
    poses = torch.zeros((bsz, max_t, POSE_DIM), dtype=torch.float32)
    for i, it in enumerate(items):
        p = it["pose"]
        t = p.shape[0]
        poses[i, :t] = p
    mask = make_length_mask(lengths, max_len=max_t)
    lang_ids = torch.tensor([int(it["lang_id"]) for it in items], dtype=torch.long)

    teacher_features: dict[str, Tensor] = {}
    teacher_valid: Tensor | None = None
    if all("teacher_features" in it for it in items):
        group_names = sorted(items[0]["teacher_features"].keys())
        for g in group_names:
            first = items[0]["teacher_features"][g]
            max_s = max(int(it["teacher_features"][g].shape[0]) for it in items)
            # Infer stride from first item to match padded frame length max_t
            t0 = int(items[0]["length"])
            s0 = int(first.shape[0])
            if s0 > 0 and t0 % s0 == 0:
                stride = t0 // s0
                max_s = max(max_s, max_t // stride)
            dim = int(first.shape[-1])
            buf = torch.zeros((bsz, max_s, dim), dtype=torch.float32)
            for i, it in enumerate(items):
                feat = it["teacher_features"][g].float()
                buf[i, : feat.shape[0]] = feat
            teacher_features[g] = buf
        teacher_valid = torch.tensor(
            [bool(it.get("teacher_valid", True)) for it in items], dtype=torch.bool
        )

    return MotionBatch(
        poses=poses,
        mask=mask,
        lengths=lengths,
        lang_ids=lang_ids,
        texts=[str(it["text"]) for it in items],
        keys=[it["key"] for it in items],
        clip_ids=[str(it["clip_id"]) for it in items],
        sources=[str(it["source"]) for it in items],
        teacher_features=teacher_features,
        teacher_valid=teacher_valid,
    )


def load_union_splits(
    data_names: Sequence[str] = ("phoenix_smplx", "csl_smplx", "how2sign_smplx_soke"),
    split: str = "train",
    *,
    configs_dir: Path | None = None,
) -> list[Split]:
    """Load official splits for all configured datasets without opening other splits."""
    root = CONFIGS_DIR / "data" if configs_dir is None else Path(configs_dir)
    splits: list[Split] = []
    for name in data_names:
        cfg_path = root / f"{name}.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing dataset config: {cfg_path}")
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        splits.append(load_sign_smplx_split(cfg, split))
    return splits
