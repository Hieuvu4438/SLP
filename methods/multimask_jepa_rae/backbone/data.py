"""Native SOKE clips, split provenance and length-budgeted training batches."""

import hashlib
import math
import os
import pickle
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from slp.data.sign_smplx import SMPLX_KEYS, LazyPoses, feats133
from .pose import MANUAL, resample_features

LANGS = {"de_DGS": 0, "zh_CSL": 1, "en_ASL": 2}
CORPORA = {"phoenix": "de_DGS", "csl": "zh_CSL", "how2sign": "en_ASL"}


def text_fields(item):
    language = item.get("lang", CORPORA.get(item.get("src")))
    if language not in LANGS:
        raise ValueError(f"Expected an explicit SOKE sign language, received {language!r}")
    return str(item["text"]), LANGS[language]


@dataclass(frozen=True)
class Clip:
    item: dict
    path: Path
    fps: float
    length: int
    digest: str
    coverage: float

    @property
    def corpus(self):
        return self.item["src"]

    def manifest_row(self):
        text, language = text_fields(self.item)
        text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return dict(id=self.item["name"], corpus=self.corpus, path=str(self.path), fps=self.fps,
                    length=self.length, manual_sha256=self.digest, coverage=self.coverage,
                    text_sha256=text_sha, language=language)


def read_raw(path):
    with path.open("rb") as handle:
        packed = pickle.load(handle)
    expected = (3, 63, 45, 45, 3, 10, 10)
    shape = np.shape(packed[SMPLX_KEYS[0]])
    if len(shape) != 2 or any(np.shape(packed[key]) != (shape[0], width)
                              for key, width in zip(SMPLX_KEYS, expected, strict=True)):
        raise ValueError(f"Unexpected packed SOKE schema at {path}")
    raw = feats133(packed)
    if raw.ndim != 2 or raw.shape[-1] != 133:
        raise ValueError(f"Unexpected SOKE feature shape at {path}: {raw.shape}")
    return raw


def index_clips(splits, fps, source_fps, *, limit=None):
    clips = []
    for split in splits:
        if split.meta.get("split") not in {"train", "val"}:
            raise ValueError("Only train and validation splits are accepted for fitting")
        if not isinstance(split.targets, LazyPoses):
            raise TypeError("Use the native SOKE dataset, which exposes original pose files")
        paths = split.targets.files
        rates = [None] * len(paths) if split.targets.fps is None else split.targets.fps
        order = np.arange(len(paths))
        if limit is not None and len(order) > limit:
            order = np.linspace(0, len(order) - 1, limit, dtype=int)
        for i in order:
            item, path, rate = split.inputs[i], Path(paths[i]), rates[i]
            rate = float(source_fps[item["src"]] if rate is None else rate)
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError(f"Invalid source frame rate for {path}: {rate}")
            raw = read_raw(path)
            if not raw.size:
                continue
            manual = np.ascontiguousarray(raw[:, :120], dtype="<f4")
            observed = np.isfinite(manual).reshape(-1, len(MANUAL), 3).all(-1)
            # Compute coverage on the actual output grid used for training.
            locations = np.arange(int((len(raw) - 1) * fps / rate + 1e-8) + 1) * (rate / fps)
            nearest = locations.round()
            exact = np.abs(locations - nearest) < 1e-8
            lo = np.where(exact, nearest, np.floor(locations)).astype(int).clip(max=len(raw) - 1)
            hi = np.where(exact, lo, lo + 1).clip(max=len(raw) - 1)
            usable = observed[lo] & observed[hi]
            if usable.any():
                clips.append(Clip(item, path, rate, len(locations),
                                  hashlib.sha256(manual).hexdigest(), float(usable.mean())))
    if not clips:
        raise ValueError("No usable clips in the supplied splits")
    return clips


def check_disjoint(train, val):
    for key in (lambda c: (c.corpus, c.item["name"]), lambda c: c.digest):
        train_keys = {key(c) for c in train}
        overlaps = [c.item["name"] for c in val if key(c) in train_keys]
        if overlaps:
            raise ValueError(f"Train and validation clips overlap: {len(overlaps)}; {overlaps[:5]}")


@dataclass
class Batch:
    x: torch.Tensor
    available: torch.Tensor
    confidence: torch.Tensor
    valid: torch.Tensor
    items: list
    lengths: torch.Tensor

    def to(self, device):
        return Batch(self.x.to(device), self.available.to(device), self.confidence.to(device),
                     self.valid.to(device), self.items, self.lengths.to(device))


def collate(samples, patch):
    lengths = torch.tensor([len(x) for x, a, item in samples])
    size = math.ceil(int(lengths.max()) / patch) * patch
    valid = torch.arange(size) < lengths[:, None]
    x = torch.zeros(len(samples), size, len(MANUAL), 6)
    available = torch.zeros(x.shape[:-1], dtype=torch.bool)
    for i, (motion, observed, _) in enumerate(samples):
        x[i, :len(motion)] = motion
        available[i, :len(motion)] = observed
    return Batch(x, available, available.float(), valid, [s[2] for s in samples], lengths)


def load_clip(clip, hand_mean, fps, crop=None, rng=None, *, start=None, cache=None):
    key = (clip.path, clip.fps)
    if cache is not None and key in cache:
        x, a = cache[key]
    else:
        x, a = resample_features(torch.from_numpy(read_raw(clip.path)), hand_mean, clip.fps, fps)
        if cache is not None:
            cache[key] = (x, a)
    if crop is not None and len(x) > crop:
        start = int(rng.integers(len(x) - crop + 1)) if start is None else start
        x, a = x[start:start + crop], a[start:start + crop]
    return x, a, clip.item


class BatchSource:
    """Samples corpus then clip with replacement and buckets on prospective crop length."""

    def __init__(self, clips, hand_mean, options, *, crop_lengths=()):
        self.hand_mean = hand_mean
        self.options = options
        if os.environ.get("MULTIMASK_FAST_BATCH") == "1":
            self.options = options | {"microbatch": 16, "token_budget": 51200}
        self.crop_lengths = crop_lengths
        self.cache = {}
        corpora = defaultdict(list)
        for clip in clips:
            corpora[clip.corpus].append(clip)
        self.corpora = tuple(corpora.values())
        sizes = np.array([len(items) for items in self.corpora], dtype=float)
        self.probabilities = sizes ** options["corpus_power"]
        self.probabilities /= self.probabilities.sum()

    def capacity(self, length):
        per_clip = math.ceil(length / self.options["patch"]) * len(MANUAL)
        return max(1, min(self.options["microbatch"], self.options["token_budget"] // per_clip))

    def update_batches(self, rng, clips_per_update):
        """Draw each clip independently before bucketing to preserve the corpus prior."""
        buckets = defaultdict(list)
        for corpus in rng.choice(len(self.corpora), size=clips_per_update, p=self.probabilities):
            candidates = self.corpora[corpus]
            clip = candidates[int(rng.integers(len(candidates)))]
            crop = int(rng.choice(self.crop_lengths)) if self.crop_lengths else None
            length = min(clip.length, crop) if crop else clip.length
            bucket = (length - 1) // self.options["bucket_frames"]
            buckets[bucket].append((clip, crop))
        for bucket, assignments in buckets.items():
            size = self.capacity((bucket + 1) * self.options["bucket_frames"])
            for start in range(0, len(assignments), size):
                samples = [load_clip(c, self.hand_mean, self.options["fps"], crop, rng, cache=self.cache)
                           for c, crop in assignments[start:start + size]]
                yield collate(samples, self.options["patch"])

    def sequential(self, clips, crop=None):
        clips = sorted(clips, key=lambda c: min(c.length, crop) if crop else c.length)
        position = 0
        while position < len(clips):
            length = clips[position].length
            size = self.capacity(min(length, crop) if crop else length)
            # The longest clip determines attention size for the whole batch.
            while size > 1:
                longest = clips[min(position + size, len(clips)) - 1].length
                if size <= self.capacity(min(longest, crop) if crop else longest):
                    break
                size -= 1
            samples = [load_clip(c, self.hand_mean, self.options["fps"], crop,
                                 start=max(0, (c.length - crop) // 2) if crop else None,
                                 cache=self.cache)
                       for c in clips[position:position + size]]
            yield collate(samples, self.options["patch"])
            position += size
