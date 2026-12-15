"""Native frame indices and isolated train/dev data for the controlled study."""

import csv
import gzip
import hashlib
import math
import pickle
import subprocess
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from slp import geometry as so3
from slp.data.sign_smplx import SOKE_BAD_HOW2SIGN_IDS, fps24_indices, load_sign_smplx_split, madis_crop
from slp.paths import PROJECT_ROOT

from ..data import collate, read_raw
from ..pose import MANUAL
from ..soke_eval import SOKE_ROOT, annotation_path, load_release_file, read_annotations, sha256
from .masks import rng_for

PIN = "5cbc55d84b5a7cbf05a9cf020c468052e8d94d00"
LOADER = Path("mGPT/data/humanml/load_data.py")
CROP = {"lo": 40, "hi": 400, "unit": 4}
NAMES = dict(phoenix="Phoenix_2014T", csl="CSL-Daily", how2sign="How2Sign")

SPLIT_SIZES = {"phoenix": (7092, 519, 642), "csl": (18399, 1077, 1176),
               "how2sign": (30684, 1717, 2308)}
SPLITS = ("train", "val", "test")


def released_annotations(root, corpus, split):
    """Return the SOKE cohort in annotation order and the exact source annotation path."""
    size = SPLIT_SIZES[corpus][SPLITS.index(split)]
    if corpus == "phoenix":
        annotation = annotation_path(root, split)
        rows = read_annotations(root, split)
    elif corpus == "csl":
        annotation = root / f"csl_clean.{split}"
        with gzip.open(annotation, "rb") as stream:
            rows = pickle.load(stream)
    else:
        annotation = root / split / "re_aligned" / f"how2sign_realigned_{split}_preprocessed_fps.csv"
        with annotation.open(newline="") as stream:
            rows = [{"name": r["SENTENCE_NAME"], "text": r["SENTENCE"]} for r in csv.DictReader(stream)
                    if r["SENTENCE_NAME"] not in SOKE_BAD_HOW2SIGN_IDS
                    and float(r["END_REALIGNED"]) - float(r["START_REALIGNED"]) < 30]
    if len(rows) != size or len({r["name"] for r in rows}) != size:
        raise ValueError(f"Expected {size} unique SOKE release IDs for {corpus}/{split}")
    return rows, annotation


@dataclass(frozen=True)
class Clip:
    item: dict
    path: Path
    n_raw: int
    source_fps: float
    indices: np.ndarray
    digest: str
    split: str

    @property
    def key(self):
        return self.item["src"] + "/" + self.item["name"]

    @property
    def nominal_fps(self):
        return min(24, self.source_fps) if self.item["src"] == "how2sign" else self.source_fps

    @cached_property
    def paired_indices(self):
        return madis_crop(self.indices, **CROP)

    def manifest(self):
        return {"id": self.item["name"], "key": self.key, "path": str(self.path.resolve()),
                "split": self.split, "source_frames": self.n_raw, "source_fps": self.source_fps,
                "effective_fps_nominal": self.nominal_fps,
                "duration_seconds": (int(self.indices[-1]) - int(self.indices[0])) / self.source_fps,
                "source_indices": self.indices.tolist(), "benchmark_indices": self.paired_indices.tolist(),
                "pose_sha256": self.digest,
                "text_sha256": hashlib.sha256(self.item["text"].encode()).hexdigest()}


def release_identity(root=SOKE_ROOT):
    files = (LOADER, Path("mGPT/data/humanml/dataset_t2m.py"), Path("configs/soke.yaml"),
             Path("mGPT/metrics/dtw.py"), Path("mGPT/metrics/sacrebleu.py"),
             Path("mGPT/metrics/t2m.py"), Path("mGPT/utils/human_models.py"),
             Path("deps/stats/mean.pt"), Path("deps/stats/std.pt"),
             Path("deps/smpl_models/smplx/SMPLX_NEUTRAL.npz"))
    git = ["git", "-C", str(root)]
    current = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if current != PIN:
        raise ValueError(f"Expected SOKE {PIN}, found {current}")
    changed = subprocess.check_output([*git, "diff", "HEAD", "--name-only", "--",
                                       *map(str, files)], text=True)
    if changed.strip():
        raise ValueError(f"Modified SOKE source files: {changed}")
    return {"revision": current, "assets": {str(p): sha256(root / p) for p in files}}


def index_splits(corpora, packed, stats, csl_fps, *, splits=("train", "val")):
    """Index upstream packed native frames, retaining SOKE selection exactly for How2Sign."""
    if not corpora or len(set(corpora)) != len(corpora) or not set(corpora) <= set(NAMES):
        raise ValueError("Choose distinct SOKE corpora")
    if "csl" in corpora and (csl_fps is None or not math.isfinite(csl_fps) or csl_fps <= 0):
        raise ValueError("Provide verified CSL-Daily source FPS from release metadata")
    result, exclusions = {}, {}
    for split in splits:
        result[split], exclusions[split] = [], []
        for corpus in corpora:
            root = packed / NAMES[corpus]
            cfg = {"data": {"root": root, "stats": str(stats), "source": corpus, "protocol": "soke"}}
            dataset = load_sign_smplx_split(cfg, split)
            rates = dataset.targets.fps
            annotations, _ = released_annotations(root, corpus, split)
            by_id = {item["name"]: (item, path, None if rates is None else rates[i])
                     for i, (item, path) in enumerate(zip(dataset.inputs, dataset.targets.files, strict=True))}
            required = {row["name"] for row in annotations}
            missing = required.difference(by_id)
            if missing:
                raise ValueError(f"Missing {corpus}/{split} release poses: {sorted(missing)[:10]}")
            exclusions[split].extend(f"{corpus}/{name}" for name in sorted(set(by_id) - required))
            for annotation in annotations:
                item, path, rate = by_id[annotation["name"]]
                if annotation["text"] != item["text"]:
                    raise ValueError(f"Annotation and loader caption differ for {item['name']}")
                raw = read_raw(path)
                fps = 25.0 if corpus == "phoenix" else csl_fps if corpus == "csl" else rate
                if not math.isfinite(fps) or fps <= 0 or len(raw) < 4:
                    raise ValueError(f"Invalid cadence or too few frames for {path}")
                indices = (fps24_indices(len(raw), fps, "soke")
                           if corpus == "how2sign" and fps > 24 else np.arange(len(raw)))
                if len(indices) < 4:
                    raise ValueError(f"Upstream would discard {item['name']} (fewer than four frames)")
                observed = np.isfinite(raw[indices, :120]).reshape(-1, 40, 3).all(-1)
                if observed.sum() < 3 or not np.isfinite(raw[madis_crop(indices), :]).all():
                    raise ValueError(f"Invalid benchmark reference for {item['name']}")
                result[split].append(Clip(item, Path(path), len(raw), fps, indices,
                                          hashlib.sha256(raw.tobytes()).hexdigest(), split))
    seen = set()
    for rows in result.values():
        for c in rows:
            if c.key in seen:
                raise ValueError(f"Duplicated SOKE clip across study splits: {c.key}")
            seen.add(c.key)
    if "val" in result and "train" in result:
        digests = {c.digest for c in result["train"]}
        if any(c.digest in digests for c in result["val"]):
            raise ValueError("Duplicate pose content across train and dev")
    return result, exclusions


def upstream_parity(clips, soke_root, raw_root):
    """Verify native packed fixtures against the pinned SOKE loaders byte-for-value."""
    mod = load_release_file(soke_root / LOADER)
    count = 0
    phoenix_cache = {}
    h2s_root = raw_root.parent / "How2Sign" if raw_root.name == "Phoenix_2014T" else raw_root / "How2Sign"
    for clip in clips:
        src = clip.item["src"]
        if src == "phoenix":
            if clip.split not in phoenix_cache:
                if not annotation_path(raw_root, clip.split).is_file():
                    raise FileNotFoundError(f"Missing source annotations for {clip.split}")
                phoenix_cache[clip.split] = {r["name"]: r for r in read_annotations(raw_root, clip.split)}
            raw, caption, name, _ = mod.load_phoenix_sample(phoenix_cache[clip.split][clip.item["name"]], raw_root)
            if (name != clip.item["name"] or caption != clip.item["text"] or raw is None
                    or not np.array_equal(raw.astype(np.float32), read_raw(clip.path))):
                raise ValueError(f"Native packed PHOENIX frames differ from SOKE: {clip.key}")
            count += 1
        elif src == "how2sign":
            pose_dir = h2s_root / clip.split / "poses" / clip.item["name"]
            if not pose_dir.is_dir():
                continue
            ann = {"name": clip.item["name"], "text": clip.item["text"],
                   "fps": clip.source_fps, "split": clip.split}
            raw, caption, name, _ = mod.load_h2s_sample(ann, str(h2s_root))
            packed = read_raw(clip.path)[clip.indices]
            if (name != clip.item["name"] or caption != clip.item["text"] or raw is None
                    or not np.array_equal(raw.astype(np.float32), packed)):
                raise ValueError(f"Native packed How2Sign frames differ from SOKE: {clip.key}")
            count += 1
    return count


def cohort(clips, n, seed, label, *, paired=False):
    """Stratify per corpus by duration and rank IDs within each length stratum."""
    by_corpus = defaultdict(list)
    for clip in clips:
        by_corpus[clip.item["src"]].append(clip)
    picked = []
    for name, rows in sorted(by_corpus.items()):
        rows = sorted(rows, key=lambda c: (len(c.paired_indices if paired else c.indices),
                                           c.key))
        if n is None or len(rows) <= n:
            picked.extend(rows)
            continue
        for i, group in enumerate(np.array_split(np.asarray(rows, object), min(8, n))):
            count = n // min(8, n) + int(i < n % min(8, n))
            ranked = sorted(group, key=lambda c: hashlib.sha256(
                repr((seed, label, name, c.key)).encode()).digest())
            picked.extend(ranked[:count])
    return picked


class Source:
    """Native or post-benchmark training views with per-draw deterministic temporal crops."""

    def __init__(self, clips, hand_mean, options, *, paired=False, crops=(), cache=None):
        self.hand_mean = hand_mean.cpu()
        self.options = options
        self.paired = paired
        self.crops = tuple(crops)
        self.cache = OrderedDict() if cache is None else cache
        self.groups = defaultdict(list)
        for c in clips:
            self.groups[c.item["src"]].append(c)
        self.lookup = {clip.key: clip for clip in clips}
        self.names = sorted(self.groups)
        if not self.names:
            raise ValueError("Empty clip cohort")
        sizes = np.asarray([len(self.groups[n]) for n in self.names], dtype=float)
        self.p = sizes ** options["corpus_power"]
        self.p /= self.p.sum()

    def raw(self, c):
        if c.key not in self.cache:
            raw = read_raw(c.path)
            if hashlib.sha256(raw.tobytes()).hexdigest() != c.digest:
                raise ValueError(f"Packed pose changed during study: {c.key}")
            manual = torch.from_numpy(raw[:, :120].copy()).reshape(-1, len(MANUAL), 3)
            available = manual.isfinite().all(-1)
            axis = torch.where(available[..., None], manual + self.hand_mean, 0)
            rotations = so3.matrix_to_6d(so3.quat_to_matrix(so3.aa_to_quat(axis)))
            self.cache[c.key] = rotations.masked_fill(~available[..., None], 0), available, raw
            if self.options.get("pose_cache_clips") and len(self.cache) > self.options["pose_cache_clips"]:
                self.cache.popitem(last=False)
        self.cache.move_to_end(c.key)
        return self.cache[c.key]

    def indices(self, clip):
        return clip.paired_indices if self.paired else clip.indices

    def item(self, c, draw, crop, offset):
        indices = self.indices(c)
        indices = indices[offset:offset + crop] if crop else indices
        return c.item | {"v2_key": c.key, "draw": draw, "crop_offset": offset,
                         "nominal_fps": c.nominal_fps, "source_fps": c.source_fps,
                         "indices": indices}

    def sample(self, c, draw, *, crop=None, offset=0):
        item = self.item(c, draw, crop, offset)
        x, a, _ = self.raw(c)
        index = torch.from_numpy(item["indices"])
        return x[index], a[index], item

    def batches(self, assignments, *, metadata_only=False):
        buckets = defaultdict(list)
        hp = self.options
        for clip, draw, crop, offset in assignments:
            length = min(crop or math.inf, len(self.indices(clip)))
            bucket = (length - 1) // hp["bucket_frames"]
            buckets[bucket].append((clip, draw, crop, offset))
        for bucket, entries in buckets.items():
            length = min((bucket + 1) * hp["bucket_frames"], max(
                min(crop or math.inf, len(self.indices(clip))) for clip, _, crop, _ in entries))
            tokens = math.ceil(length / hp["patch"]) * len(MANUAL)
            size = max(1, min(hp["microbatch"], hp["token_budget"] // tokens))
            for i in range(0, len(entries), size):
                selected = entries[i:i + size]
                if metadata_only:
                    rows = [self.item(c, d, k, o) for c, d, k, o in selected]
                    yield SimpleNamespace(items=rows, lengths=torch.tensor([len(a["indices"]) for a in rows]))
                else:
                    yield collate([self.sample(c, d, crop=k, offset=o) for c, d, k, o in selected],
                                  hp["patch"])

    def update(self, seed, step, count, *, metadata_only=False):
        rng = rng_for(seed, step, "data")
        draws = []
        for i, name in enumerate(rng.choice(self.names, size=count, p=self.p)):
            choices = self.groups[name]
            clip = choices[rng.integers(len(choices))]
            crop = int(rng.choice(self.crops)) if self.crops else None
            offset = int(rng.integers(1 + max(0, len(self.indices(clip)) - crop))) if crop else 0
            draws.append((clip, (step, i), crop, offset))
        return self.batches(draws, metadata_only=metadata_only)

    def sequential(self, clips, *, center_crop=False, metadata_only=False):
        crop = max(self.crops) if center_crop and self.crops else None
        return self.batches(((c, "dev", crop, max(0, (len(self.indices(c)) - crop) // 2)
                             if crop else 0) for c in clips), metadata_only=metadata_only)


DEFAULT_PACKED = PROJECT_ROOT / "data/processed/madis"
