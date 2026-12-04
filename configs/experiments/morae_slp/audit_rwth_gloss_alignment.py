"""Compare pose-only lexical windows with the released RWTH RGB forced alignment."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from configs.experiments.morae_slp.probe_shared_clock import FRAMES
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split, madis_crop


def alignments(path, split):
    with tarfile.open(path) as archive:
        map_file = next(k for k in archive.getnames() if k.endswith("stream-0.gloss-output.map"))
        labels = {}
        for line in archive.extractfile(map_file):
            word, number = line.decode().strip().split(";")
            if number.isdecimal():
                labels[int(number)] = word
        data_file = next(k for k in archive.getnames() if k.endswith(f".{split}.framealignment"))
        rows = defaultdict(list)
        for line in archive.extractfile(data_file):
            file, code = line.decode().split()
            parts = file.split("/")
            frame = int(Path(parts[-1]).stem.removeprefix("images"))
            rows["/".join(parts[-3:-1])].append((frame, int(code.split(",")[0])))
    return labels, rows


def gloss_segments(frames, labels):
    spans = []
    low, previous = 0, None
    for i, (_, state) in enumerate(frames):
        if previous is not None and (labels[state] != labels[previous] or state < previous):
            spans.append((labels[previous], low, i))
            low = i
        previous = state
    if previous is not None:
        spans.append((labels[previous], low, len(frames)))
    return [(label, lo, hi) for label, lo, hi in spans
            if label != "garbage" and not label.startswith("__")]


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--archive", type=Path, required=True)
    arg.add_argument("--masks", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    a = arg.parse_args()
    train = load_sign_smplx_split(load_yaml("configs/data/phoenix_smplx.yaml"), "train")
    saved = json.loads(a.masks.read_text())
    if saved["train_ids"] != [r["name"] for r in train.inputs]:
        raise ValueError("Cached pose alignments use a different clip manifest")
    labels, frames = alignments(a.archive, "train")
    counts = defaultdict(int)
    values = defaultdict(list)
    for key, item in saved["pairs"].items():
        for i, side in zip(map(int, key.split("|")), ("left_mass", "right_mass"), strict=True):
            r = train.inputs[i]
            counts["requested_clips"] += 1
            if r["name"] not in frames:
                continue
            counts["joined_by_clip_id"] += 1
            with train.targets.files[i].open("rb") as f:
                length = len(pickle.load(f)["smplx_root_pose"])
            frame_list = sorted(frames[r["name"]])
            if any(k != expected for expected, (k, _) in enumerate(frame_list, 1)):
                continue
            if len(frame_list) == length:
                counts["identical_frame_count"] += 1
            pose_files = sorted((a.raw_root / r["name"]).glob("images*.pkl"))
            pose_frames = np.array([int(p.stem.removeprefix("images")) - 1 for p in pose_files])
            if len(pose_frames) != length or not len(pose_frames):
                continue
            if pose_frames.min() < 0 or pose_frames.max() >= len(frame_list):
                continue
            counts["mapped_source_frame_ids"] += 1
            spans = gloss_segments(frame_list, labels)
            transcript = r["gloss"].split()
            if [x[0] for x in spans] != transcript:
                continue
            counts["exact_gloss_sequence"] += 1
            idx = item["index"]
            _, lo, hi = spans[idx]
            crop = madis_crop(pose_frames)
            grid = np.interp(np.linspace(0, len(crop) - 1, FRAMES),
                             np.arange(len(crop)), crop)
            inside = (grid >= lo - .5) & (grid < hi - .5)
            if not inside.any():
                continue
            weights = np.asarray(item[side])
            ordinal = np.zeros(FRAMES)
            start = idx * FRAMES // len(transcript)
            end = (idx + 1) * FRAMES // len(transcript)
            ordinal[start:end] = 1 / (end - start)
            distance = abs(grid @ weights - (lo + hi - 1) / 2)
            ordinary_distance = abs(grid @ ordinal - (lo + hi - 1) / 2)
            aligned = float(weights[inside].sum())
            uniform = float(ordinal[inside].sum())
            shifted = float(np.roll(weights, FRAMES // 3)[inside].sum())
            values[key].append([aligned, uniform, shifted, aligned - uniform,
                                distance, ordinary_distance, distance - ordinary_distance])
    result = {"split": "train", "counts": counts,
              "valid_windows": sum(map(len, values.values())), "valid_pairs": len(values),
              "archive_sha256": hashlib.sha256(a.archive.read_bytes()).hexdigest(),
              "columns": ["pose_mass_inside_rgb_span", "ordinal_mass_inside_rgb_span",
                          "shifted_mass_inside_rgb_span", "pose_minus_ordinal_mass",
                          "pose_center_error_raw_frames", "ordinal_center_error_raw_frames",
                          "pose_minus_ordinal_center_error"]}
    if values:
        counts_by_pair = np.array([len(rows) for rows in values.values()])
        sums = np.stack([np.sum(rows, axis=0) for rows in values.values()])
        draws = np.random.default_rng(619).integers(len(values), size=(5000, len(values)))
        draws = sums[draws].sum(axis=1) / counts_by_pair[draws].sum(axis=1)[:, None]
        result["statistics"] = {
            "mean": (sums.sum(axis=0) / counts_by_pair.sum()).tolist(),
            "ci95": np.percentile(draws, [2.5, 97.5], axis=0).tolist(),
        }
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
