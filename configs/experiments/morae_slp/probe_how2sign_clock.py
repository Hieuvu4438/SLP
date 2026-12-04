"""Replicate the arm-only timing check on independent How2Sign recordings."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import yaml

from configs.experiments.morae_slp.probe_shared_clock import (
    PARTS,
    PHASE,
    fit_clock,
    gain,
    interval,
    part_losses,
    read_poses,
    sample,
)
from slp.data.sign_smplx import load_sign_smplx_split


def group_key(row: dict) -> tuple[str, str]:
    return (row["SENTENCE_ID"], " ".join(row["SENTENCE"].casefold().split()))


def metadata(root: Path, split: str) -> dict:
    path = root / split / "re_aligned" / f"how2sign_realigned_{split}_preprocessed_fps.csv"
    with path.open(newline="") as handle:
        return {row["SENTENCE_NAME"]: row for row in csv.DictReader(handle)}


def held_out_recordings(cfg: dict):
    root = Path(cfg["data"]["root"])
    val = load_sign_smplx_split(cfg, "val")
    train_sources = {row["VIDEO_ID"] for row in metadata(root, "train").values()}
    dev_rows = metadata(root, "val")
    groups, recordings = defaultdict(list), defaultdict(list)
    rows = {}
    for i, clip in enumerate(val.inputs):
        row = dev_rows[clip["name"]]
        if row["VIDEO_ID"] in train_sources or len(group_key(row)[1].split()) < 5:
            continue
        duration = float(row["END_REALIGNED"]) - float(row["START_REALIGNED"])
        if not 0 < duration < 30:
            continue
        rows[i] = row
        groups[group_key(row)].append(i)
        recordings[row["VIDEO_NAME"]].append(i)
    pairs = [
        (i, j)
        for ids in groups.values()
        for i, j in permutations(ids, 2)
        if rows[i]["VIDEO_NAME"] != rows[j]["VIDEO_NAME"]
    ]
    return val, rows, recordings, pairs


def run(cfg: dict) -> dict:
    val, rows, recordings, pairs = held_out_recordings(cfg)
    used_recordings = {rows[j]["VIDEO_NAME"] for _, j in pairs}
    poses = read_poses(val, {k for recording in used_recordings for k in recordings[recording]})
    by_source = defaultdict(list)
    sentence_ids = set()
    driver = PARTS["arms"]
    for i, j in pairs:
        reference, moving = poses[i][0], poses[j][0]
        candidates = [k for k in recordings[rows[j]["VIDEO_NAME"]]
                      if group_key(rows[k]) != group_key(rows[j])]
        if not candidates:
            continue
        decoy = min(candidates, key=lambda k: (
            abs(np.log(poses[k][1] / poses[j][1])),
            abs(len(group_key(rows[k])[1].split()) - len(group_key(rows[j])[1].split())),
            rows[k]["SENTENCE_NAME"],
        ))
        wrong = poses[decoy][0]
        learned = fit_clock(reference[:, driver], moving[:, driver])
        reflected = PHASE[-1] - learned[::-1]
        placebo = fit_clock(reference[:, driver], wrong[:, driver])
        linear_loss = part_losses(reference, moving)
        gains = np.stack([gain(linear_loss, part_losses(reference, sample(moving, warp)))
                          for warp in (learned, reflected, placebo)])
        by_source[rows[i]["VIDEO_ID"]].append(gains)
        sentence_ids.add(group_key(rows[i]))

    if len(by_source) < 2:
        raise ValueError("Insufficient independent source videos for a source cluster interval")
    by_video = np.stack([np.mean(item, axis=0) for item in by_source.values()])
    correct, reflected, decoy = by_video.transpose(1, 0, 2)
    draws = np.random.default_rng(71).integers(len(by_video), size=(5000, len(by_video)))
    return {
        "dataset": "how2sign_smplx",
        "split": "val",
        "unit": "original VIDEO_ID, videos weighted equally",
        "pair_count_directed": sum(len(item) for item in by_source.values()),
        "sentence_count": len(sentence_ids),
        "video_count": len(by_source),
        "channels": list(PARTS),
        "warp_vs_linear_percent": interval(correct, draws),
        "reflected_vs_linear_percent": interval(reflected, draws),
        "decoy_vs_linear_percent": interval(decoy, draws),
        "warp_minus_reflected_pp": interval(correct - reflected, draws),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/data/how2sign_smplx.yaml").read_text())
    cfg["data"]["protocol"] = "soke"
    result = run(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
