"""Measure length and articulation on a shared PHOENIX/CSL/How2Sign dev cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from methods.articulator_spectral_flow.method import LANGUAGES
from methods.articulator_spectral_flow.representation import PoseCodec, load_hand_offset
from methods.articulator_spectral_flow.spectral import SpectralGrid
from slp.config import compose
from slp.data.sign_smplx import load_sign_smplx_split, load_stats
from slp.evaluation.smplx_fk import smplx_dir


def motions(codec, sequence, fps):
    pose = torch.from_numpy(np.ascontiguousarray(sequence))
    columns = codec.physical_columns(pose)
    rot = codec.rotations(codec.encode(pose))
    # Chord-length radial angular displacement, close to radians for small steps.
    angular_step = (rot[1:] - rot[:-1]).square().sum((-1, -2)).mul(.5).sqrt().mean(0)
    speed = angular_step * fps
    grid = SpectralGrid(torch.tensor([len(sequence)]), len(sequence), torch.tensor([fps]), 3)
    channels = columns[None].clone()
    channels = channels - channels.mean(1, keepdim=True)
    _, high = grid.split(channels)
    wrist_fingers = (slice(48, 60), slice(60, 240))
    total_power = torch.stack([channels[..., part].square().mean() for part in wrist_fingers])
    high_power = torch.stack([high[..., part].square().mean() for part in wrist_fingers])
    fractions = high_power / total_power.clamp_min(1e-8)
    low_rms = (total_power - high_power).clamp_min(0).sqrt()
    return np.asarray([len(sequence), speed[8:10].mean(), speed[10:40].mean(),
                       *fractions, *low_rms, *high_power.sqrt()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="phoenix_smplx")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("archives", nargs="+", help="tag=predictions.npz")
    args = parser.parse_args()

    torch.set_num_threads(1)
    cfg = compose("articulator_spectral_flow", args.data, [])
    ds = load_sign_smplx_split(cfg, "val")
    fps = LANGUAGES[cfg["data"]["source"]][1]
    codec = PoseCodec(*load_stats(cfg["data"]["stats"]), load_hand_offset(smplx_dir()))
    ref_ids = {row["name"].replace("/", "__"): i for i, row in enumerate(ds.inputs)}
    archives = {}
    for entry in args.archives:
        tag, path = entry.split("=", 1)
        with np.load(path) as data:
            archives[tag] = {key.replace("/", "__"): data[key] for key in data.files}
    keys = sorted(set.intersection(set(ref_ids), *(set(v) for v in archives.values())))
    if not keys:
        raise ValueError("archives have no shared dev clip IDs")
    ref = np.stack([motions(codec, ds.targets[ref_ids[key]], fps) for key in keys])
    result = {"n": len(keys), "fps_assumed": fps, "models": {
        "fit": {"mean_frames": float(ref[:, 0].mean()),
                "mean_wrist_rad_s": float(ref[:, 1].mean()),
                "mean_finger_rad_s": float(ref[:, 2].mean()),
                "median_wrist_above_3hz": float(np.median(ref[:, 3])),
                "median_finger_above_3hz": float(np.median(ref[:, 4]))},
    }}
    for tag, poses in archives.items():
        values = np.stack([motions(codec, poses[key], fps) for key in keys])
        result["models"][tag] = {
            "mean_frames": float(values[:, 0].mean()),
            "length_mae_frames": float(np.abs(values[:, 0] - ref[:, 0]).mean()),
            "mean_wrist_speed_ratio": float(values[:, 1].mean() / ref[:, 1].mean()),
            "mean_finger_speed_ratio": float(values[:, 2].mean() / ref[:, 2].mean()),
            "median_wrist_above_3hz": float(np.median(values[:, 3])),
            "median_finger_above_3hz": float(np.median(values[:, 4])),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
