"""Measure whether noisy-state tangents distinguish common and differential timing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from configs.experiments.morae_slp.probe_shared_clock import FRAMES, interval, sample
from methods.morae_slp.timing_loss import timing_projection
from slp.data.sign_smplx import load_sign_smplx_split

TIMES = (0.35, 0.50, 0.65, 0.80, 0.95)


@torch.no_grad()
def run(cfg: dict, count: int) -> dict:
    val = load_sign_smplx_split(cfg, "val")
    # Validate on one clip per sentence, regardless of the number of renditions.
    selected = []
    seen = set()
    for i in np.random.default_rng(294).permutation(len(val.inputs)):
        key = val.inputs[i]["text"]
        if key not in seen:
            seen.add(key)
            selected.append(i)
        if len(selected) == count:
            break
    clips = [val.targets[i] for i in selected]
    pose = torch.from_numpy(np.stack([
        sample(clip, np.linspace(0, len(clip) - 1, FRAMES)) for clip in clips
    ]).astype(np.float32))
    clean = F.avg_pool1d(pose.transpose(1, 2), 5, stride=1).transpose(1, 2)
    tangent = (clean[:, 2:] - clean[:, :-2]) / 2
    common = F.pad(tangent, (0, 0, 3, 3))
    asynchronous = common.clone()
    asynchronous[:, :, 30:120].neg_()
    oracle = timing_projection(asynchronous, pose)
    reference_rms = oracle.clamp_min(1e-7)
    generator = torch.Generator().manual_seed(83)
    draw = np.random.default_rng(71).integers(len(pose), size=(5000, len(pose)))
    curves = {}
    noise = torch.stack([torch.randn(pose.shape, generator=generator) for _ in range(8)])
    for t in (*TIMES, 1.0):
        response = []
        for eps in noise:
            state = t * pose + (1 - t) * eps
            positive = timing_projection(asynchronous, state)
            negative = timing_projection(common, state)
            response.append(torch.stack((positive, negative), dim=-1))
        score = torch.stack(response).mean(dim=0) / reference_rms[:, None]
        curves[str(t)] = interval(score.numpy(), draw)
    return {"split": "val", "clips": len(pose), "columns": ["opposite_shift", "shared_shift"],
            "mean_squared_projection_relative_to_clean_oracle": curves}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=192)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    result = run(cfg, args.clips)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
