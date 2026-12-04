"""Measure calibrated finger retiming on actual text-to-motion generations."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from configs.experiments.morae_slp.pilot_retimed_flow import (
    TEXT,
    TOKENS,
    duration_prior,
    evaluate,
    fit_model,
    generate,
    prepared_poses,
    text_tensors,
)
from configs.experiments.morae_slp.probe_shared_clock import (
    FRAMES,
    interval,
    sample,
    sentence_key,
)
from configs.experiments.morae_slp.probe_timing_correction import (
    calibrate_csl,
    candidate_clocks,
    score_candidates,
)
from configs.experiments.morae_slp.probe_timing_teacher import ARMS, FINGERS, TimingTeacher
from methods.morae_slp.text import TextEncoder
from slp.data.sign_smplx import load_sign_smplx_split


@torch.no_grad()
def correct(teacher, poses, threshold):
    device = next(teacher.parameters()).device
    candidates, cost, grid, _ = candidate_clocks(device)
    standardized = []
    for pose in poses:
        part = sample(pose, np.linspace(0, len(pose) - 1, FRAMES))
        standardized.append(part - part.mean(axis=0))
    joined = torch.as_tensor(np.stack(standardized), dtype=torch.float32, device=device)
    decisions = []
    for batch in joined.split(24):
        index, confidence = score_candidates(
            teacher, batch[:, :, ARMS], batch[:, :, FINGERS], candidates, cost,
        )
        decisions.extend(zip(index.tolist(), confidence.tolist(), strict=True))
    fixed = []
    reduce = candidates.cpu().numpy()
    phase = grid.cpu().numpy()
    for pose, (index, confidence) in zip(poses, decisions, strict=True):
        copy = pose.copy()
        if confidence > threshold:
            resize = np.linspace(0, 1, len(pose))
            warp = np.interp(resize, phase, reduce[index]) * (len(pose) - 1)
            copy[:, FINGERS] = sample(pose[:, FINGERS], warp)
        fixed.append(copy)
    return fixed, np.array([item[1] for item in decisions])


def paired(first, second, rows):
    ids = defaultdict(list)
    for i, row in enumerate(rows):
        ids[sentence_key(row)].append(i)
    each = np.stack([second[key] - first[key] for key in first], axis=1)
    groups = np.stack([each[v].mean(axis=0) for v in ids.values()])
    draws = np.random.default_rng(717).integers(len(groups), size=(5000, len(groups)))
    return {"metric_order": list(first), "delta": interval(groups, draws)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=Path(
        "outputs/morae_slp/shared_clock/timing_teacher_local_transfer.pt"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    train, val = (load_sign_smplx_split(cfg, split) for split in ("train", "val"))
    ids = sorted(np.random.default_rng(824).choice(len(val.inputs), 96, replace=False))
    rows, targets = [val.inputs[i] for i in ids], [val.targets[i] for i in ids]
    teacher = TimingTeacher("local").to(device).eval()
    weights = torch.load(args.teacher, map_location=device, weights_only=True)
    teacher.load_state_dict(weights["0"])
    threshold = calibrate_csl(teacher, cfg)
    poses, lengths = prepared_poses(train)
    poses = torch.as_tensor(poses, device=device)
    encoder = TextEncoder("mbart", TEXT, TOKENS).to(device).eval()
    train_text, val_text = (text_tensors(x, encoder, device) for x in (train.inputs, rows))
    duration = duration_prior(train_text, val_text, torch.as_tensor(lengths, device=device).float())
    del encoder
    model = fit_model(poses, train_text, None, "linear", 0, 2500, 48)
    rng = torch.Generator(device=device).manual_seed(6282)
    noise = torch.randn((len(rows), FRAMES, 133), generator=rng, device=device)
    result = {"split": "val", "clips": len(rows), "updates": 2500, "seed": 0,
              "threshold": threshold, "results": {}}
    args.output.mkdir(parents=True, exist_ok=True)
    names = [row["name"] for row in rows]
    for nfe in (5, 20):
        pred = generate(model, val_text, duration, noise, nfe)
        refined, confidence = correct(teacher, pred, threshold)
        base, base_kin = evaluate(pred, targets, include_timing=True)
        fixed, fixed_kin = evaluate(refined, targets, include_timing=True)
        result["results"][str(nfe)] = {
            "number_corrected": int((confidence > threshold).sum()),
            "baseline": {key: float(v.mean()) for key, v in base.items()} | base_kin,
            "retimed": {key: float(v.mean()) for key, v in fixed.items()} | fixed_kin,
            "paired": paired(base, fixed, rows),
        }
        np.savez_compressed(args.output / f"linear_{nfe}nfe.npz",
                            **dict(zip(names, pred, strict=True)))
        np.savez_compressed(args.output / f"retimed_{nfe}nfe.npz",
                            **dict(zip(names, refined, strict=True)))
        (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"{nfe} NFE: {result['results'][str(nfe)]['number_corrected']} corrected", flush=True)


if __name__ == "__main__":
    main()
