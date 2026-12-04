"""Test whether the learned synchrony score identifies corrective warps."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from configs.experiments.morae_slp.learn_shared_clock import interpolate
from configs.experiments.morae_slp.probe_how2sign_clock import metadata
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, interval, read_poses
from configs.experiments.morae_slp.probe_timing_teacher import ARMS, FINGERS, TimingTeacher, scores
from slp.data.sign_smplx import load_sign_smplx_split


@torch.no_grad()
def score_candidates(teacher, arms, fingers, candidates, cost):
    arm_embed = teacher.encode_arms(arms)
    n, options = len(arms), len(candidates)
    all_scores = []
    for grid in candidates.split(24):
        m = len(grid)
        motions = fingers[:, None].expand(-1, m, -1, -1).flatten(0, 1)
        clocks = grid[None].expand(n, -1, -1).flatten(0, 1)
        retimed = interpolate(motions, clocks)
        retimed -= retimed.mean(dim=1, keepdim=True)
        targets = teacher.encode_fingers(retimed)
        joint = arm_embed[:, None].expand(-1, m, -1, -1).flatten(0, 1)
        all_scores.append(scores(joint, targets).view(n, m))
    values = torch.cat(all_scores, dim=1)
    assert values.shape == (n, options)
    penalized = values - cost
    best, index = penalized.max(dim=1)
    return index, best - penalized[:, cost.argmin()]


@torch.no_grad()
def candidate_clocks(device):
    grid = torch.linspace(0, 1, FRAMES, device=device)
    harmonics = torch.stack((torch.sin(2 * torch.pi * grid), torch.sin(4 * torch.pi * grid)))
    # Both dimensions are bounded, so all candidate maps are strictly monotone.
    scales = torch.cartesian_prod(torch.linspace(-.07, .07, 15, device=device),
                                  torch.linspace(-.025, .025, 11, device=device))
    movement = scales @ harmonics
    return ((grid + movement).clamp(0, 1), (movement.square().mean(dim=1) / .002) * 0.35,
            grid, harmonics)


@torch.no_grad()
def correction_trials(teacher, poses):
    device = poses.device
    candidate, cost, grid, harmonics = candidate_clocks(device)
    rng = torch.Generator(device=device).manual_seed(179)
    by_clip = []
    for batch in poses.split(32):
        # Include a cosine difference term beyond the search basis, to avoid a closed-set test.
        coefficients = (2 * torch.rand((len(batch), 3), device=device, generator=rng) - 1)
        coefficients *= batch.new_tensor([.065, .022, .009])
        phase = coefficients[:, :2] @ harmonics
        phase += coefficients[:, 2:] * (1 - torch.cos(2 * torch.pi * grid))
        corruption = (grid + phase).clamp(0, 1)
        arms = batch[:, :, ARMS]
        reference = batch[:, :, FINGERS]
        corrupted = interpolate(reference, corruption)
        idx, confidence = score_candidates(teacher, arms, corrupted, candidate, cost)
        correct = interpolate(corrupted, candidate[idx])
        clean_idx, clean_confidence = score_candidates(teacher, arms, reference, candidate, cost)
        clean = interpolate(reference, candidate[clean_idx])
        before = (corrupted - reference).square().mean(dim=(1, 2))
        after = (correct - reference).square().mean(dim=(1, 2))
        change_clean = (clean - reference).square().mean(dim=(1, 2))
        by_clip.append(torch.stack((before, after, change_clean, confidence, clean_confidence),
                                   -1).cpu().numpy())
    return np.concatenate(by_clip)


def calibrate(trials):
    """Choose the lowest-harm tradeoff without reading either validation split."""
    before, after, clean, confidence, clean_confidence = trials.T
    candidates = np.r_[0, np.linspace(0, max(confidence.max(), clean_confidence.max()), 180)]
    cost = (clean[:, None] * (clean_confidence[:, None] > candidates)).mean(axis=0)
    benefit = ((before - after)[:, None] * (confidence[:, None] > candidates)).mean(axis=0)
    feasible = np.where(cost <= 0.05 * before.mean())[0]
    return float(candidates[feasible[benefit[feasible].argmax()]])


def calibrate_csl(teacher, cfg):
    device = next(teacher.parameters()).device
    train = load_sign_smplx_split(cfg, "train")
    reserved = np.random.default_rng(128).permutation(len(train.inputs))[16000:16256]
    rows = read_poses(train, set(reserved))
    pose = torch.as_tensor(np.stack([x[0] for x in rows.values()]),
                           device=device, dtype=torch.float32)
    return calibrate(correction_trials(teacher, pose))


def evaluate(trials, corpus, groups, threshold):
    before, after, clean, confidence, clean_confidence = trials.T
    corrected = np.where(confidence > threshold, after, before)
    clean = np.where(clean_confidence > threshold, clean, 0)
    columns = np.stack((before, corrected, clean, corrected < before,
                        confidence > threshold, clean_confidence > threshold), axis=-1)
    by_group = defaultdict(list)
    for group, value in zip(groups, columns, strict=True):
        by_group[group].append(value)
    values = np.stack([np.mean(clips, axis=0) for clips in by_group.values()])
    draws = np.random.default_rng(172).integers(len(values), size=(5000, len(values)))
    return {
        "corpus": corpus,
        "clips": len(trials),
        "bootstrap_groups": len(values),
        "threshold": threshold,
        "metrics": ["corrupted_mse", "corrected_mse", "mse_change_on_clean", "fraction_improved",
                    "correction_rate_perturbed", "correction_rate_clean"],
        "results": interval(values, draws),
        "paired_mse_reduction": interval(values[:, 0] - values[:, 1], draws),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teachers-dir", type=Path,
                        default=Path("outputs/morae_slp/shared_clock"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    results = {}
    teachers = {}
    for architecture in ("temporal", "local"):
        teacher = TimingTeacher(architecture).to(device).eval()
        checkpoints = torch.load(args.teachers_dir / f"timing_teacher_{architecture}_transfer.pt",
                                 map_location=device, weights_only=True)
        teacher.load_state_dict(checkpoints["0"])
        teachers[architecture] = teacher
    thresholds = dict.fromkeys(teachers, 0.0)
    if args.calibrate:
        cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
        thresholds = {k: calibrate_csl(model, cfg) for k, model in teachers.items()}
    for corpus in ("csl", "how2sign"):
        cfg = yaml.safe_load(Path(f"configs/data/{corpus}_smplx.yaml").read_text())
        if corpus == "how2sign":
            cfg["data"]["protocol"] = "soke"
        val = load_sign_smplx_split(cfg, "val")
        eligible = list(range(len(val.inputs)))
        if corpus == "how2sign":
            source = metadata(Path(cfg["data"]["root"]), "val")
            rows = [source[x["name"]] for x in val.inputs]
            eligible = [i for i, x in enumerate(rows) if 0 < float(x["END_REALIGNED"])
                        - float(x["START_REALIGNED"]) < 30]
            group = [x["VIDEO_ID"] for x in rows]
        else:
            group = [" ".join(x["text"].split()) for x in val.inputs]
        ids = set(np.random.default_rng(519).choice(eligible, 192, replace=False))
        rows = read_poses(val, ids)
        poses = torch.as_tensor(np.stack([x[0] for x in rows.values()]),
                                device=device, dtype=torch.float32)
        results[corpus] = {}
        for name, teacher in teachers.items():
            trials = correction_trials(teacher, poses)
            keys = [group[i] for i in sorted(ids)]
            results[corpus][name] = {
                "ungated": evaluate(trials, corpus, keys, 0.0),
                "gated": evaluate(trials, corpus, keys, thresholds[name]),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
