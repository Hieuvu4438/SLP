"""Learn a single-clip timing map using only arm rotations from CSL-Daily train."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.probe_shared_clock import (
    PARTS,
    PHASE,
    fit_clock,
    gain,
    interval,
    intrinsic_clock,
    make_pairs,
    part_losses,
    read_poses,
    sample,
    sentence_key,
    signer,
)
from slp.data.sign_smplx import load_sign_smplx_split

ARMS = PARTS["arms"]
CLOCK_FLOOR = 0.20


class ClockEstimator(nn.Module):
    """Predict positive interval masses with endpoints fixed and a uniform floor."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(38, 64, 7, padding=3),
            nn.GELU(),
            nn.Conv1d(64, 64, 7, padding=6, dilation=2),
            nn.GELU(),
            nn.Conv1d(64, 64, 7, padding=12, dilation=4),
            nn.GELU(),
            nn.Conv1d(64, 1, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, arms: torch.Tensor) -> torch.Tensor:
        frames = arms.shape[1]
        increments = arms.diff(dim=1)
        u = torch.linspace(0, 1, frames, device=arms.device, dtype=arms.dtype)
        u = u.expand(arms.shape[0], -1).unsqueeze(-1)
        features = torch.cat((
            (arms[:, 1:] + arms[:, :-1]) * 0.5,
            increments * 10,
            u[:, :-1],
            increments.norm(dim=-1, keepdim=True),
        ), dim=-1)
        logits = self.network(features.transpose(1, 2)).squeeze(1)
        mass = CLOCK_FLOOR / (frames - 1) + (1 - CLOCK_FLOOR) * logits.softmax(dim=1)
        return F.pad(mass.cumsum(dim=1), (1, 0))


def interpolate(values: torch.Tensor, locations: torch.Tensor) -> torch.Tensor:
    """Interpolate [batch, frames, channels] on a uniform normalized grid."""
    coordinate = locations.clamp(0, 1) * (values.shape[1] - 1)
    left = coordinate.floor().long()
    right = (left + 1).clamp(max=values.shape[1] - 1)
    rows = torch.arange(values.shape[0], device=values.device)[:, None]
    fraction = (coordinate - left).unsqueeze(-1)
    return torch.lerp(values[rows, left], values[rows, right], fraction)


def build_training_data(train, count: int, device: torch.device):
    groups = defaultdict(list)
    for i, row in enumerate(train.inputs):
        groups[sentence_key(row)].append(i)
    choices = [
        [(i, j) for i, j in combinations(group, 2)
         if signer(train.inputs[i]) != signer(train.inputs[j])]
        for group in groups.values()
    ]
    choices = [group for group in choices if group]
    rng = np.random.default_rng(124)
    pairs = [choices[k][rng.integers(len(choices[k]))]
             for k in rng.choice(len(choices), min(count, len(choices)), replace=False)]
    ids = {i for pair in pairs for i in pair}
    poses = read_poses(train, ids)
    arms = {i: np.ascontiguousarray(pose[:, ARMS]) for i, (pose, _) in poses.items()}
    a, b, warp = [], [], []
    for i, j in pairs:
        forward, backward = fit_clock(arms[i], arms[j]), fit_clock(arms[j], arms[i])
        symmetric = (forward + np.interp(PHASE, backward, PHASE)) / 2
        a.append(arms[i])
        b.append(arms[j])
        warp.append(symmetric / PHASE[-1])
    return [torch.as_tensor(np.stack(values), dtype=torch.float32, device=device)
            for values in (a, b, warp)]


def train_model(training, mode: str, seed: int, updates: int) -> ClockEstimator:
    a, b, warp = training
    torch.manual_seed(seed)
    model = ClockEstimator().to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
    u = torch.linspace(0, 1, a.shape[1], device=a.device)
    wave = torch.stack((torch.sin(2 * torch.pi * u), torch.sin(4 * torch.pi * u)))
    amplitudes = a.new_tensor([0.10, 0.025])
    for _ in range(updates):
        idx = torch.randint(len(a), (64,), device=a.device)
        clip_a, clip_b = a[idx], b[idx]
        base = torch.cat((clip_a, clip_b))
        coefficients = (torch.rand((len(base), 2), device=a.device) * 2 - 1) * amplitudes
        augmentation = (u + coefficients @ wave).clamp(0, 1)
        augmented = interpolate(base, augmentation)
        augmented -= augmented.mean(dim=1, keepdim=True)
        clock, clock_augmented = model(torch.cat((base, augmented))).chunk(2)
        clock_a, clock_b = clock.chunk(2)
        clock_ref_augmented = interpolate(clock.unsqueeze(-1), augmentation).squeeze(-1)
        synthetic = F.smooth_l1_loss(clock_augmented, clock_ref_augmented, beta=0.04)
        gauge = (clock - u).square().mean()
        mass = clock.diff(dim=-1) * (clock.shape[-1] - 1)
        strain = mass.log().square().mean()
        loss = synthetic + 0.10 * gauge + 0.025 * strain
        if mode == "repeat":
            clock_b_aligned = interpolate(clock_b.unsqueeze(-1), warp[idx]).squeeze(-1)
            loss += F.smooth_l1_loss(clock_a, clock_b_aligned, beta=0.04)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return model.eval()


@torch.no_grad()
def evaluate(train, val, models, device: torch.device) -> dict:
    pairs = make_pairs(train, val)
    poses = read_poses(val, {i for pair in pairs for i in pair})
    ids = sorted(poses)
    arms = np.stack([poses[i][0][:, ARMS] for i in ids])
    x = torch.as_tensor(arms, dtype=torch.float32, device=device)
    estimates = {"arc": np.stack([intrinsic_clock(a) for a in arms]) / PHASE[-1]}
    for name, model in models.items():
        estimates[name] = torch.cat([model(part) for part in x.split(128)]).cpu().numpy()
    clock_index = {i: k for k, i in enumerate(ids)}
    by_sentence = defaultdict(list)
    for i, j in pairs:
        reference, moving = poses[i][0], poses[j][0]
        losses = [part_losses(reference, moving)]
        for values in estimates.values():
            warp = np.interp(values[clock_index[i]], values[clock_index[j]], PHASE)
            losses.append(part_losses(reference, sample(moving, warp)))
        by_sentence[sentence_key(val.inputs[i])].append(losses)
    losses = np.stack([np.mean(rows, axis=0) for rows in by_sentence.values()])
    draws = np.random.default_rng(71).integers(len(losses), size=(5000, len(losses)))
    scores = {key: gain(losses[:, 0], losses[:, k])
              for k, key in enumerate(estimates, 1)}
    seeds = [key.split("_")[1] for key in models if key.startswith("repeat_")]
    effect = np.mean(
        [scores[f"repeat_{seed}"] - scores[f"synthetic_{seed}"] for seed in seeds],
        axis=0,
    )
    return {
        "split": "val",
        "sentence_count": len(by_sentence),
        "pair_count_directed": len(pairs),
        "channels": list(PARTS),
        "warp_vs_linear_percent": {key: interval(score, draws) for key, score in scores.items()},
        "repeat_minus_synthetic_pp_sentence_bootstrap": interval(effect, draws),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-sentences", type=int, default=2500)
    parser.add_argument("--updates", type=int, default=1200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    train = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    training = build_training_data(train, args.train_sentences, device)
    print(f"{len(training[0])} train sentences", flush=True)
    models = {}
    for seed in (0, 1, 2):
        for mode in ("synthetic", "repeat"):
            models[f"{mode}_{seed}"] = train_model(training, mode, seed, args.updates)
            print(f"completed {mode} seed {seed}", flush=True)
    result = evaluate(train, val, models, device)
    result.update({"train_sentences": len(training[0]), "updates": args.updates})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    torch.save({k: model.state_dict() for k, model in models.items()},
               args.output.with_suffix(".pt"))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
