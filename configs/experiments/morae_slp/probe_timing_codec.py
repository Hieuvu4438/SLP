"""Test whether a frozen synchrony teacher helps preserve real timing through a codec."""

from __future__ import annotations

import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.pilot_retimed_flow import prepared_poses
from configs.experiments.morae_slp.probe_shared_clock import (
    FRAMES,
    PARTS,
    make_pairs,
    matches,
    sample,
    sentence_key,
)
from configs.experiments.morae_slp.probe_timing_teacher import (
    TimingTeacher,
    evaluate_real,
    real_examples,
    training_score,
    views,
)
from slp.data.sign_smplx import load_sign_smplx_split

ARMS = ("reconstruction", "teacher", "shuffled")


class TimingCodec(nn.Module):
    def __init__(self, rate: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(133, 192, 3, padding=1), nn.GELU(),
            nn.Conv1d(192, 192, 5, padding=2), nn.GELU(),
            nn.Conv1d(192, rate, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(rate, 192, 3, padding=1), nn.GELU(),
            nn.Conv1d(192, 192, 5, padding=2), nn.GELU(),
            nn.Conv1d(192, 133, 1),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x.transpose(1, 2))).transpose(1, 2)


def center(x):
    return x - x.mean(1, keepdim=True)


def fit(data, judge, mode: str, seed: int, rate: int, updates: int):
    device = data.device
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(17 + seed)
    model = TimingCodec(rate).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)
    for step in range(1, updates + 1):
        idx = torch.randint(len(data), (64,), generator=generator, device=device)
        original = data[idx]
        a, b = views(original, generator)
        targets = torch.cat((original, a, b))
        output = model(targets)
        error = output - targets
        loss = error.square().mean() + 0.5 * error.diff(dim=1).square().mean()
        if mode != "reconstruction":
            with torch.no_grad():
                desired = training_score(judge, center(a), center(b)) / 10
                if mode == "shuffled":
                    desired = desired.roll(1)
            _, left, right = output.chunk(3)
            found = training_score(judge, center(left), center(right)) / 10
            loss += 0.15 * F.smooth_l1_loss(found, desired, beta=0.2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == updates:
            print(f"{mode} seed={seed} loss={loss.item():.5f}", flush=True)
    return model.eval()


def judges(root, device):
    models = {}
    for name in ("temporal", "local"):
        model = TimingTeacher(name).to(device)
        weights = torch.load(root / f"timing_teacher_{name}_transfer.pt",
                             map_location=device, weights_only=True)
        model.load_state_dict(weights["0"])
        models[name] = model.eval().requires_grad_(False)
    return models


def load_eval(train, val, device):
    pairs = make_pairs(train, val)
    ids = sorted({i for pair in pairs for i in pair})
    store = copy(val.targets)
    store.crop = False
    full, raw = [], {}
    for i in ids:
        clip = store[i]
        pose = sample(clip, np.linspace(0, len(clip) - 1, FRAMES)).astype(np.float32)
        full.append(pose)
        raw[i] = (pose - pose.mean(axis=0), len(clip))
    decoys = matches(val, {i: n for i, (_, n) in raw.items()}, pairs)
    descriptions = [(i, j, decoys[i], sentence_key(val.inputs[i])) for i, j in pairs]
    poses = torch.as_tensor(np.stack(full), dtype=torch.float32, device=device)
    return raw, descriptions, ids, poses


@torch.no_grad()
def evaluate(judges, eval_batch, model=None):
    raw, pairs, ids, poses = eval_batch
    if model is None:
        motion = raw
        distortion = None
    else:
        out = torch.cat([model(part) for part in poses.split(128)])
        error = out - poses
        distortion = {
            name: float(error[:, :, index].square().mean().item())
            for name, index in PARTS.items()
        }
        distortion["absolute_rotation_proxy_mse"] = float(error.square().mean().item())
        distortion["velocity_proxy_mse"] = float(error.diff(dim=1).square().mean().item())
        centered = center(out).cpu().numpy()
        motion = {key: (pose, raw[key][1]) for key, pose in zip(ids, centered, strict=True)}
    examples, groups = real_examples(motion, pairs, clock_reference=raw)
    tensors = [torch.as_tensor(x, device=poses.device, dtype=torch.float32) for x in examples]
    return {
        "distortion": distortion,
        "accuracy": {name: evaluate_real(judge, tensors, groups)
                     for name, judge in judges.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teachers-dir", type=Path,
                        default=Path("outputs/morae_slp/shared_clock"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rate", type=int, default=24)
    parser.add_argument("--updates", type=int, default=2200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    train, val = (load_sign_smplx_split(cfg, split) for split in ("train", "val"))
    instruments = judges(args.teachers_dir, device)
    training = torch.as_tensor(prepared_poses(train)[0], device=device)
    evaluation = load_eval(train, val, device)
    result = {
        "train_clips": len(training), "val_repeated_clips": len(evaluation[2]),
        "rate": args.rate, "updates": args.updates, "seeds": args.seeds,
        "scores": ["correct_warp_preferred", "correct_warp_preferred_wrong_arms",
                   "margin_larger_with_correct_arms"],
        "raw": evaluate(instruments, evaluation),
        "arms": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for mode in ARMS:
            model = fit(training, instruments["temporal"], mode, seed, args.rate, args.updates)
            result["arms"][f"{mode}_{seed}"] = evaluate(instruments, evaluation, model)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
