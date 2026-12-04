"""Learn arm–finger synchrony from synthetic views with identical part marginals."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.learn_shared_clock import interpolate
from configs.experiments.morae_slp.probe_how2sign_clock import (
    group_key,
    held_out_recordings,
)
from configs.experiments.morae_slp.probe_shared_clock import (
    FRAMES,
    PARTS,
    PHASE,
    fit_clock,
    interval,
    make_pairs,
    matches,
    read_poses,
    sample,
    sentence_key,
)
from slp.data.sign_smplx import load_sign_smplx_split

ARMS, FINGERS = PARTS["arms"], PARTS["fingers"]


def branch(channels: int, architecture: str) -> nn.Sequential:
    if architecture == "local":
        return nn.Sequential(nn.Conv1d(channels, 64, 3, padding=1),
                             nn.Tanh(), nn.Conv1d(64, 32, 1))
    return nn.Sequential(
        nn.Conv1d(channels, 64, 7, padding=3),
        nn.GELU(),
        nn.Conv1d(64, 64, 7, padding=6, dilation=2),
        nn.GELU(),
        nn.Conv1d(64, 32, 3, padding=1),
    )


class TimingTeacher(nn.Module):
    def __init__(self, architecture: str = "temporal"):
        super().__init__()
        self.arms = branch(18, architecture)
        self.fingers = branch(90, architecture)

    def encode_arms(self, arms):
        return F.normalize(self.arms(arms.transpose(1, 2)), dim=1)

    def encode_fingers(self, fingers):
        return F.normalize(self.fingers(fingers.transpose(1, 2)), dim=1)


def scores(arms, fingers):
    return 10 * (arms * fingers).sum(dim=1)[:, 9:-9].mean(dim=-1)


def views(clip: torch.Tensor, generator: torch.Generator, *, test: bool = False):
    u = torch.linspace(0, 1, FRAMES, device=clip.device)
    amplitudes = 0.04 + 0.075 * torch.rand(
        (len(clip), 1), device=clip.device, generator=generator,
    )
    waveform = torch.sin(2 * torch.pi * u)
    if test:
        waveform = 0.65 * waveform + 0.3 * torch.sin(4 * torch.pi * u)
    displacement = amplitudes * waveform
    return interpolate(clip, u + displacement), interpolate(clip, u - displacement)


def training_score(model, a, b):
    arm_a, arm_b = model.encode_arms(torch.cat((a[:, :, ARMS], b[:, :, ARMS]))).chunk(2)
    hand_a, hand_b = model.encode_fingers(torch.cat((a[:, :, FINGERS], b[:, :, FINGERS]))).chunk(2)
    return scores(arm_a - arm_b, hand_a - hand_b)


def train(data, seed: int, updates: int, architecture: str) -> TimingTeacher:
    device = data.device
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 91)
    model = TimingTeacher(architecture).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=0.01)
    for step in range(1, updates + 1):
        idx = torch.randint(len(data), (96,), device=device, generator=generator)
        a, b = views(data[idx], generator)
        loss = F.softplus(-training_score(model, a, b)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == updates:
            print(f"timing teacher seed={seed} loss={loss.item():.4f}", flush=True)
    return model.eval()


def csl_examples(train_split, val):
    pairs = make_pairs(train_split, val)
    poses = read_poses(val, {i for pair in pairs for i in pair})
    decoys = matches(val, {i: length for i, (_, length) in poses.items()}, pairs)
    return real_examples(poses, [(i, j, decoys[i], sentence_key(val.inputs[i]))
                                 for i, j in pairs])


def how2sign_examples():
    cfg = yaml.safe_load(Path("configs/data/how2sign_smplx.yaml").read_text())
    cfg["data"]["protocol"] = "soke"
    val, rows, recordings, pairs = held_out_recordings(cfg)
    used_recordings = {rows[i]["VIDEO_NAME"] for i, _ in pairs}
    poses = read_poses(val, {i for r in used_recordings for i in recordings[r]})
    controls = []
    for i, j in pairs:
        candidates = [k for k in recordings[rows[i]["VIDEO_NAME"]]
                      if group_key(rows[k]) != group_key(rows[i])]
        if candidates:
            wrong = min(candidates, key=lambda k: (
                abs(np.log(poses[k][1] / poses[i][1])), rows[k]["SENTENCE_NAME"],
            ))
            controls.append((i, j, wrong, rows[i]["VIDEO_ID"]))
    return real_examples(poses, controls)


def real_examples(poses, pairs, clock_reference=None):
    examples, groups = [], []
    if clock_reference is None:
        clock_reference = poses
    for i, j, decoy, group in pairs:
        a, b, wrong = (poses[k][0] for k in (i, j, decoy))
        warp = fit_clock(clock_reference[i][0][:, ARMS], clock_reference[j][0][:, ARMS])
        correct = sample(b[:, FINGERS], warp)
        reflected = sample(b[:, FINGERS], PHASE[-1] - warp[::-1])
        examples.append((a[:, ARMS], wrong[:, ARMS], correct - correct.mean(0),
                         reflected - reflected.mean(0)))
        groups.append(group)
    return list(map(np.stack, zip(*examples, strict=True))), groups


@torch.no_grad()
def evaluate_real(model, tensors, groups):
    by_sentence = defaultdict(list)
    batches = [x.split(128) for x in tensors]
    margins = []
    for a, wrong, correct, reflected in zip(*batches, strict=True):
        hand_delta = model.encode_fingers(correct) - model.encode_fingers(reflected)
        natural = scores(model.encode_arms(a), hand_delta)
        placebo = scores(model.encode_arms(wrong), hand_delta)
        margins.append(torch.stack((natural, placebo, natural - placebo), -1).cpu().numpy())
    for key, row in zip(groups, np.concatenate(margins), strict=True):
        by_sentence[key].append(row > 0)
    scores_per_sentence = np.stack([np.mean(x, axis=0) for x in by_sentence.values()])
    draws = np.random.default_rng(71).integers(len(scores_per_sentence),
                                             size=(5000, len(scores_per_sentence)))
    return interval(scores_per_sentence, draws)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-clips", type=int, default=8000)
    parser.add_argument("--updates", type=int, default=1600)
    parser.add_argument("--architecture", choices=("temporal", "local"), default="temporal")
    parser.add_argument("--cross-corpus", action="store_true")
    parser.add_argument("--save-models", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    train_split, val = (load_sign_smplx_split(cfg, split) for split in ("train", "val"))
    train_order = np.random.default_rng(128).permutation(len(train_split.inputs))
    if args.architecture == "local":
        train_order = train_order[8000:]
    if args.train_clips > len(train_order):
        parser.error("train-clips exceeds the designated architecture partition")
    ids = set(train_order[:args.train_clips])
    train_poses = read_poses(train_split, ids)
    examples, sentences = csl_examples(train_split, val)
    dev_poses = read_poses(val, set(range(160)))
    device = torch.device(args.device)
    tensors = [torch.as_tensor(x, device=device, dtype=torch.float32) for x in examples]
    h2s_tensors, h2s_videos = [], []
    if args.cross_corpus:
        h2s_examples, h2s_videos = how2sign_examples()
        h2s_tensors = [torch.as_tensor(x, device=device, dtype=torch.float32)
                       for x in h2s_examples]
    data, dev = (torch.as_tensor(np.stack([pose for pose, _ in rows.values()]),
                                 device=device, dtype=torch.float32)
                 for rows in (train_poses, dev_poses))
    result = {
        "train_clips": len(data),
        "synthetic_val_clips": len(dev),
        "real_val_sentences": len(set(sentences)),
        "how2sign_videos": len(set(h2s_videos)),
        "architecture": args.architecture,
        "updates": args.updates,
        "real_accuracy_columns": [
            "correct_warp_beats_reflection",
            "correct_warp_beats_reflection_with_wrong_arms",
            "margin_larger_with_matching_arms",
        ],
        "seeds": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    models = {}
    for seed in (0, 1, 2):
        model = train(data, seed, args.updates, args.architecture)
        gen = torch.Generator(device=dev.device).manual_seed(seed + 102)
        with torch.no_grad():
            a, b = views(dev, gen, test=True)
            synthetic = float((training_score(model, a, b) > 0).float().mean().item())
        outcomes = {"real_accuracy": evaluate_real(model, tensors, sentences),
                    "synthetic_accuracy": synthetic}
        if h2s_videos:
            outcomes["how2sign_accuracy"] = evaluate_real(model, h2s_tensors, h2s_videos)
        result["seeds"][str(seed)] = outcomes
        models[str(seed)] = model.state_dict()
    if args.save_models:
        torch.save(models, args.output.with_suffix(".pt"))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
