"""Measure text sensitivity on crossed body/finger noise levels and test group-wise flow."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor, nn

from configs.experiments.morae_slp.pilot_retimed_flow import (
    TEXT,
    TOKENS,
    duration_prior,
    evaluate,
    prepared_poses,
    text_tensors,
)
from configs.experiments.morae_slp.probe_shared_clock import (
    FRAMES,
    PHASE,
    fit_clock,
    interval,
    sample,
)
from methods.morae_slp.articulator_clock import (
    FINGER_CHANNELS,
    endpoint_step,
    joint_path,
    schedule,
)
from methods.morae_slp.dit import LatentDiT
from methods.morae_slp.text import TextEncoder
from slp.data.sign_smplx import load_sign_smplx_split

CLOCKS = {"sync": 0., "body_first": 0.6, "hand_first": -0.6}
BODY = [*range(30), *range(120, 133)]
ARMS = slice(12, 30)


class EndpointField(nn.Module):
    def __init__(self, width: int = 192):
        super().__init__()
        self.model = LatentDiT(135, 1024, width=width, depth=4, heads=6, max_frames=FRAMES,
                               ff=4 * width, dropout=0.0)

    def condition(self, text: tuple, ids: Tensor, drop: Tensor) -> dict:
        tokens, valid, indexes = text
        index = indexes[ids]
        return self.model.condition(tokens[index].float(), valid[index],
                                    torch.ones_like(ids), drop)

    def forward(self, x: Tensor, progress: Tensor, condition: dict) -> Tensor:
        clock = progress[:, None].expand(len(x), x.shape[1], 2)
        state = torch.cat((x, clock.to(x.dtype)), dim=-1)
        valid = torch.ones_like(x[:, :, 0], dtype=torch.bool)
        y = self.model(state, progress.mean(dim=1), valid, condition)
        return y[:, :, :133].float()


def train(fit_poses, text, mode: str, seed: int, steps: int) -> EndpointField:
    torch.manual_seed(seed)
    model = EndpointField().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4)
    rng = torch.Generator(device="cuda").manual_seed(seed + 90)
    for step in range(steps):
        ids = torch.randint(len(fit_poses), (48,), generator=rng, device="cuda")
        clean = fit_poses[ids]
        t = torch.rand((len(ids), 2), generator=rng, device="cuda")
        if mode == "surface":
            progress = t
        elif mode == "shared":
            # Equal training support around the three predetermined inference paths.
            options = torch.stack([schedule(t[:, 0], shift)[0] for shift in CLOCKS.values()], dim=1)
            path = (t[:, 1] * len(CLOCKS)).long()
            progress = options[torch.arange(len(ids), device=ids.device), path]
        else:
            progress = schedule(t[:, 0], CLOCKS[mode])[0]
        eps = torch.randn(clean.shape, device=clean.device, generator=rng)
        state = joint_path(clean, eps, progress)
        drop = torch.rand((len(ids),), generator=rng, device="cuda") < 0.20
        with torch.autocast("cuda", torch.bfloat16):
            est = model(state, progress, model.condition(text, ids, drop))
        error = (est - clean).square()
        loss = 0.5 * (error[..., FINGER_CHANNELS].mean() + error[..., BODY].mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0 or step + 1 == steps:
            print(f"{mode} seed {seed} update {step + 1}/{steps}: {loss.item():.4f}", flush=True)
    return model.eval()


def matched_captions(inputs: list[dict], lengths: np.ndarray) -> list[int]:
    tokens = [set(row["gloss"].split()) for row in inputs]
    matches = []
    for i, row in enumerate(inputs):
        eligible = [j for j, other in enumerate(inputs) if row["text"] != other["text"]
                    and row["gloss"] != other["gloss"]]
        limit = sorted(eligible, key=lambda j: (abs(lengths[i] - lengths[j]), j))[:24]
        matches.append(max(limit, key=lambda j: len(tokens[i] & tokens[j]) /
                           max(len(tokens[i] | tokens[j]), 1)))
    return matches


def paired_intervals(values: np.ndarray, inputs: list[dict]) -> dict:
    cluster = defaultdict(list)
    for i, row in enumerate(inputs):
        cluster[" ".join(row["text"].split())].append(i)
    block = np.stack([values[index].mean(axis=0) for index in cluster.values()])
    draws = np.random.default_rng(727).integers(len(block), size=(5000, len(block)))
    return interval(block, draws)


@torch.no_grad()
def probe(model, data, text, inputs, lengths, seed: int) -> dict:
    donor = torch.tensor(matched_captions(inputs, lengths), device=data.device)
    ids = torch.arange(len(inputs), device=data.device)
    eps = torch.randn(data.shape, device=data.device,
                      generator=torch.Generator(device=data.device).manual_seed(159 + seed))
    estimates = {}
    for body in (0.2, 0.4, 0.6, 0.8):
        for hand in (0.2, 0.4, 0.6, 0.8):
            errors = []
            for frame_ids in ids.split(48):
                progress = data.new_tensor([body, hand]).expand(len(frame_ids), -1)
                x = joint_path(data[frame_ids], eps[frame_ids], progress)
                scores = []
                for caption, null in ((frame_ids, False), (donor[frame_ids], False),
                                      (frame_ids, True)):
                    dropped = torch.full_like(caption, null, dtype=torch.bool)
                    with torch.autocast("cuda", torch.bfloat16):
                        prediction = model(x, progress, model.condition(text, caption, dropped))
                    mse = (prediction - data[frame_ids]).square().mean(dim=1)
                    scores.append(torch.stack((mse[:, FINGER_CHANNELS].mean(dim=-1),
                                               mse[:, BODY].mean(dim=-1)), dim=-1))
                own, wrong, null = scores
                errors.append(torch.cat((own, wrong - own, null - own), dim=1).cpu().numpy())
            estimates[f"{body:.1f},{hand:.1f}"] = paired_intervals(np.concatenate(errors), inputs)
    return {"columns": ["hand_mse", "body_mse", "swap_minus_correct_hand",
                        "swap_minus_correct_body", "null_minus_correct_hand",
                        "null_minus_correct_body"], "estimates": estimates}


@torch.no_grad()
def generate_grid(model, text, noise, captions: Tensor, shift: float, nfe: int) -> Tensor:
    with torch.autocast("cuda", torch.bfloat16):
        cond = model.condition(text, captions, torch.zeros_like(captions, dtype=torch.bool))
    out = noise
    grid = torch.linspace(0, 1, nfe + 1, device=noise.device)
    for first, last in zip(grid[:-1], grid[1:], strict=True):
        progress, next_progress = [schedule(t.expand(len(out)), shift)[0] for t in (first, last)]
        with torch.autocast("cuda", torch.bfloat16):
            endpoint = model(out, progress, cond)
        out = endpoint_step(out, endpoint, progress, next_progress)
    return out


@torch.no_grad()
def generate(model, text, noise, lengths: np.ndarray, shift: float, nfe: int,
             caption_ids: Tensor | None = None) -> list:
    poses = []
    for ids in torch.arange(len(noise), device=noise.device).split(48):
        captions = ids if caption_ids is None else caption_ids[ids]
        out = generate_grid(model, text, noise[ids], captions, shift, nfe)
        for value, n in zip(out.cpu().numpy(), lengths[ids.cpu().numpy()], strict=True):
            poses.append(sample(value, np.linspace(0, PHASE[-1], n)).astype(np.float32))
    return poses


def rollout_contrast(positive, negative, targets, inputs, driver: slice = ARMS) -> dict:
    measurements = []
    for own, wrong, raw in zip(positive, negative, targets, strict=True):
        target = sample(raw, np.linspace(0, len(raw) - 1, FRAMES))
        differences = []
        for pred in (own, wrong):
            deformed = sample(pred, np.linspace(0, len(pred) - 1, FRAMES))
            warp = fit_clock(target[:, driver], deformed[:, driver])
            error = (sample(deformed, warp) - target) ** 2
            differences.append([float(error[:, FINGER_CHANNELS].mean()),
                                float(error[:, BODY].mean())])
        values = np.array(differences)
        delta = values[1] - values[0]
        measurements.append(np.r_[values[0], delta, 0.5 + 0.5 * np.sign(delta)])
    return {"columns": ["hand_pose_mse_arm_clock", "body_mse_arm_clock",
                        "swap_minus_correct_hand", "swap_minus_correct_body",
                        "hand_preference", "body_preference"],
            "estimate": paired_intervals(np.array(measurements), inputs)}


def assess_generation(model, fit_text, val_text, fit_lengths, targets, inputs,
                      seed: int, shift: float, output: Path) -> dict:
    device = fit_text[0].device
    out_lengths = duration_prior(fit_text, val_text,
                                 torch.as_tensor(fit_lengths, dtype=torch.float32, device=device))
    noise = torch.randn((len(inputs), FRAMES, 133), device=device,
                        generator=torch.Generator(device=device).manual_seed(159 + seed))
    result = {"metrics": {}, "rollout_caption_swap": {}}
    donor = torch.tensor(matched_captions(inputs, np.array([len(p) for p in targets])),
                         device=device)
    names = [row["name"] for row in inputs]
    output.mkdir(parents=True, exist_ok=True)
    for nfe in (5, 20):
        pred = generate(model, val_text, noise, out_lengths, shift, nfe)
        swap = generate(model, val_text, noise, out_lengths, shift, nfe, donor)
        score, dynamic = evaluate(pred, targets)
        result["metrics"][str(nfe)] = {k: float(np.mean(v)) for k, v in score.items()} | dynamic
        result["rollout_caption_swap"][str(nfe)] = rollout_contrast(pred, swap, targets, inputs)
        np.savez_compressed(output / f"per_clip_{nfe}nfe.npz", ids=names, **score)
        np.savez_compressed(output / f"generation_{nfe}nfe.npz",
                            **dict(zip(names, pred, strict=True)))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--clips", type=int, default=144)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=["surface", "shared", *CLOCKS], required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda")
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    fit = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    chosen = sorted(np.random.default_rng(865).choice(len(val.inputs), args.clips, replace=False))
    inputs, targets = [val.inputs[i] for i in chosen], [val.targets[i] for i in chosen]
    lengths = np.array([len(x) for x in targets])
    fit_pose, train_lengths = prepared_poses(fit)
    encoder = TextEncoder("mbart", TEXT, TOKENS).to(device).eval()
    fit_text, val_text = (text_tensors(x, encoder, device) for x in (fit.inputs, inputs))
    del encoder
    fit_pose = torch.as_tensor(fit_pose, device=device)
    model = train(fit_pose, fit_text, args.mode, args.seed, args.steps)
    args.output.mkdir(parents=True, exist_ok=True)
    names = [row["name"] for row in inputs]
    result = {"split": "val", "n_clips": len(chosen), "mode": args.mode,
              "n_train": len(fit_pose), "updates": args.steps, "seed": args.seed, "ids": names}
    if args.mode == "surface":
        ref = np.stack([sample(x, np.linspace(0, len(x) - 1, FRAMES)) for x in targets])
        data = torch.as_tensor(ref, dtype=torch.float32, device=device)
        result["probe"] = probe(model, data, val_text, inputs, lengths, args.seed)
    elif args.mode == "shared":
        result["paths"] = {}
        for name, shift in CLOCKS.items():
            scope = args.output / name
            stats = assess_generation(model, fit_text, val_text, train_lengths, targets,
                                      inputs, args.seed, shift, scope)
            (scope / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
            result["paths"][name] = stats
            print(f"completed {name} on the shared field", flush=True)
    else:
        result.update(assess_generation(model, fit_text, val_text, train_lengths, targets,
                                        inputs, args.seed, CLOCKS[args.mode], args.output))
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"results written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
