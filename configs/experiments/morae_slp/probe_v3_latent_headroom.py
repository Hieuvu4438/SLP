"""Measure hand correction reachable through a frozen V3 decoder on dev."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_retimed_flow import evaluate
from configs.experiments.morae_slp.probe_wrist_hand_factorial import (
    FINGERS,
    WRIST,
    matched_reference,
    transplanted_wrists,
)
from methods.morae_slp.data import valid_frames
from methods.morae_slp.method import Method
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import soke_stats
from slp.tracking.run import RunContext

HAND = slice(24, 120)
BODY = [*range(24), *range(120, 133)]


def capture_latent(model: Method, inputs: list[dict]) -> tuple[list[np.ndarray], list[Tensor]]:
    decode = model.space.decode_flow
    latent = []

    def record(q, lengths):
        latent.extend(q[i, :n].detach().cpu().clone() for i, n in enumerate(lengths.tolist()))
        return decode(q, lengths)

    with patch.object(model.space, "decode_flow", record):
        motion = model.predict(inputs)
    if len(latent) != len(motion) or any(len(z) != len(x) for z, x in zip(latent, motion)):
        raise RuntimeError("Expected one latent per generated sample")
    # A captured tensor may be tagged as an inference tensor by the sampler.
    return motion, [torch.from_numpy(q.numpy().copy()) for q in latent]


def target_poses(original, truth, mean, std):
    out = []
    for source, ref in zip(original, truth, strict=True):
        reference = matched_reference(source, ref)
        transferred = transplanted_wrists(source * std + mean, reference * std + mean)
        reference[:, WRIST] = (transferred - mean[WRIST]) / std[WRIST]
        out.append(reference.astype(np.float32))
    return out


def average_per_clip(errors: Tensor, valid: Tensor) -> Tensor:
    summed = (errors.mean(dim=-1) * valid).sum(dim=-1)
    return summed / valid.sum(dim=-1).clamp_min(1)


def optimise(space, latents, original, desired, radius, body_weight,
             iterations, device):
    outputs, geometry = [], []
    for start in range(0, len(original), 4):
        subset = slice(start, start + 4)
        z = pad_sequence(latents[subset], batch_first=True).to(device)
        lengths = torch.tensor([len(t) for t in latents[subset]], device=device)
        valid = valid_frames(lengths, z.size(1))
        source, target = [pad_sequence([torch.from_numpy(t) for t in values[subset]],
                                      batch_first=True).to(device)
                          for values in (original, desired)]
        delta = torch.zeros_like(z, requires_grad=True)
        solver = torch.optim.Adam([delta], lr=.025)
        for _ in range(iterations):
            now = space.decode_flow(z + delta, lengths)
            error = (now - target).square()
            hand = .25 * average_per_clip(error[..., WRIST], valid)
            hand += .75 * average_per_clip(error[..., FINGERS], valid)
            proximal = average_per_clip((now[..., BODY] - source[..., BODY]).square(), valid)
            penalty = average_per_clip(delta.square(), valid)
            loss = (hand + body_weight * proximal + .01 * penalty).mean()
            solver.zero_grad(set_to_none=True)
            loss.backward()
            solver.step()
            with torch.no_grad():
                delta.mul_(valid[..., None])
                rms = average_per_clip(delta.square(), valid).clamp_min(1e-10).sqrt()
                delta.mul_((radius / rms).clamp_max(1.)[:, None, None])
        with torch.no_grad():
            now = space.decode_flow(z + delta, lengths)
            hand_before = average_per_clip((source[..., HAND] - target[..., HAND]).square(), valid)
            hand_after = average_per_clip((now[..., HAND] - target[..., HAND]).square(), valid)
            body_drift = average_per_clip((now[..., BODY] - source[..., BODY]).square(), valid)
            rms = average_per_clip(delta.square(), valid).sqrt()
            geometry.extend(torch.stack((hand_before, hand_after, body_drift, rms), dim=1)
                            .cpu().tolist())
            for i, n in enumerate(lengths.tolist()):
                restored = original[start + i].copy()
                restored[:, HAND] = now[i, :n, HAND].cpu().numpy()
                outputs.append(restored)
    return outputs, np.asarray(geometry)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--clips", type=int, default=40)
    cli.add_argument("--iterations", type=int, default=42)
    cli.add_argument("--temperature", type=float, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    cfg = load_yaml(args.run / "config.yaml")
    dev = load_sign_smplx_split(cfg, "val")
    val_indices = sorted(np.random.default_rng(921).choice(len(dev.inputs), args.clips, replace=False))
    rows, truth = [dev.inputs[i] for i in val_indices], [dev.targets[i] for i in val_indices]
    cfg["method"]["sampler"].update(solver="euler", steps=5, cfg_scale=1., ensemble=1,
                                    decoder="mean", temperature=args.temperature)
    cfg["method"]["export_predictions"] = False
    args.output.mkdir(parents=True, exist_ok=True)
    ctx = RunContext(args.output, 0, logging.getLogger("v3_latent_headroom"))
    model = Method(cfg, ctx)
    model.load_checkpoint(args.run / "checkpoints/model.pt")
    original, latents = capture_latent(model, rows)
    space, device = model.space, model.device
    del model
    names = [r["name"] for r in rows]
    target = target_poses(original, truth, *soke_stats())
    grid = (("r10_body4", .10, 4.), ("r30_body4", .30, 4.), ("r30_hand_only", .30, 0.))
    result = {"split": "val", "data": cfg["data"]["name"], "ids": names, "clips": len(rows),
              "iterations": args.iterations, "source_run": str(args.run), "arms": {}}
    score, dynamic = evaluate(original, truth)
    result["baseline"] = {k: float(v.mean()) for k, v in score.items()} | dynamic
    print("v3", result["baseline"], flush=True)
    np.savez_compressed(args.output / "v3.npz", **dict(zip(names, original, strict=True)))
    oracle = [p.copy() for p in original]
    for p, ref in zip(oracle, target, strict=True):
        p[..., HAND] = ref[..., HAND]
    arms = [("pose_oracle", oracle, None)]
    for tag, radius, weight in grid:
        restored, diagnostic = optimise(space, latents, original, target, radius, weight,
                                         args.iterations, device)
        arms.append((tag, restored, diagnostic))
    for tag, restored, diag in arms:
        numbers, speed = evaluate(restored, truth)
        delta = np.stack([n - score[k] for k, n in numbers.items()], axis=1)
        value = {"metrics": {k: float(x.mean()) for k, x in numbers.items()} | speed,
                 "delta_columns": list(numbers),
                 "delta": paired_intervals(delta, rows)}
        if diag is not None:
            value["latent_columns"] = ["hand_mse_before", "hand_mse_after", "body_drift_before_splice",
                                        "latent_rms_update"]
            value["latent"] = paired_intervals(diag, rows)
        result["arms"][tag] = value
        print(tag, value["metrics"], flush=True)
        np.savez_compressed(args.output / f"{tag}.npz", **dict(zip(names, restored, strict=True)))
        (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
