"""Test intervention masks with identical edits and a fixed per-joint edit budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_hand_completion import HAND, PROXIMAL_ALIGNMENT, phase_grid
from configs.experiments.morae_slp.pilot_hand_repair import aligned_train_targets
from configs.experiments.morae_slp.pilot_retimed_flow import evaluate, prepared_poses
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, fit_clock, sample
from slp.data.sign_smplx import load_sign_smplx_split

JOINTS = (HAND.stop - HAND.start) // 3


def joint_error(pose, hand):
    delta = pose[..., HAND] - hand
    return np.mean(delta.reshape(*delta.shape[:-1], JOINTS, 3)**2, axis=-1)


def fit_detector(generated, hand, updates: int, device: torch.device) -> nn.Module:
    torch.manual_seed(494)
    rng = torch.Generator(device=device).manual_seed(494)
    model = nn.Sequential(
        nn.Conv1d(133, 128, 5, padding=2), nn.GELU(),
        nn.Conv1d(128, 128, 5, padding=2), nn.GELU(),
        nn.Conv1d(128, JOINTS, 1),
    ).to(device)
    moves = torch.as_tensor(generated, device=device)
    target = torch.as_tensor(np.log1p(joint_error(generated, hand)), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    for _ in range(updates):
        ids = torch.randint(len(moves), (64,), device=device, generator=rng)
        estimate = model(moves[ids].transpose(1, 2)).transpose(1, 2)
        loss = F.smooth_l1_loss(estimate, target[ids], beta=.15)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def top_quarter(risk):
    k = len(risk) // 4
    index = np.argsort(risk, axis=0, kind="stable")[-k:]
    keep = np.zeros(risk.shape, dtype=np.float32)
    np.put_along_axis(keep, index, 1., axis=0)
    return keep


def target_for_probe(original, truth):
    target = sample(truth, np.linspace(0, len(truth) - 1, FRAMES))
    axes = [np.ascontiguousarray(x[:, PROXIMAL_ALIGNMENT], dtype=np.float64)
            for x in (original, target)]
    return sample(target[:, HAND], fit_clock(*axes))


def masked_repair(source, full, mask):
    weights = np.stack([np.interp(np.linspace(0, FRAMES - 1, len(source)),
                                  np.arange(FRAMES), x) for x in mask.T], axis=1)
    # Interpolation shares the edit allowance with neighbouring frames.
    result = source.copy()
    current = result[:, HAND]
    current += np.repeat(weights, 3, axis=1) * (full[:, HAND] - current)
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--repair", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--updates", type=int, default=650)
    args = cli.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda")
    cfg = yaml.safe_load(Path("configs/data/csl_smplx.yaml").read_text())
    train = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    source, desired = aligned_train_targets(args.cache, prepared_poses(train)[0],
                                            [r["name"] for r in train.inputs])
    probe = fit_detector(source, desired, args.updates, device)
    del source, desired
    with (np.load(args.source, allow_pickle=False) as a,
          np.load(args.repair, allow_pickle=False) as b):
        names = a.files
        if set(names) != set(b.files):
            raise ValueError("Different IDs in the source and repair caches")
        original, repaired = [a[n] for n in names], [b[n] for n in names]
    if any(x.shape != y.shape or not np.array_equal(x[:, :24], y[:, :24])
           or not np.array_equal(x[:, 120:], y[:, 120:])
           for x, y in zip(original, repaired, strict=True)):
        raise ValueError("Source and repair must share exactly the same proximal motion")
    id_index = {row["name"]: i for i, row in enumerate(val.inputs)}
    ids = [id_index[n] for n in names]
    rows, truth = [val.inputs[i] for i in ids], [val.targets[i] for i in ids]
    generated, fixed = phase_grid(original), phase_grid(repaired)
    with torch.no_grad():
        data = torch.as_tensor(generated, dtype=torch.float32, device=device)
        predicted = probe(data.transpose(1, 2)).transpose(1, 2).cpu().numpy()
    correction = joint_error(generated, fixed[..., HAND])
    target = np.stack([target_for_probe(g, t) for g, t in zip(generated, truth, strict=True)])
    before, after = [joint_error(x, target) for x in (generated, fixed)]
    rng = np.random.default_rng(177)
    masks = {"learned": predicted, "magnitude": correction,
             "random": rng.random(predicted.shape)}
    result = {"split": "val", "clips": len(names), "allowed_frames_per_joint": FRAMES // 4,
              "train_updates_detector": args.updates, "arms": {}}
    orig, dyn = evaluate(original, truth)
    result["source"] = {k: float(v.mean()) for k, v in orig.items()} | dyn
    for tag, risk in masks.items():
        selection = np.stack([top_quarter(x) for x in risk])
        captures = (before * selection).sum(axis=(1, 2)) / before.sum(axis=(1, 2)).clip(1e-8)
        benefit = ((after - before) * selection).mean(axis=(1, 2))
        partial = [masked_repair(a, b, take)
                   for a, b, take in zip(original, repaired, selection, strict=True)]
        stats, dynamic = evaluate(partial, truth)
        result["arms"][tag] = {
            "error_fraction_detected": paired_intervals(captures[:, None], rows),
            "delta_hand_mse_native_gate": paired_intervals(benefit[:, None], rows),
            "metrics": {k: float(v.mean()) for k, v in stats.items()} | dynamic,
        }
        out = args.output / tag
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "generation.npz", **dict(zip(names, partial, strict=True)))
        print(tag, result["arms"][tag]["metrics"], flush=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
