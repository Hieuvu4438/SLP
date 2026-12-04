"""Measure out-of-fold rollout errors in the frozen V3 coding space."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.prepare_receiver_oof import read_oof, resample
from configs.experiments.morae_slp.prepare_rwth_timeline import load_v3
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, fit_clock, sample
from configs.experiments.morae_slp.probe_v3_latent_headroom import capture_latent
from configs.experiments.morae_slp.probe_wrist_hand_factorial import ALIGNMENT
from methods.morae_slp.stages import load_space
from methods.morae_slp.training import precision_context
from slp.data.sign_smplx import load_sign_smplx_split


@torch.no_grad()
def encode(codec, motions, dev, precision):
    answer = []
    for pose in motions.split(64):
        lengths = torch.full((len(pose),), FRAMES, device=dev, dtype=torch.long)
        with precision_context(dev, precision):
            encoded = codec.encode_flow(pose.to(dev).float(), lengths)
        answer.append(encoded.cpu().half())
    return torch.cat(answer)


def align_real(approximate, real):
    a, b = (np.ascontiguousarray(x[:, ALIGNMENT], dtype=np.float64) for x in (approximate, real))
    return sample(real, fit_clock(a, b)).astype(np.float32)


def error_stats(e):
    data = e.float()
    centered = data - data.mean(dim=0)
    flat = centered.flatten(0, 1)
    cov = flat.T @ flat / len(flat)
    diagonal = cov.diag()
    full = cov.square().sum().sqrt()
    cross = (cov - torch.diag(diagonal)).norm() / full.clamp_min(1e-8)
    left, right = centered[:, :-1], centered[:, 1:]
    n = (left * right).sum((0, 1))
    scale = (left.square().sum((0, 1)) * right.square().sum((0, 1))).sqrt()
    return {"rms": float(data.square().mean().sqrt()),
            "centered_rms": float(centered.square().mean().sqrt()),
            "lag_one_ratio": float((n / scale.clamp_min(1e-8)).median()),
            "cross_channel_energy_ratio": float(cross)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v3", type=Path, required=True)
    p.add_argument("--oof", type=Path, required=True)
    p.add_argument("--dev-oof", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--train-size", type=int, default=4800)
    p.add_argument("--dev-size", type=int, default=120)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.output.mkdir(parents=True, exist_ok=True)
    cfg, generator = load_v3(a.v3, a.output)
    generator.sampler.update(solver="euler", steps=5, cfg_scale=1., ensemble=1,
                             decoder="mean", temperature=a.temperature, lengths_from_npz=None)
    dev = generator.device
    train, validation = (load_sign_smplx_split(cfg, k) for k in ("train", "val"))
    indices = sorted(np.random.default_rng(7692).choice(len(train.inputs),
                     min(a.train_size, len(train.inputs)), replace=False))
    j = sorted(np.random.default_rng(6546).choice(len(validation.inputs), a.dev_size, replace=False))
    fit_poses = np.stack([resample(train.targets[i]) for i in indices])
    val_poses = [validation.targets[i] for i in j]
    val_grid = np.stack([resample(x) for x in val_poses])
    names = [validation.inputs[i]["name"] for i in j]
    with np.load(a.dev_oof, allow_pickle=False) as cache:
        compact = np.stack([resample(cache[n]) for n in names])
    predictions, latent = capture_latent(generator, [validation.inputs[i] for i in j])
    generated_q = np.stack([resample(q.numpy()) for q in latent])
    model_precision = generator.precision
    mean, scale = generator.space.latent_mean.cpu(), generator.space.latent_std.cpu()
    del generator
    store, folds = read_oof(a.oof, train.inputs)
    fit_compact = store[indices]
    del store
    codec, _ = load_space(a.v3 / "checkpoints/ae.pt", dev, need_calibration=True)
    if not (torch.allclose(mean, codec.latent_mean.cpu()) and torch.allclose(scale, codec.latent_std.cpu())):
        raise ValueError("V3 and the encoder use different latent coordinates")
    inputs = {}
    for tag, clean, rough in (("fit", fit_poses, fit_compact), ("dev", val_grid, compact)):
        x = torch.from_numpy(clean)
        rough = torch.from_numpy(rough)
        aligned = torch.from_numpy(np.stack([align_real(u, v) for u, v in zip(rough, clean, strict=True)]))
        q, source, target = (encode(codec, v, dev, model_precision) for v in (x, rough, aligned))
        inputs[tag] = {"ref": x.half(), "clean": q, "compact_target": aligned.half(),
                       "compact_z": source, "residual": source - target}
        print(tag, "latent errors", error_stats(source - target), flush=True)
    inputs["fit"]["names"] = [train.inputs[i]["name"] for i in indices]
    inputs["fit"]["fold"] = [folds[n] for n in inputs["fit"]["names"]]
    inputs["dev"].update({"names": names, "reference": [torch.from_numpy(p) for p in val_poses],
                          "v3": [torch.from_numpy(p) for p in predictions],
                          "v3_z": torch.from_numpy(generated_q).half()})
    v3_ref = torch.from_numpy(np.stack([
        align_real(resample(p), target) for p, target in zip(predictions, val_grid, strict=True)
    ]))
    inputs["dev"]["v3_residual"] = inputs["dev"]["v3_z"] - encode(
        codec, v3_ref, dev, model_precision)
    report = {"v3": str(a.v3), "oof": str(a.oof), "coarse_dev": str(a.dev_oof), "fit": len(indices),
              "dev": len(j), "frames": FRAMES, "fit_error": error_stats(inputs["fit"]["residual"]),
              "compact_dev_error": error_stats(inputs["dev"]["residual"]),
              "v3_dev_error": error_stats(inputs["dev"]["v3_residual"]),
              "fit_fold_sizes": np.bincount(inputs["fit"]["fold"]).tolist()}
    torch.save(inputs, a.output / "coding_examples.pt")
    (a.output / "cache.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
