"""Compare one learned latent or pose update after four frozen V3 calls."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_retimed_flow import TEXT, TOKENS, evaluate, text_tensors
from configs.experiments.morae_slp.probe_shared_clock import sentence_key, signer
from configs.experiments.morae_slp.probe_v3_latent_headroom import (
    BODY,
    HAND,
    average_per_clip,
    capture_latent,
    target_poses,
)
from methods.morae_slp.autoencoder import LatentSpace
from methods.morae_slp.data import valid_frames
from methods.morae_slp.hand_consensus import common_direction
from methods.morae_slp.method import Method
from methods.morae_slp.text import TextEncoder, masked_pool
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import soke_stats
from slp.tracking.run import RunContext


class Reader(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.pose = nn.Linear(dims + 133, 160)
        self.text = nn.Linear(1024, 160)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(160, 160, 5, dilation=n, padding=2 * n),
                          nn.GELU(), nn.Conv1d(160, 160, 1)) for n in (1, 2, 4, 8)
        ])
        self.end = nn.Conv1d(160, 96, 1)
        nn.init.zeros_(self.end.weight)
        nn.init.zeros_(self.end.bias)

    def forward(self, q, pose, txt, keep):
        h = self.pose(torch.cat((q, pose), -1)) + self.text(txt)[:, None, :]
        mask = keep[:, None]
        h = h.transpose(1, 2) * mask
        for block in self.blocks:
            h = (block(h) + h) * mask
        return self.end(h).transpose(1, 2) * keep[..., None]


def select(split, n, seed):
    indices = sorted(np.random.default_rng(seed).choice(len(split.inputs), n, replace=False))
    return [split.inputs[i] for i in indices], [split.targets[i] for i in indices]


def pack(cache, rows, motions, q, target):
    names = [r["name"] for r in rows]
    frame = np.cumsum([0] + [len(x) for x in motions])
    np.savez(cache, ids=names, frame=frame, motion=np.concatenate(motions, axis=0),
             latent=torch.cat(q, dim=0).numpy(), target=np.concatenate(target, axis=0))


def unpack(cache, rows):
    with np.load(cache, allow_pickle=False) as f:
        if f["ids"].tolist() != [r["name"] for r in rows]:
            raise ValueError("Clip order in frozen cache does not match the requested cohort")
        segments = f["frame"]
        return [list(np.split(f[k], segments[1:-1]))
                for k in ("latent", "motion", "target")]


def prepare(cfg, path, out, fit_rows, fit_refs, rows, refs):
    sampling = cfg["method"]["sampler"]
    sampling.update(solver="euler", steps=4, cfg_scale=1., ensemble=1, decoder="mean",
                    temperature=.7, lengths_from_npz=None)
    cfg["method"]["export_predictions"] = False
    model = Method(cfg, RunContext(out, 0, logging.getLogger("v3_latent_readout")))
    model.load_checkpoint(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    torch.save({"spec": state["space_spec"], "space": state["space"]}, out / "frozen_decoder.pt")
    del state
    for label, subset, targets in (("fit", fit_rows, fit_refs), ("dev", rows, refs)):
        motions, latents = [], []
        for step in range(0, len(subset), 128):
            x, q = capture_latent(model, subset[step:step + 128])
            motions.extend(x)
            latents.extend(q)
            if step % 512 == 0:
                print(label, len(motions), "/", len(subset), flush=True)
        goal = target_poses(motions, targets, *soke_stats())
        pack(out / f"{label}.npz", subset, motions, latents, goal)
    model.sampler["steps"] = 5
    predictions = model.predict(rows)
    np.savez_compressed(out / "joint5.npz", **{r["name"]: p for r, p in zip(rows, predictions)})


def second_reference(split, fit_rows, data):
    """Read an independently signed rendition of the same gloss sequence."""
    groups = defaultdict(list)
    for i, row in enumerate(split.inputs):
        groups[sentence_key(row)].append(i)
    second = []
    count = 0
    mean, std = soke_stats()
    for i, (row, original, primary) in enumerate(zip(fit_rows, data[1], data[2], strict=True)):
        choices = [j for j in groups[sentence_key(row)] if signer(split.inputs[j]) != signer(row)]
        if choices:
            index = choices[i % len(choices)]
            # Only hand channels enter the target. Leave nonhand values to the base.
            other = target_poses([original], [split.targets[index]], mean, std)[0][..., HAND]
            second.append(other.copy())
            count += 1
        else:
            second.append(primary[..., HAND].copy())
    return second, count


def batch(data, ids, device):
    q, x, target = [pad_sequence([torch.from_numpy(column[i]) for i in ids], batch_first=True)
                    .to(device) for column in data[:3]]
    lengths = torch.tensor([len(data[0][i]) for i in ids], device=device)
    return q, x, target, lengths, valid_frames(lengths, q.shape[1])


def bounded(value, keep, cap):
    rms = average_per_clip(value.square(), keep).clamp_min(1e-10).sqrt()
    return value * (cap / rms).clamp_max(1.)[:, None, None]


def correction(reader, space, inputs, text, mode):
    q, x, _, length, keep = inputs
    shift = reader(q, x, text, keep)
    if mode == "latent" or mode.startswith("repeat"):
        z = q + bounded(shift[..., :q.shape[-1]], keep, .30)
        candidate = space.decode_flow(z, length)
        hand = candidate[..., HAND]
        proximal = average_per_clip((candidate[..., BODY] - x[..., BODY]).square(), keep)
    else:
        hand = x[..., HAND] + shift
        proximal = q.new_zeros((len(q),))
    repaired = x[..., HAND] + bounded(hand - x[..., HAND], keep, .40)
    return repaired, proximal


def pool(rows, device, encoder):
    hidden, valid, lookup = text_tensors(rows, encoder, device)
    return masked_pool(hidden.float(), valid)[lookup]


def fit(space, data, text, mode, steps, device, second=None):
    torch.manual_seed(392)
    reader = Reader(data[0][0].shape[-1]).to(device)
    rng = np.random.default_rng(392)
    opt = torch.optim.AdamW(reader.parameters(), lr=6e-4)
    for step in range(steps):
        chosen = rng.choice(len(data[0]), 12, replace=False)
        items = batch(data, chosen, device)
        p, proximal = correction(reader, space, items, text[chosen], mode)
        true, keep = items[2][..., HAND], items[-1]
        other = None
        if mode.startswith("repeat"):
            other = pad_sequence([torch.from_numpy(second[i]) for i in chosen],
                                 batch_first=True).to(device)
            src = items[1][..., HAND]
            if mode != "repeat_risk":
                first, alternate = [(target - src).unflatten(-1, (32, 3))
                                    for target in (true, other)]
                delta = ((first + alternate) * .5 if mode == "repeat_mean"
                         else common_direction(first, alternate))
                true = src + delta.flatten(-2)
        error = (p - true).square()
        vel_target = true
        if mode == "repeat_risk":
            # Train directly on worst improvement, measured relative to the untouched output.
            first = (error - (src - true).square()).unflatten(-1, (32, 3)).mean(-1)
            second_error = ((p - other).square() - (src - other).square())
            alternate = second_error.unflatten(-1, (32, 3)).mean(-1)
            error = torch.maximum(first, alternate)
            n_wrist = 2
            vel_target = (true + other) * .5
        else:
            n_wrist = 6
        wrist = average_per_clip(error[..., :n_wrist], keep)
        fingers = average_per_clip(error[..., n_wrist:], keep)
        vel = average_per_clip((p.diff(dim=1) - vel_target.diff(dim=1)).square(), keep[:, 1:])
        loss = (.25 * wrist + .75 * fingers + .20 * vel + 4 * proximal).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0 or step + 1 == steps:
            print(mode, f"{step + 1}/{steps}", f"{loss.item():.4f}", flush=True)
    return reader.eval()


@torch.no_grad()
def predict(reader, space, data, text, mode, device):
    result = []
    for s in range(0, len(data[0]), 8):
        ids = list(range(s, min(len(data[0]), s + 8)))
        items = batch(data, ids, device)
        hand, _ = correction(reader, space, items, text[ids], mode)
        for k, i in enumerate(ids):
            pose = data[1][i].copy()
            pose[..., HAND] = hand[k, :len(pose)].cpu().numpy()
            result.append(pose)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--fit-clips", type=int, default=3000)
    parser.add_argument("--clips", type=int, default=72)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--modes", nargs="+",
                        choices=("pose", "latent", "repeat_mean", "repeat_common", "repeat_risk"),
                        default=["pose", "latent"])
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda")
    cfg = load_yaml(args.run / "config.yaml")
    if cfg["data"]["name"] != "csl_smplx":
        parser.error("The readout pilot uses the CSL-Daily recipe and signer metadata")
    train, dev = (load_sign_smplx_split(cfg, s) for s in ("train", "val"))
    fit_rows, fit_refs = select(train, args.fit_clips, 323)
    rows, refs = select(dev, args.clips, 303)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        prepare(cfg, args.run / "checkpoints/model.pt", out, fit_rows, fit_refs, rows, refs)
        return
    root = args.cache_dir or out
    data = unpack(root / "fit.npz", fit_rows)
    probes = unpack(root / "dev.npz", rows)
    second, count = None, 0
    if any(mode.startswith("repeat") for mode in args.modes):
        second, count = second_reference(train, fit_rows, data)
        print("Training clips with a second signer:", count, flush=True)
    state = torch.load(root / "frozen_decoder.pt", map_location="cpu", weights_only=True)
    space = LatentSpace(**state["spec"])
    space.load_state_dict(state["space"], strict=False)
    space.to(device).eval().requires_grad_(False)
    encoder = TextEncoder("mbart", TEXT, TOKENS).to(device).eval()
    fit_text, val_text = pool(fit_rows, device, encoder), pool(rows, device, encoder)
    del encoder
    with np.load(root / "joint5.npz", allow_pickle=False) as x:
        joint = [x[r["name"]] for r in rows]
    stats = {"split": "val", "clips": len(rows), "fit_clips": len(fit_rows),
             "fit_clips_with_independent_rendition": count,
             "fit_regime": "V3 replay on its official training split, not cross-fitted",
             "updated_steps": args.updates, "arms": {}}
    anchors = {"joint4": probes[1], "joint5": joint}
    baseline5 = None
    for phase in ("baseline", "repair"):
        if phase == "baseline":
            outputs = iter(anchors.items())
        else:
            def run_arms():
                for mode in args.modes:
                    f = fit(space, data, fit_text, mode, args.updates, device, second)
                    yield mode, predict(f, space, probes, val_text, mode, device)
            outputs = run_arms()
        for mode, poses in outputs:
            scores, dyn = evaluate(poses, refs)
            info = {"metrics": {k: float(v.mean()) for k, v in scores.items()} | dyn,
                    "nfe": 4 if mode == "joint4" else 5}
            if mode == "joint5":
                baseline5 = scores
            if phase == "repair":
                delta = np.stack([v - baseline5[k] for k, v in scores.items()], axis=1)
                info["delta_columns"] = list(scores)
                info["delta_from_joint5"] = paired_intervals(delta, rows)
            stats["arms"][mode] = info
            path = out / mode
            path.mkdir(exist_ok=True)
            np.savez_compressed(path / "generation.npz",
                                **{r["name"]: p for r, p in zip(rows, poses)})
            (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
            print(mode, info["metrics"], flush=True)


if __name__ == "__main__":
    main()
