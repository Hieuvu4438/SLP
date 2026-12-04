"""Test train-donor assistance at a fixed inference budget on official dev."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from methods.articulator_spectral_flow.method import Method
from methods.articulator_spectral_flow.representation import PART_CHANNELS
from methods.articulator_spectral_flow.spectral import SpectralGrid
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split

from .compare_dev import index_unique, read_archive


PROXIMAL_CHANNELS = (*PART_CHANNELS[1], *PART_CHANNELS[2])


def donor_controls(codec, noise, nearest, mismatched, lengths, fps, cutoff, time,
                   *, donor_gain=1., channels="all"):
    grid = SpectralGrid(lengths, noise.shape[1], fps, cutoff)
    noise = (1 - time) * noise
    channel_gate = noise.new_ones(noise.shape[-1])
    if channels == "proximal":
        channel_gate.zero_()
        channel_gate[list(PROXIMAL_CHANNELS)] = 1
    elif channels != "all":
        raise ValueError(f"unknown donor channel group {channels}")

    def states(x):
        state = (codec.encode(x) * channel_gate).masked_fill(~grid.mask[..., None], 0)
        _, high = grid.split(state)
        return state, state - high

    nearest_full, nearest_low = states(nearest)
    _, mismatched_low = states(mismatched)
    strength = time * donor_gain
    return {"no_donor": noise, "nearest_low": noise + strength * nearest_low,
            "nearest_full": noise + strength * nearest_full,
            "mismatched_low": noise + strength * mismatched_low}


def shifted_donors(keys, lengths):
    """Permute donor ownership in length order without using any reference pose."""
    if len(keys) < 2:
        raise ValueError("mismatched donor control needs at least two clips")
    ordered = sorted(keys, key=lambda name: (lengths[name], name))
    return dict(zip(ordered, ordered[1:] + ordered[:1], strict=True))


def resize(donor, frames):
    src = torch.as_tensor(donor)
    return torch.nn.functional.interpolate(src.T[None], size=frames, mode="linear",
                                           align_corners=False)[0].T


def save_archive(path, samples):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **samples)
    temp.replace(path)


@torch.no_grad()
def run(args):
    cfg = load_yaml(args.checkpoints.parent / "config.yaml")
    if cfg["method_name"] != "articulator_spectral_flow":
        raise ValueError("choose an ASF source")
    cfg["method"]["sampler"].update(steps=args.steps, solver="euler", guidance=1.,
                                    detail_guidance=None, guidance_steps=None)
    flow = cfg["method"]["flow"]
    if flow.get("rotation_path", "linear") != "linear" or flow.get("band_normalization", False):
        raise ValueError("retrieval warm-start requires the original ambient flow")
    data = load_sign_smplx_split(cfg, "val")
    ids = index_unique([row["name"] for row in data.inputs])
    anchor = read_archive(args.anchor, ids.keys(), allow_subset=False)
    donors = read_archive(args.donors, ids.keys(), allow_subset=False)
    lengths = {key: len(anchor[key]) for key in ids}
    if any(len(donors[key]) != length for key, length in lengths.items()):
        raise ValueError("each train donor must already match its query's predicted duration")
    keys = list(ids)
    if args.limit and args.limit < len(keys):
        rng = np.random.default_rng(args.cohort_seed)
        keys = [keys[i] for i in sorted(rng.choice(len(keys), args.limit, replace=False))]
    shifted = shifted_donors(keys, lengths)
    method = Method(cfg, SimpleNamespace(seed=cfg["seed"]))
    method.load(args.checkpoints)
    variants = ("base", "retrieval", "no_donor", "nearest_low", "nearest_full", "mismatched_low")
    predictions = {variant: {} for variant in variants}
    for start in range(0, len(keys), args.batch_size):
        names = keys[start:start + args.batch_size]
        meta = [data.inputs[ids[name]] for name in names]
        text, text_mask, _, fps = method._condition(meta)
        lens = torch.tensor([lengths[name] for name in names], device=method.device)
        noise = method._noise(meta, lens, int(lens.max()))
        nearest = pad_sequence([torch.as_tensor(donors[k]) for k in names], batch_first=True).to(method.device)
        other = pad_sequence([resize(donors[shifted[k]], lengths[k]) for k in names],
                             batch_first=True).to(method.device)
        starts = donor_controls(method.codec, noise, nearest, other, lens, fps,
                                flow["cutoff_hz"], args.time, donor_gain=args.donor_gain,
                                channels=args.channels)
        for tag, state in starts.items():
            prediction = method.sample_condition(text, text_mask, lens, fps, state,
                                                 initial_time=args.time).cpu().numpy()
            for i, key in enumerate(names):
                predictions[tag][key] = prediction[i, :lengths[key]].copy()
        for name in names:
            predictions["base"][name] = anchor[name]
            predictions["retrieval"][name] = donors[name]

    args.out.mkdir(parents=True, exist_ok=True)
    for name, predictions_by_id in predictions.items():
        save_archive(args.out / f"{name}.npz", predictions_by_id)
    manifest = {"data": cfg["data"]["name"], "split": "val", "checkpoint": str(args.checkpoints),
                "start_time": args.time, "donor_gain": args.donor_gain,
                "donor_channels": args.channels, "steps": args.steps, "nfe": args.steps,
                "anchors": str(args.anchor), "train_retrieval": str(args.donors),
                "ids_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
                "n": len(keys), "mismatched_donor_owner": shifted}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(keys)} clips, {len(variants)} archives: {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--donors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--donor-gain", type=float, default=1.)
    parser.add_argument("--channels", choices=("all", "proximal"), default="all")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cohort-seed", type=int, default=22)
    args = parser.parse_args()
    if (not 0 < args.time < 1 or not 0 < args.donor_gain <= 1 or
            min(args.steps, args.batch_size) < 1 or args.limit < 0):
        parser.error("require time in (0,1), gain in (0,1], positive steps/batch-size and non-negative limit")
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
