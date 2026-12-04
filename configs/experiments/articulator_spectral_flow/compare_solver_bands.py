"""Swap slow or fast motion between paired three- and five-step generations."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from methods.articulator_spectral_flow.method import BENCHMARK_DATASETS, LANGUAGES
from methods.articulator_spectral_flow.representation import PART_CHANNELS, PoseCodec, load_hand_offset
from methods.articulator_spectral_flow.spectral import SpectralGrid
from slp.config import compose
from slp.data.sign_smplx import load_sign_smplx_split, load_stats
from slp.evaluation.smplx_fk import smplx_dir

from .compare_dev import index_unique, read_archive
from .retrieval_warmstart import save_archive

MANUAL_CHANNELS = tuple(channel for group in PART_CHANNELS[3:7] for channel in group)
PROXIMAL_CHANNELS = tuple(channel for group in PART_CHANNELS[:3] for channel in group)


def band_swaps(short, long, grid, *, partition="basic"):
    delta = (long - short).masked_fill(~grid.mask[..., None], 0)
    _, high_delta = grid.split(delta)
    low_delta = delta - high_delta
    manual = short.new_zeros(short.shape[-1])
    manual[list(MANUAL_CHANNELS)] = 1
    if partition == "dc":
        dc = (delta.sum(1, keepdim=True) / grid.lengths[:, None, None]).expand_as(delta)
        dc = dc.masked_fill(~grid.mask[..., None], 0)
        dynamic = low_delta - dc
        proximal = short.new_zeros(short.shape[-1])
        proximal[list(PROXIMAL_CHANNELS)] = 1
        return {
            "euler5_dc": short + dc,
            "euler5_dynamic_low": short + dynamic,
            "euler5_manual_dc": short + dc * manual,
            "euler5_manual_dynamic_low": short + dynamic * manual,
            "euler5_proximal_dynamic_low": short + dynamic * proximal,
        }
    if partition != "basic":
        raise ValueError(f"unknown solver band partition {partition}")
    return {"euler5_low": short + low_delta, "euler5_high": short + high_delta,
            "euler5_manual_low": short + low_delta * manual, "midpoint_pose": short + .5 * delta}


@torch.no_grad()
def compare(args):
    cfg = compose("articulator_spectral_flow", args.data, [])
    dev = load_sign_smplx_split(cfg, "val")
    ids = index_unique([row["name"] for row in dev.inputs])
    short = read_archive(args.short, ids.keys(), allow_subset=False)
    long = read_archive(args.long, ids.keys(), allow_subset=False)
    keys = list(ids)
    if any(len(short[name]) != len(long[name]) for name in keys):
        raise ValueError("solver-band comparison requires identical predicted frame counts")
    fps = LANGUAGES[cfg["data"]["source"]][1]
    pose = PoseCodec(*load_stats(cfg["data"]["stats"]), load_hand_offset(smplx_dir()))
    results = {}
    for offset in range(0, len(keys), args.batch_size):
        names = keys[offset:offset + args.batch_size]
        lengths = torch.tensor([len(short[name]) for name in names])
        short_batch = pad_sequence([torch.from_numpy(short[n]) for n in names], batch_first=True)
        long_batch = pad_sequence([torch.from_numpy(long[n]) for n in names], batch_first=True)
        grid = SpectralGrid(lengths, short_batch.shape[1], torch.full((len(names),), fps), args.cutoff)
        variants = band_swaps(pose.encode(short_batch), pose.encode(long_batch), grid, partition=args.partition)
        for variant, values in variants.items():
            predictions = pose.decode(values).numpy()
            bank = results.setdefault(variant, {})
            bank.update({key: predictions[i, :length].copy() for i, (key, length) in
                         enumerate(zip(names, lengths.tolist(), strict=True))})

    args.out.mkdir(parents=True, exist_ok=True)
    for label, archive in results.items():
        save_archive(args.out / f"{label}.npz", archive)
    manifest = {"data": args.data, "split": "val", "n": len(keys),
                "clip_ids_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
                "cutoff_hz": args.cutoff, "fps_assumed": fps,
                "short_archive": str(args.short.resolve()), "long_archive": str(args.long.resolve()),
                "nfe_combined": 8, "partition": args.partition, "variants": list(results)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(keys)} common dev clips, {len(results)} swaps: {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=BENCHMARK_DATASETS, required=True)
    parser.add_argument("--short", type=Path, required=True)
    parser.add_argument("--long", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cutoff", type=float, default=3.)
    parser.add_argument("--partition", choices=("basic", "dc"), default="basic")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if not 0 < args.cutoff < 12 or args.batch_size < 1:
        parser.error("require 0 < cutoff < 12 and a positive batch size")
    torch.set_num_threads(1)
    compare(args)


if __name__ == "__main__":
    main()
