"""Intervene on caption text while fixing Gaussian noise and predicted clip length."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from configs.experiments.morae_slp.score_completion_bt import caption_pairs
from methods.articulator_spectral_flow.method import Method
from methods.articulator_spectral_flow.representation import PART_JOINTS
from methods.articulator_spectral_flow.spectral import SpectralGrid
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split

PARTS = ("neck_head", "left_arm", "right_arm", "left_wrist", "right_wrist",
         "left_hand", "right_hand", "jaw")


def average(x, valid):
    return (x * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)


def intervention_stats(method, left, right, lengths, fps):
    ref = method.codec.physical_columns(left)
    alt = method.codec.physical_columns(right)
    grid = SpectralGrid(lengths, ref.shape[1], fps, method.hparams["flow"]["cutoff_hz"])
    mask = grid.mask
    delta = (alt - ref).masked_fill(~mask[..., None], 0)
    _, high = grid.split(delta)
    a, b = (method.codec.rotations(method.codec.encode(x)) for x in (left, right))
    relative = a.transpose(-1, -2) @ b
    trace = relative.diagonal(dim1=-1, dim2=-2).sum(-1)
    skew = relative - relative.transpose(-1, -2)
    sine = torch.linalg.vector_norm(
        torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), dim=-1),
        dim=-1,
    )
    angle = torch.rad2deg(torch.atan2(sine, trace - 1))
    angle = average(angle, mask)
    result = {}
    for name, joints in zip(PARTS, PART_JOINTS, strict=True):
        channels = [joint * 6 + c for joint in joints for c in range(6)]
        total = delta[..., channels].square().sum((1, 2))
        high_power = high[..., channels].square().sum((1, 2))
        result[name] = {
            "rotation_deg": angle[..., list(joints)].mean(-1).tolist(),
            "delta_high_fraction": (high_power / total.clamp_min(1e-8)).tolist(),
        }
    result["expression"] = {"rms_difference": average(delta[..., -10:].square(), mask)
                            .mean(-1).sqrt().tolist()}
    return result


@torch.no_grad()
def probe(method, rows, lengths_for_matching, batch_size, limit, output):
    pairs = caption_pairs(rows, lengths_for_matching)
    if not pairs:
        raise ValueError("no pairs of distinct captions close in duration")
    if limit:
        pairs = pairs[:limit]
    entries = [(i, j) for a, b in pairs for i, j in ((a, b), (b, a))]
    stats = {"swapped": {}, "resampled_noise": {}}
    preds = {"true": {}, "swapped": {}}
    role_pairs = []
    for start in range(0, len(entries), batch_size):
        batch = entries[start:start + batch_size]
        correct = [rows[i] for i, _ in batch]
        swapped = [{**row, "text": rows[j]["text"]} for row, (_, j) in zip(correct, batch, strict=True)]
        c, cm, predicted, fps = method._condition(correct)
        w, wm, _, _ = method._condition(swapped)
        lens = method._predicted_lengths(predicted)
        noise = method._noise(correct, lens, int(lens.max()))
        alternate_noise = method._noise([{**row, "name": row["name"] + "/probe_second_noise"}
                                         for row in correct], lens, int(lens.max()))
        start_true, arrival = method.prepare_start(noise, correct, lens, fps)
        start_swap, _ = method.prepare_start(noise, swapped, lens, fps)
        start_second, _ = method.prepare_start(alternate_noise, correct, lens, fps)
        target = method.sample_condition(c, cm, lens, fps, start_true, initial_time=arrival)
        changed = method.sample_condition(w, wm, lens, fps, start_swap, initial_time=arrival)
        repeated = method.sample_condition(c, cm, lens, fps, start_second, initial_time=arrival)
        for tag, alt in (("swapped", changed), ("resampled_noise", repeated)):
            for body, scores in intervention_stats(method, target, alt, lens, fps).items():
                for key, values in scores.items():
                    stats[tag].setdefault(body, {}).setdefault(key, []).extend(values)
        for k, (i, j) in enumerate(batch):
            pose_key = rows[i]["name"].replace("/", "__")
            preds["true"][pose_key] = target[k, :lens[k]].cpu().numpy()
            preds["swapped"][pose_key] = changed[k, :lens[k]].cpu().numpy()
            role_pairs.append([rows[i]["name"], rows[j]["name"]])

    report = {"caption_roles": role_pairs, "n_pairs": len(pairs),
              "sampler": method.hparams["sampler"],
              "mean": {k: {p: {m: float(np.mean(v)) for m, v in fields.items()}
                           for p, fields in parts.items()} for k, parts in stats.items()}}
    output.mkdir(parents=True, exist_ok=True)
    for key, poses in preds.items():
        np.savez_compressed(output / f"{key}.npz", **poses)
    (output / "intervention.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(output / "intervention.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--disable-retrieval", action="store_true")
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--detail-guidance", type=float)
    parser.add_argument("--guidance-steps", type=int)
    parser.add_argument("--time-grid-power", type=float)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="cap caption pairs")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit < 0:
        parser.error("batch size must be positive and limit non-negative")
    torch.set_num_threads(1)
    cfg = load_yaml(args.checkpoints.parent / "config.yaml")
    for key in ("steps", "guidance", "detail_guidance", "guidance_steps", "time_grid_power"):
        if (value := getattr(args, key)) is not None:
            cfg["method"]["sampler"][key] = value
    if args.disable_retrieval:
        cfg["method"]["sampler"]["use_retrieval"] = False
    split = load_sign_smplx_split(cfg, "val")
    method = Method(cfg, SimpleNamespace(seed=cfg["seed"]))
    method.load(args.checkpoints)
    # Reference lengths only define the pairing cohort. The actual intervention uses predicted lengths.
    reference_intervals = [range(len(split.targets[i])) for i in range(len(split.inputs))]
    probe(method, split.inputs, reference_intervals, args.batch_size, args.limit, args.out)


if __name__ == "__main__":
    main()
