"""Intervene on the second hand step with held-out real or mismatched midpoint shifts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_receiver_slot_flow import HINT, SIGMA, pose_chart
from configs.experiments.morae_slp.pilot_segmental_grounding import partition
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from configs.experiments.morae_slp.probe_repeat_masked_variation import different_caption_permutation
from methods.morae_slp.receiver_slot_flow import (
    PROXIMAL,
    ReceiverSlotFlow,
    apply,
    bounds_from_logits,
    hand_chart,
    relative,
    slot_hint,
    write_chart,
)
from methods.morae_slp.rollout_hand import aligned_hand_mse
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.fingertip_fk import SigningEndpointLoss


def rms(x):
    return x.flatten(1).square().mean(-1).sqrt()


def per_clip(first, prediction, data, rig, stats, frames, target):
    source = data["coarse"]
    joints = 100 * rig.hands(write_chart(source[:, frames], prediction[:, frames], stats))
    delta = relative(target, prediction).square()
    truth = data["reference_hands"]
    pa = (aligned_hand_mse(joints, truth) + 1e-8).sqrt().mean((1, 2))
    geo = .45 * delta[:, :, :2].mean((1, 2, 3)) + .55 * delta[:, :, 2:].mean((1, 2, 3))
    change = rms(relative(prediction, first))
    return torch.stack((geo, pa, change), dim=-1).cpu().numpy()


@torch.inference_mode()
def measure(field, field_data, atlas, rig, stats, frames, negative):
    q = hand_chart(field_data["coarse"], stats)
    true = hand_chart(field_data["target"], stats)
    labels = field_data["words"]
    donors = field_data["donors"]
    valid = bounds_from_logits(torch.zeros_like(labels, dtype=torch.float32), labels > 0)
    context, _ = field.place(field_data["coarse"][..., PROXIMAL], labels)
    hint, support = slot_hint(q, atlas[donors].float(), valid, donors > 0)
    hint *= HINT
    g = torch.Generator(device=q.device).manual_seed(825)
    initial = hint + SIGMA * support[..., None, None] * torch.randn(hint.shape, device=q.device, generator=g)
    t0 = initial.new_zeros(len(q))
    first = field.endpoint_prediction(q, initial, hint, support, context, t0)
    halfway = initial.lerp(first, .5)
    correct_step = relative(true, q) * (support[..., None, None] > 0.)
    shift = .5 * (correct_step - first)
    scrambled = shift[negative] * (support[..., None, None] > 0.)
    scale = rms(shift) / rms(scrambled).clamp_min(1e-8)
    scrambled = scrambled * scale.clamp(max=4.)[:, None, None, None]
    states = {"generated": halfway, "oracle": halfway + shift, "mismatched": halfway + scrambled}
    result = {}
    first_pose = apply(q, first)
    result["first"] = per_clip(first_pose, first_pose, field_data, rig, stats, frames, true)
    for name, state in states.items():
        last = field.endpoint_prediction(q, state, hint, support, context, t0 + .5)
        pose = apply(q, last)
        result[name] = per_clip(first_pose, pose, field_data, rig, stats, frames, true)
    return result, torch.stack((rms(shift), rms(scrambled)), dim=-1).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, choices=("phoenix", "csl"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    train = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    bank = torch.load(args.cache / "fit.pt", weights_only=True, mmap=True)
    library = torch.load(args.cache / "atlas.pt", weights_only=True, mmap=True)
    _, known = partition(bank["names"], train.inputs, val.inputs)
    ids = np.random.default_rng(733).choice(known, min(len(known), 240), replace=False)
    lookup = {r["name"]: r for r in train.inputs}
    items = [lookup[bank["names"][i]] for i in ids]
    stats = tuple(torch.as_tensor(q, device=device) for q in standard_pose())
    rig = SigningEndpointLoss(None, full_hands=True).to(device)
    atlas = pose_chart(library["poses"].to(device), stats).half()
    data = {k: bank[k][ids].to(device) for k in ("words", "donors", "coarse", "target")}
    data["coarse"], data["target"] = (data[k].float() for k in ("coarse", "target"))
    frames = torch.linspace(1, data["coarse"].shape[1] - 2, 16, device=device).round().long()
    with torch.inference_mode():
        ref = [100 * rig.hands(block[:, frames]) for block in data["target"].split(24)]
        data["reference_hands"] = torch.cat(ref)
    report = {"data": args.data, "clips": len(ids), "scope": "held-out train calibration captions",
              "columns": ["weighted_rotation_mse", "aligned_hand_rms_cm", "output_change_from_first_rad"],
              "weights": [str(x) for x in args.weights], "arms": {}}
    for path in args.weights:
        m = ReceiverSlotFlow(max(library["vocab"].values()) + 1).to(device).eval()
        m.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        variants, shifts = [], []
        for ix in torch.arange(len(ids), device=device).split(24):
            names = [items[i]["gloss"] for i in ix.tolist()]
            negative = different_caption_permutation(names, list(range(len(names))))
            x, d = measure(m, {k: v[ix] for k, v in data.items()}, atlas, rig, stats, frames, negative)
            variants.append(x)
            shifts.append(d)
        a = {k: np.concatenate([v[k] for v in variants]) for k in variants[0]}
        report["arms"][path.stem] = {
            "mean_shift_rms_rad": np.concatenate(shifts).mean(0).tolist(),
            "values": {k: v.mean(0).tolist() for k, v in a.items()},
            "comparisons": {f"{k}_minus_generated": paired_intervals(a[k] - a["generated"], items)
                            for k in ("first", "oracle", "mismatched")},
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print({n: v["values"] for n, v in report["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()
