"""Separate mask anatomy, temporal variation, and the target of hand SSL."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.diagnose_generation import group
from configs.experiments.morae_slp.pilot_ssl_hand_masks import (
    ENCODER, ci, encode, fit_codec, fit_flow, generate, log_step, reconstruct, schedule,
    step_optimizer, write_json,
)
from configs.experiments.morae_slp.wrist_chart_pilot import batch_pose, feature_parents
from configs.experiments.morae_slp.pilot_ssl_flow_data_budget import read, score
from methods.morae_slp.jepa import SignJEPA
from methods.morae_slp.layers import masked_mean
from methods.morae_slp.stages import atomic_save
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import soke_kinematics
from slp.evaluation.smplx_fk import default_fk

RECIPES = {
    "joint_static": ("joint", False, "pose"),
    "joint_dynamic": ("joint", True, "pose"),
    "hand_static": ("hand", False, "pose"),
    "hand_dynamic": ("hand", True, "pose"),
    "hand_dynamic_full_target": ("hand", True, "full"),
    "hand_dynamic_mask_residual": ("hand", True, "residual"),
}


def make_mask(pose, anatomy, dynamic, span, rng):
    batch, frames = pose.shape[:2]
    device = pose.device
    if dynamic:
        offset = torch.randint(span, (batch, 1), device=device, generator=rng)
        time = (torch.arange(frames, device=device)[None] + offset) // span
        blocks = 1 + (frames + span - 2) // span
    else:
        time = torch.zeros((batch, frames), dtype=torch.long, device=device)
        blocks = 1
    if anatomy == "hand":
        side = torch.randint(2, (batch, blocks), device=device, generator=rng)
        joint_side = torch.arange(30, device=device) // 15
        selected = side[..., None] == joint_side
    else:
        ranking = torch.rand((batch, blocks, 30), device=device, generator=rng).argsort(dim=-1)
        selected = ranking < 15
    fingers = selected.gather(1, time[..., None].expand(-1, -1, 30))
    hidden = torch.zeros_like(pose, dtype=torch.bool)
    hidden[..., 30:120] = fingers.repeat_interleave(3, dim=-1)
    return hidden


def mask_inputs(model, clean, hidden):
    previous = F.pad(hidden[:, :-1], (0, 0, 1, 0), value=False)
    hide = torch.cat((hidden, hidden | previous), dim=-1)
    return torch.where(hide, model.mask_value, clean)


def time_shortcut(clips, span):
    """Held-out interpolation using only visible values of the same channel."""
    result = {}
    for arm, (anatomy, dynamic, target) in RECIPES.items():
        if target != "pose":
            continue
        rng = torch.Generator().manual_seed(419)
        clip_rows = []
        for clip in clips:
            pose = torch.from_numpy(np.asarray(clip))
            hidden = make_mask(pose[None], anatomy, dynamic, span, rng)[0, :, 30:120].numpy()
            hand = np.asarray(clip)[:, 30:120]
            frame = np.arange(len(clip))[:, None]
            left = np.maximum.accumulate(np.where(hidden, -1, frame), axis=0)
            right = np.minimum.accumulate(np.where(hidden, len(clip), frame)[::-1], axis=0)[::-1]
            has_left, has_right = left >= 0, right < len(clip)
            in_between = has_left & has_right
            a = np.take_along_axis(hand, left.clip(0), axis=0)
            b = np.take_along_axis(hand, right.clip(max=len(clip) - 1), axis=0)
            alpha = (frame - left) / np.maximum(right - left, 1)
            estimate = np.where(in_between, a + alpha * (b - a),
                                np.where(has_left, a, np.where(has_right, b, 0.)))
            clip_rows.append((float(np.square(hand[hidden]).mean()),
                              float(np.square((estimate - hand)[hidden]).mean()),
                              float(in_between[hidden].mean()),
                              float((has_left | has_right)[hidden].mean())))
        neutral, interpolation, interior, reachable = np.mean(clip_rows, axis=0)
        result[arm] = {"neutral_mse": float(neutral), "interpolation_mse": float(interpolation),
                       "masked_fraction_with_two_neighbors": float(interior),
                       "masked_fraction_with_any_neighbor": float(reachable)}
    return result


def normalized_feature(encoder, sequence, keep):
    y, _ = encoder(sequence, keep)
    return F.layer_norm(y.float(), (y.shape[-1],))


def pretrain(data, arm, args):
    anatomy, dynamic, objective = RECIPES[arm]
    torch.manual_seed(args.seed)
    rng = torch.Generator(device="cuda").manual_seed(args.seed + 17)
    model = SignJEPA(**ENCODER, pred_width=128, pred_depth=1, pred_heads=4).cuda()
    # Both heads see the same encoder and predictor with identical initialization.
    model.predictor.out = nn.Identity()
    pose_head = nn.Linear(128, 133, device="cuda")
    auxiliary_head = nn.Linear(128, 128, device="cuda")
    trainable = nn.ModuleList([model, pose_head, auxiliary_head])
    optimizer = torch.optim.AdamW(trainable.parameters(), fused=True, lr=5e-4)
    start = time.monotonic()
    for i, ids in zip(range(args.pre), schedule(data, args.batch, args.seed), strict=False):
        pose, keep = batch_pose(data, ids, "cuda")
        hidden = make_mask(pose, anatomy, dynamic, args.span, rng)
        clean = model.inputs(pose, keep.sum(1))
        masked = mask_inputs(model, clean, hidden)
        support = hidden & keep[..., None]
        with torch.autocast("cuda", torch.bfloat16):
            feature, _ = model.online(masked, keep)
            predicted = model.predictor(feature, keep)
            error = (pose_head(predicted).float() - pose).square()
            pose_loss = (error * support).sum() / support.sum()
            auxiliary = pose_loss.new_zeros(())
            spread = None
            if objective != "pose":
                with torch.no_grad():
                    target = normalized_feature(model.teacher, clean, keep)
                    if objective == "residual":
                        # A paired clean/masked intervention removes target content
                        # that the teacher already sees with the hand channels hidden.
                        target = target - normalized_feature(model.teacher, masked, keep)
                        rms = masked_mean(target.square(), keep).sqrt().clamp_min(.1)
                        target = target / rms
                    if (i + 1) % 500 == 0 or i + 1 == args.pre:
                        spread = float(target[keep].std(0).mean())
                estimate = auxiliary_head(predicted).float()
                auxiliary = masked_mean(F.smooth_l1_loss(estimate, target, reduction="none"), keep)
            loss = pose_loss + args.aux_weight * auxiliary
        step_optimizer(loss, trainable, optimizer, i, args.pre, 5e-4)
        model.update_teacher(.99)
        if (i + 1) % 500 == 0 or i + 1 == args.pre:
            log_step(arm, "pre", i, args.pre, loss, start, pose=float(pose_loss.detach()),
                     auxiliary=float(auxiliary.detach()), target_std=spread)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--span", type=int, default=16)
    parser.add_argument("--aux-weight", type=float, default=.25)
    parser.add_argument("--arms", nargs="+", choices=tuple(RECIPES), default=list(RECIPES))
    args = parser.parse_args()
    if args.span < 2 or args.seed < 0 or not 0 < args.aux_weight < 1:
        parser.error("Require span >= 2, seed >= 0, and an auxiliary weight in (0, 1)")
    if len(set(args.arms)) != len(args.arms):
        parser.error("Use each arm at most once")
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    plan = read(args.reference / "plan.json")
    cfg = load_yaml(Path(plan["source"]) / "config.yaml")
    args.pre, args.codec, args.flow, args.batch = [plan[k] for k in ("pre", "codec", "flow", "batch")]
    train, dev = [load_sign_smplx_split(cfg, k) for k in ("train", "val")]
    truth_lookup = {row["name"]: (row, pose) for row, pose in zip(dev.inputs, dev.targets, strict=True)}
    rows, truth = zip(*(truth_lookup[name] for name in plan["ids"]), strict=True)
    groups = [group("phoenix", row["name"]) for row in rows]
    train_text, dev_text, lengths, swaps, _, _ = torch.load(args.cache, weights_only=True,
                                                             map_location="cpu")
    swaps_ref = read(args.reference / "caption_swaps.json")
    if (len(train_text) != len(train.inputs) or len(dev_text) != len(rows)
            or swaps_ref["indices"] != swaps or swaps_ref["lengths"] != lengths):
        raise ValueError("Frozen text, lengths, and the reference plan disagree")
    data = [torch.from_numpy(x) for x in train.targets]
    fk = default_fk("cuda")
    mean = fk.layer.pose_mean[36:159].detach().float()
    parents = feature_parents(fk.layer)
    ref_speed = soke_kinematics(truth)["hand_speed"].mean()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"seed": args.seed, "reference": str(args.reference), "ids": plan["ids"],
              "span_frames": args.span, "aux_weight": args.aux_weight,
              "updates": {key: getattr(args, key) for key in ("pre", "codec", "flow")},
              "batch": args.batch, "arms": {}, "paired": {}}
    report["time_shortcut"] = time_shortcut(truth, args.span)
    write_json(args.output / "results.json", report)
    per_arm = {}
    for arm in args.arms:
        print(f"START {arm}", flush=True)
        teacher = pretrain(data, arm, args)
        codec = fit_codec(data, arm, args, teacher)
        del teacher
        latent = encode(data, codec, calibrate=True)
        model = fit_flow(latent, train_text, arm, args)
        del latent
        atomic_save({"codec": codec.state_dict(), "flow": model.state_dict()}, args.output / f"{arm}.pt")
        pred = generate(codec, model, dev_text, rows, lengths, args, list(range(len(rows))))
        wrong = generate(codec, model, dev_text, rows, lengths, args, swaps)
        with_ids = dict(zip(plan["ids"], pred, strict=True))
        np.savez_compressed(args.output / f"{arm}_predictions.npz", **with_ids)
        per_arm[arm], report["arms"][arm] = score(pred, wrong, truth, fk, mean, parents, groups, ref_speed)
        clean_recon = reconstruct(codec, truth)
        for name, sl in (("fingers", slice(30, 120)), ("wrist", slice(24, 30))):
            values = np.array([np.square(x[:, sl] - y[:, sl]).mean()
                               for x, y in zip(clean_recon, truth, strict=True)])
            key = f"reconstruction_mse_{name}"
            per_arm[arm][key] = values
            report["arms"][arm][key] = float(values.mean())
        np.savez_compressed(args.output / f"{arm}_scores.npz", **per_arm[arm])
        print(arm, report["arms"][arm], flush=True)
        del codec, model
        for name, a, b in (("hand_anatomy_static", "hand_static", "joint_static"),
                            ("hand_anatomy_dynamic", "hand_dynamic", "joint_dynamic"),
                            ("time_varying_joint", "joint_dynamic", "joint_static"),
                            ("time_varying_hand", "hand_dynamic", "hand_static"),
                            ("full_objective", "hand_dynamic_full_target", "hand_dynamic"),
                            ("mask_residual", "hand_dynamic_mask_residual", "hand_dynamic"),
                            ("residual_vs_full", "hand_dynamic_mask_residual", "hand_dynamic_full_target")):
            if a in per_arm and b in per_arm:
                report["paired"][name] = {k: ci(v - per_arm[b][k], groups) for k, v in per_arm[a].items()}
        if {"hand_static", "hand_dynamic", "joint_static", "joint_dynamic"} <= per_arm.keys():
            static_hand, dynamic_hand, static_joint, dynamic_joint = (
                per_arm[tag] for tag in ("hand_static", "hand_dynamic", "joint_static", "joint_dynamic")
            )
            report["paired"]["anatomy_by_time"] = {
                key: ci(dynamic_hand[key] - static_hand[key] - dynamic_joint[key] + static_joint[key], groups)
                for key in static_hand
            }
        write_json(args.output / "results.json", report)


if __name__ == "__main__":
    main()
