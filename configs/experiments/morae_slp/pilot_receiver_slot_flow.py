"""Compare reference-conditioned and out-of-fold-conditioned clock/hand flows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, geometry, joint_data
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, sample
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
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split

HINT = .70
SIGMA = .05
NFE = 2


@torch.no_grad()
def pose_chart(pose, stats):
    return torch.cat([hand_chart(x.float(), stats) for x in pose.split(512)])


def group_error(error):
    return .45 * error[..., :2, :].mean() + .55 * error[..., 2:, :].mean()


def clock_loss(pred, target, words):
    live = words != 0
    interior = live[:, 1:]
    error = (pred[:, 1:-1] - target[:, 1:-1]).abs()
    return (error * interior).sum() / interior.sum().clamp_min(1)


def fit(args, data, atlas, stats, source, *, auxiliary=None):
    torch.manual_seed(1627)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    field = ReceiverSlotFlow(args.vocabulary).to(device)
    rng = torch.Generator(device=device).manual_seed(914)
    opt = torch.optim.AdamW(field.parameters(), lr=3e-4, weight_decay=.015,
                            fused=device.type == "cuda")
    hand = pose_chart(data["coarse"], stats)
    goal = pose_chart(data["target"], stats)
    x_ref = data["target"] if source == "real" else data["coarse"]
    target_residual = relative(goal, hand)
    target_steps = relative(goal[:, 1:], goal[:, :-1])
    for k in range(args.updates):
        index = torch.randint(len(x_ref), (args.batch,), device=device, generator=rng)
        q, target = hand[index], target_residual[index]
        p = x_ref[index][..., PROXIMAL].float()
        mask = data["words"][index] != 0
        lose = torch.rand(mask.shape, device=device, generator=rng) < .12
        words = torch.where(mask & lose, 1, data["words"][index])
        donor = data["donors"][index] * ~lose
        replacement = torch.roll(donor, 1, dims=0)
        corrupt = (torch.rand(mask.shape, device=device, generator=rng) < .08) & (donor != 0)
        donor = torch.where(corrupt & (replacement != 0), replacement, donor)
        blend = torch.rand((len(q),), device=device, generator=rng)
        p_clock = torch.rand((len(q),), device=device, generator=rng) < .15
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h, inferred = field.place(p, words, p_clock)
        uniform = bounds_from_logits(torch.zeros_like(words, dtype=torch.float32), mask)
        bounds = torch.where((blend < .70)[:, None], inferred, uniform)
        raw, support = slot_hint(q, atlas[donor].float(), bounds, donor > 0)
        hint = HINT * raw
        t = torch.rand(len(q), device=device, generator=rng)
        t = torch.where(t < .25, 0., torch.where(t < .5, .5, 2 * t - 1.))
        eps = torch.randn(target.shape, device=device, generator=rng)
        weight = support[..., None, None]
        state = torch.lerp(hint + SIGMA * weight * eps,
                           target * (weight > 0), t[:, None, None, None])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = field.endpoint_prediction(q, state, hint, support, h, t)
        tuned = apply(q, pred)
        dynamics = relative(tuned[:, 1:], tuned[:, :-1])
        geo = group_error(relative(goal[index], tuned).square())
        vel = group_error((dynamics - target_steps[index]).square())
        temporal = clock_loss(inferred, data["bounds"][index], words)
        loss = geo + .5 * vel + .45 * temporal
        if auxiliary is not None:
            loss = loss + auxiliary(data["coarse"][index].float(), tuned, data["target"][index].float(),
                                    data["words"][index], data["bounds"][index])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(field.parameters(), 1.)
        opt.step()
        if (k + 1) % 300 == 0 or k + 1 == args.updates:
            print(source, k + 1, "pose, velocity, clock", [round(y.item(), 5)
                                                          for y in (geo, vel, temporal)], flush=True)
    return field.eval()


@torch.no_grad()
def inspect_clock(field, data, rows, device):
    words = data["known"]["words"].to(device)
    recv = data["source"][data["known_ids"]].to(device).float()[..., PROXIMAL]
    truth = data["bounds"].to(device)
    uniform = bounds_from_logits(torch.zeros_like(words, dtype=torch.float32), words > 0)
    values = []
    for blank in (False, True):
        x = [field.place(p, w, torch.full((len(w),), blank, device=device))[1]
             for p, w in zip(recv.split(64), words.split(64), strict=True)]
        values.append(torch.cat(x))
    boundary_valid = words[:, 1:] > 0
    ticks = (torch.arange(FRAMES, device=device) + .5) / FRAMES
    truth_slots = (truth[:, None, 1:-1] <= ticks[None, :, None]).sum(-1)
    results = {}
    paired = {}
    for name, v in zip(("uniform", "model", "no_receiver"), (uniform, *values), strict=True):
        abs_diff = ((v[:, 1:-1] - truth[:, 1:-1]).abs() * boundary_valid).sum(-1)
        mae = 100. * abs_diff / boundary_valid.sum(-1).clamp_min(1)
        ids = (v[:, None, 1:-1] <= ticks[None, :, None]).sum(-1)
        accuracy = (truth_slots == ids).float().mean(-1)
        score = torch.stack((mae, accuracy), dim=1).cpu().numpy()
        paired[name] = score
        results[name] = score.mean(0).tolist()
    return {"n": len(words), "columns": ["boundary_mae_pct", "occurrence_accuracy"],
            "arms": results, "model_vs_uniform": paired_intervals(
                paired["model"] - paired["uniform"], rows),
            "receiver_vs_no_receiver": paired_intervals(
                paired["model"] - paired["no_receiver"], rows)}


@torch.inference_mode()
def generate(field, data, index, atlas, stats, *, fixed, raw, hide_clock=False, steps=NFE):
    if steps < 1:
        raise ValueError("Expected at least one hand step")
    result = []
    dev = atlas.device
    rng = torch.Generator(device=dev).manual_seed(825)
    for ids in index.split(36):
        x = data["source"][ids].to(dev).float()
        words = data["predicted"]["words"][ids].to(dev)
        donor = data["predicted"]["donors"][ids].to(dev)
        q = hand_chart(x, stats)
        hidden = torch.ones(len(x), device=dev, dtype=torch.bool) if hide_clock else None
        h, learned = None, None
        if not raw or not fixed:
            h, learned = field.place(x[..., PROXIMAL], words, hidden)
        pos = bounds_from_logits(torch.zeros_like(words, dtype=torch.float32), words > 0) if fixed else learned
        val, support = slot_hint(q, atlas[donor].float(), pos, donor > 0)
        hint = HINT * val
        if raw:
            state = hint
        else:
            epsilon = torch.randn(hint.shape, device=dev, generator=rng)
            state = hint + SIGMA * support[..., None, None] * epsilon
            for step in range(steps):
                tick = x.new_full((len(x),), step / steps)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    endpoint = field.endpoint_prediction(q, state, hint, support, h, tick)
                state = torch.lerp(state, endpoint, 1. / (steps - step))
        result.append(state.cpu().numpy())
    return np.concatenate(result)


@torch.inference_mode()
def native_motion(raw, delta, stats):
    poses = []
    device = stats[0].device
    for p, r in zip(raw, delta, strict=True):
        original = torch.as_tensor(p, device=device)
        a = sample(r.reshape(FRAMES, -1), np.linspace(0, FRAMES - 1, len(p)))
        res = torch.as_tensor(a, device=device, dtype=original.dtype).unflatten(-1, (32, 3))
        poses.append(write_chart(original, apply(hand_chart(original, stats), res),
                                 stats).cpu().numpy())
    return poses


def score(args, name, rows, motions, refs, ref_speed, base, output, results):
    poses = joint_data(motions)
    values = geometry(poses, refs)
    numbers = np.stack(list(values.values()), axis=-1)
    row = {"scores": {k: float(v.mean()) for k, v in values.items()},
           "speed_ratios": (dynamics_of(poses) / ref_speed).tolist()}
    if base is not None:
        row["vs_base"] = paired_intervals(numbers - base, rows)
    results["arms"][name] = row
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "generation.npz", **{
        row["name"]: p for row, p in zip(rows, motions, strict=True)
    })
    np.save(folder / "metrics.npy", numbers)
    (output / "scores.json").write_text(json.dumps(results, indent=2) + "\n")
    print(output.name, name, row["scores"], flush=True)
    return numbers


def evaluate(args, split, inputs, source_kind, archive, fields, atlas, stats):
    selected = np.arange(len(split.inputs))
    if args.clips and len(selected) > args.clips:
        selected = np.sort(np.random.default_rng(6546).choice(selected, args.clips, replace=False))
    rows = [split.inputs[i] for i in selected]
    with np.load(archive, allow_pickle=False) as file:
        raw = [file[r["name"] if r["name"] in file else r["name"].replace("/", "__")] for r in rows]
    refs = joint_data([split.targets[i] for i in selected])
    speed = dynamics_of(refs)
    out = args.output / source_kind
    out.mkdir(parents=True, exist_ok=True)
    summary = {"data": args.data, "clips": len(rows), "split": "dev", "updates": args.updates,
               "coarse_nfe": 3 if source_kind == "coarse" else 5, "residual_nfe": NFE,
               "speed_columns": ["body_speed", "body_acceleration", "hand_speed", "hand_acceleration"],
               "arms": {}}
    base = score(args, "base", rows, raw, refs, speed, None, out, summary)
    index = torch.tensor(selected, dtype=torch.long)
    variants = {"raw_uniform": ("oof", True, True), "raw_clock": ("oof", False, True),
                "oof_uniform": ("oof", True, False), "oof_joint": ("oof", False, False),
                "real_joint": ("real", False, False)}
    compared = {}
    for name, (key, fixed, direct) in variants.items():
        delta = generate(fields[key], inputs, index, atlas, stats, fixed=fixed, raw=direct)
        poses = native_motion(raw, delta, stats)
        compared[name] = score(args, name, rows, poses, refs, speed, base, out, summary)
    summary["comparisons"] = {f"{a}_vs_{b}": paired_intervals(compared[a] - compared[b], rows)
                              for a, b in (("raw_clock", "raw_uniform"),
                                           ("oof_joint", "oof_uniform"),
                                           ("oof_joint", "raw_clock"),
                                           ("oof_joint", "real_joint"))}
    summary["columns"] = list(summary["arms"]["base"]["scores"])
    (out / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=("phoenix", "csl"), required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=1800)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--clips", type=int, default=160)
    p.add_argument("--evaluate", choices=("v3", "coarse"), nargs="+", default=["v3", "coarse"])
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    dev = load_sign_smplx_split(cfg, "val")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.cache / "data.json").read_text())
    docs = torch.load(args.cache / "atlas.pt", map_location="cpu", weights_only=True)
    data = torch.load(args.cache / "fit.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.cache / "dev.pt", map_location="cpu", weights_only=True)
    args.vocabulary = max(docs["vocab"].values()) + 1
    for receiver in val.values():
        if receiver["predicted"]["names"] != [r["name"] for r in dev.inputs]:
            raise ValueError("Inference cache does not match official validation IDs")
    stats = tuple(torch.as_tensor(x, device=device) for x in standard_pose())
    atlas = torch.cat([pose_chart(p.to(device), stats).half() for p in docs["poses"].split(512)])
    data = {k: v.to(device) for k, v in data.items() if torch.is_tensor(v)}
    del docs
    fields = {}
    clock = {}
    for name in ("oof", "real"):
        field = fit(args, data, atlas, stats, name)
        fields[name] = field
        torch.save({"vocab": args.vocabulary, "field": field.state_dict(),
                    "data": args.data}, args.output / f"{name}.pt")
        clock[name] = {
            k: inspect_clock(field, v, [dev.inputs[i] for i in v["known_ids"]], device)
            for k, v in val.items()
        }
        (args.output / "clock.json").write_text(json.dumps(clock, indent=2) + "\n")
        print(name, "clock", {k: v["arms"] for k, v in clock[name].items()}, flush=True)
    for tag in args.evaluate:
        archive = Path(metadata[f"{tag}_dev"])
        evaluate(args, dev, val[tag], tag, archive, fields, atlas, stats)


if __name__ == "__main__":
    main()
