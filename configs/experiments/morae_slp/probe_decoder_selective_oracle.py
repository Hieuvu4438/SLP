"""Calibrate train-only decoder subspaces and compare body-constrained oracle edits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, geometry, joint_data
from configs.experiments.morae_slp.prepare_rwth_timeline import load_v3
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from configs.experiments.morae_slp.probe_v3_latent_headroom import (
    BODY,
    average_per_clip,
    capture_latent,
    target_poses,
)
from methods.morae_slp.data import valid_frames
from methods.morae_slp.decoder_subspace import distance_signature, limit_rms, readout_basis
from methods.morae_slp.receiver_slot_flow import hand_chart, relative
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import soke_stats
from slp.fingertip_fk import SigningEndpointLoss


def batches(values, size, device):
    for start in range(0, len(values), size):
        rows = values[start:start + size]
        x = pad_sequence(rows, batch_first=True).to(device)
        n = torch.tensor([len(p) for p in rows], device=device)
        yield start, x, n, valid_frames(n, x.shape[1])


def physical_readouts(decoder, latent, n, stats):
    pose = decoder.decode_flow(latent, n)
    hands = hand_chart(pose, stats)
    # The derivative at the original wrist/hand chart is expressed in physical radians.
    tangent = relative(hands, hands.detach()).flatten(-2)
    hand = torch.cat((tangent[..., :6] * np.sqrt(0.5 / 6),
                      tangent[..., 6:] * np.sqrt(0.5 / 90)), dim=-1)
    return hand, pose[..., BODY] / np.sqrt(len(BODY))


def gram(decoder, latent, stats, device, seed):
    rng = torch.Generator(device=device).manual_seed(seed)
    dim = latent[0].shape[-1]
    moments = torch.zeros((2, dim, dim), device=device)
    total = 0
    for _, x, n, valid in batches(latent, 8, device):
        x = x.requires_grad_(True)
        outputs = physical_readouts(decoder, x, n, stats)
        total += valid.sum().item()
        for i, read in enumerate(outputs):
            for _ in range(5):
                w = torch.randint(2, read.shape, device=device, generator=rng) * 2 - 1
                pull = torch.autograd.grad((read * w * valid[..., None]).sum(), x,
                                           retain_graph=True)[0].detach()[valid]
                moments[i].add_(pull.T @ pull)
    return moments / (total * 5)


def hand_error(value, preferred, valid, stats):
    angles = relative(hand_chart(preferred, stats), hand_chart(value, stats)).square().flatten(-2)
    return (.5 * average_per_clip(angles[..., :6], valid)
            + .5 * average_per_clip(angles[..., 6:], valid))


def fingertip_shape(fk, pose):
    _, tip = fk.positions(pose)
    point = torch.cat((torch.zeros_like(tip[..., :1, :]), tip), dim=-2)
    return distance_signature(point).reshape(*pose.shape[:2], -1)


def optimise(decoder, original, latent, target, basis, stats, args, device, shape=None):
    poses, results = [], []
    for start, q, length, valid in batches(latent, 5, device):
        end = start + len(q)
        origin = pad_sequence([torch.from_numpy(x) for x in original[start:end]],
                              batch_first=True).to(device)
        truth = pad_sequence([torch.from_numpy(x) for x in target[start:end]],
                             batch_first=True).to(device)
        if shape:
            sampled = length[:, None] * (2 * torch.arange(12, device=device) + 1) // 24
            row = torch.arange(len(q), device=device)[:, None]
            shape_true = fingertip_shape(shape, truth[row, sampled])

        def aim(value):
            direct = hand_error(value, truth, valid, stats)
            if shape is None:
                return direct
            partial = fingertip_shape(shape, value[row, sampled])
            return .25 * direct + 2 * (partial - shape_true).square().mean((1, 2))

        coeff = q.new_zeros((*q.shape[:2], basis.shape[-1]), requires_grad=True)
        optim = torch.optim.Adam([coeff], lr=.025)
        initial = aim(origin)
        for _ in range(args.iterations):
            delta = coeff @ basis.T
            aimed = decoder.decode_flow(q + delta, length)
            e_hand = aim(aimed)
            e_body = average_per_clip((aimed[..., BODY] - origin[..., BODY]).square(), valid)
            loss = (e_hand + 6. * (e_body - args.body_rms**2).clamp_min(0.)
                    + .002 * average_per_clip(delta.square(), valid)).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            with torch.no_grad():
                # Basis is orthonormal. The full latent RMS stays comparable across rank.
                limit = args.radius * np.sqrt(q.shape[-1] / coeff.shape[-1])
                coeff.copy_(limit_rms(coeff, valid, limit))
        with torch.no_grad():
            d = coeff @ basis.T
            best_pose = origin.clone()
            best, body, size = initial.clone(), q.new_zeros(len(q)), q.new_zeros(len(q))
            # Select a feasible point on the candidate ray using the nonlinear decoder.
            for fraction in (1., .8, .6, .4, .3, .2, .1):
                step = fraction * d
                out = decoder.decode_flow(q + step, length)
                e = aim(out)
                drift = average_per_clip((out[..., BODY] - origin[..., BODY]).square(), valid).sqrt()
                use = (e < best) & (drift <= args.body_rms)
                best_pose[use], best[use], body[use] = out[use], e[use], drift[use]
                size[use] = average_per_clip(step.square(), valid).sqrt()[use]
            poses.extend(best_pose[i, :n].cpu().numpy().copy() for i, n in enumerate(length))
            results.extend(torch.stack((initial, best, body, size), dim=-1).cpu().numpy())
    return poses, np.asarray(results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v3", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--calibration", type=int, default=240)
    p.add_argument("--clips", type=int, default=48)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--iterations", type=int, default=32)
    p.add_argument("--body-rms", type=float, default=.035)
    p.add_argument("--radius", type=float, default=.20)
    p.add_argument("--precomputed", type=Path, help="Use an existing train-calibrated subspace")
    p.add_argument("--shape-objective", action="store_true")
    p.add_argument("--arms", choices=("random", "hand", "selective", "all"), nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    cfg, model = load_v3(args.v3, args.output)
    model.sampler.update(solver="euler", steps=5, cfg_scale=1., ensemble=1,
                         decoder="mean", temperature=args.temperature)
    train, dev = (load_sign_smplx_split(cfg, part) for part in ("train", "val"))
    rng = np.random.default_rng(7783)
    i_train = sorted(rng.choice(len(train.inputs), args.calibration, replace=False))
    i_dev = sorted(np.random.default_rng(921).choice(len(dev.inputs), args.clips, replace=False))
    rows = [dev.inputs[i] for i in i_dev]
    refs = [dev.targets[i] for i in i_dev]
    if args.precomputed is None:
        _, fit_latent = capture_latent(model, [train.inputs[i] for i in i_train])
    original, latent = capture_latent(model, rows)
    decoder, device = model.space, model.device
    del model
    stats = tuple(torch.as_tensor(a, device=device) for a in standard_pose())
    if args.precomputed is None:
        moments = gram(decoder, fit_latent, stats, device, 889)
        holdout = gram(decoder, latent, stats, device, 789)
    else:
        previously = json.loads(args.precomputed.with_name("scores.json").read_text())
        if (previously["source"] != str(args.v3) or previously["clips"] != args.clips
                or previously["calibration_train"] != args.calibration):
            raise ValueError("Existing subspace was calibrated for another checkpoint or cohort")
        prepared = torch.load(args.precomputed, weights_only=True, map_location=device)
        moments, holdout = [prepared[key] for key in ("moments", "heldout_moments")]
    hand, body = moments
    rank = args.rank
    if not 1 <= rank <= len(hand):
        p.error("--rank must be within the latent dimension")
    rng = torch.Generator(device=device).manual_seed(9979)
    q = torch.linalg.qr(torch.randn(len(hand), rank, generator=rng, device=device)).Q
    bases = {"random": q, "hand": torch.linalg.eigh(hand).eigenvectors[:, -rank:],
             "selective": readout_basis(hand, body, rank),
             "all": torch.eye(len(hand), device=device)}
    goal = target_poses(original, refs, *soke_stats())
    points = joint_data(refs)
    raw = joint_data(original)
    errors = geometry(raw, points)
    speed = dynamics_of(points)
    summary = {
        "data": cfg["data"]["name"], "source": str(args.v3), "split": "dev",
        "clips": len(rows), "calibration_train": len(i_train), "rank": rank,
        "body_rms_bound": args.body_rms, "latent_rms_bound": args.radius,
        "iterations": args.iterations,
        "objective": "fingertip_shape" if args.shape_objective else "angle",
        "columns": list(errors),
        "baseline": {k: float(v.mean()) for k, v in errors.items()},
        "baseline_speed_ratios": (dynamics_of(raw) / speed).tolist(), "arms": {},
    }
    torch.save({"basis": bases["selective"].cpu(), "moments": moments.cpu(),
                "heldout_moments": holdout.cpu()}, args.output / "basis.pt")
    shape = SigningEndpointLoss(None).to(device).requires_grad_(False) if args.shape_objective else None
    for tag, basis in bases.items():
        if args.arms and tag not in args.arms:
            continue
        out, aux = optimise(decoder, original, latent, goal, basis, stats, args, device, shape)
        xyz = joint_data(out)
        metric = geometry(xyz, points)
        diff = np.stack([metric[k] - errors[k] for k in errors], axis=-1)
        powers = torch.einsum("ir,sij,jr->s", basis, holdout, basis) / basis.shape[-1]
        log = {"metrics": {k: float(x.mean()) for k, x in metric.items()},
               "speed_ratios": (dynamics_of(xyz) / speed).tolist(),
               "paired_vs_v3": paired_intervals(diff, rows),
               "heldout_hand_body_sensitivity": powers.tolist(),
               "oracle": dict(zip(("hand_before", "hand_after", "decoded_body_rms", "latent_rms"),
                                  aux.mean(0).tolist(), strict=True)),
               "max_decoded_body_rms": float(aux[:, 2].max())}
        summary["arms"][tag] = log
        np.savez_compressed(args.output / f"{tag}.npz", **{
            r["name"]: x for r, x in zip(rows, out, strict=True)
        })
        (args.output / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(tag, log["metrics"], log["oracle"], powers.tolist(), flush=True)


if __name__ == "__main__":
    main()
