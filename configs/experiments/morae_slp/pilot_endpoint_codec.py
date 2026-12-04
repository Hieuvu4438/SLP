"""Factorial study of body-isolated decoding and structured endpoint noise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_receiver_slot_flow import score
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, joint_data
from configs.experiments.morae_slp.prepare_codec_endpoint_errors import error_stats
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from configs.experiments.morae_slp.probe_decoder_selective_oracle import fingertip_shape
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, sample
from methods.morae_slp.endpoint_readout import EndpointReadout, perturb_from_bank
from methods.morae_slp.receiver_slot_flow import PROXIMAL, hand_chart, relative
from methods.morae_slp.stages import load_space
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.fingertip_fk import SigningEndpointLoss

ARCH = ("full", "factor")
NOISE = ("clean", "marginal", "empirical")
PROJECTION_NOISE = ("over_error", "over_variation")


def loss(pred, ref, rig):
    e = (pred - ref).square()
    reconstruction = (.45 * e[..., PROXIMAL].mean() + .10 * e[..., 24:30].mean()
                      + .45 * e[..., 30:120].mean())
    temporal = (pred.diff(dim=1) - ref.diff(dim=1)).square().mean()
    a, b = (fingertip_shape(rig, x[:, 3::6]) for x in (pred, ref))
    shape = (a - b).square().mean()
    return reconstruction + .25 * temporal + 1.5 * shape


def fit(model, q, goal, bank, family, rig, updates, batch):
    device = q.device
    ids_rng = torch.Generator(device=device).manual_seed(310)
    noise_rng = torch.Generator(device=device).manual_seed(581)
    drop_rng = torch.Generator(device=device).manual_seed(829)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=.02,
                                  fused=device.type == "cuda")
    weights = [p for p in model.parameters() if p.requires_grad]
    for i in range(updates):
        ids = torch.randint(len(q), (batch,), device=device, generator=ids_rng)
        clip = q[ids]
        perturbation = perturb_from_bank(bank, ids, family, noise_rng)
        # Clean samples keep enough reconstruction pressure at all stages.
        amplitude = (torch.rand((batch, 1, 1), generator=drop_rng, device=device) < .6) * .45
        seen = clip + amplitude * perturbation
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model.decode_chart(seen, torch.ones(seen.shape[:2], device=device,
                                                       dtype=torch.bool))
        error = loss(pred, goal[ids], rig)
        optimizer.zero_grad(set_to_none=True)
        error.backward()
        nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        if (i + 1) % 400 == 0 or i + 1 == updates:
            print("readout", family, i + 1, round(error.item(), 5), flush=True)
    return model.eval()


@torch.inference_mode()
def predict(decode, q, device):
    return torch.cat([decode(x.to(device).float()).cpu() for x in q.split(32)])


def life(q):
    return torch.ones(q.shape[:2], dtype=torch.bool, device=q.device)


def resampled(decoded, native):
    return [sample(x, np.linspace(0, FRAMES - 1, len(y))).astype(np.float32)
            for x, y in zip(decoded.numpy(), native, strict=True)]


@torch.no_grad()
def distortion(pred, target, rig, standard):
    stats = []
    dev = standard[0].device
    for x, y in zip(pred.split(24), target.split(24), strict=True):
        x, y = x.to(dev).float(), y.to(dev).float()
        raw = (x - y).square()
        geo = relative(hand_chart(x, standard), hand_chart(y, standard)).norm(dim=-1)
        f, g = (fingertip_shape(rig, p[:, 3::6]) for p in (x, y))
        velocity = (x[..., 24:120].diff(dim=1) - y[..., 24:120].diff(dim=1)).square()
        stats.append(torch.stack((
            raw[..., PROXIMAL].mean((1, 2)), raw[..., 24:120].mean((1, 2)),
            geo[..., :2].mean((1, 2)).rad2deg(), geo[..., 2:].mean((1, 2)).rad2deg(),
            (f - g).square().mean((1, 2)), velocity.mean((1, 2)),
        ), dim=-1).cpu().numpy())
    return np.concatenate(stats)


@torch.no_grad()
def off_part(model, z, device):
    h = model.coordinates(z.to(device).float())
    q = h.clone()
    q[..., model.context:] = torch.roll(q[..., model.context:], 1, dims=0)
    a = model.decode_chart(h, life(h))
    b = model.decode_chart(q, life(q))
    sq = (a - b).square()
    return [float(sq[..., PROXIMAL].mean().sqrt()), float(sq[..., 24:120].mean().sqrt())]


def evaluate_readout(model, decode, data, rig, standard, dev):
    z = data["dev"]
    clean = predict(decode, z["clean"], dev)
    compact = predict(decode, z["compact_z"], dev)
    results = {"clean": distortion(clean, z["ref"], rig, standard),
               "compact": distortion(compact, z["compact_target"], rig, standard)}
    if model is not None:
        results["leakage_rms"] = off_part(model, z["clean"], dev)
    motion = resampled(predict(decode, z["v3_z"], dev), z["v3"])
    return motion, results


def save_comparisons(out, scores, by_stage, data, rows):
    result = {"columns": scores["columns"], "distortion": {}, "flow": {},
              "distortion_columns": scores["distortion_columns"]}
    m = {name: np.load(out / name / "metrics.npy", allow_pickle=False)
         for name in scores["arms"]}
    for arm in ("full", "factor"):
        for mode in ("empirical", "marginal"):
            a, b = f"{arm}_{mode}", f"{arm}_clean"
            if a not in m or b not in m:
                continue
            name = f"{a}_vs_clean"
            result["flow"][name] = paired_intervals(m[a] - m[b], rows)
            result["distortion"][name] = {
                k: paired_intervals(by_stage[a][k] - by_stage[b][k], rows)
                for k in ("clean", "compact")
            }
        a, b = f"{arm}_empirical", f"{arm}_marginal"
        if a in m and b in m:
            result["flow"][f"{arm}_empirical_vs_marginal"] = paired_intervals(m[a] - m[b], rows)
    if all(f"{a}_{n}" in m for a in ARCH for n in ("clean", "empirical")):
        a, b = [by_stage[f"{name}_empirical"]["compact"] - by_stage[f"{name}_clean"]["compact"]
                for name in ARCH]
        result["compact_interaction"] = paired_intervals(b - a, rows)
        a, b = [m[f"{name}_empirical"] - m[f"{name}_clean"] for name in ARCH]
        result["flow_interaction"] = paired_intervals(b - a, rows)
    for arch in ARCH:
        a, b = (f"{arch}_{k}" for k in PROJECTION_NOISE)
        if a in m and b in m:
            result["flow"][f"{a}_vs_{b}"] = paired_intervals(m[a] - m[b], rows)
            result["distortion"][f"{a}_vs_{b}"] = {
                k: paired_intervals(by_stage[a][k] - by_stage[b][k], rows)
                for k in ("clean", "compact")
            }
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez(out / "readout_by_clip.npz", ids=data["dev"]["names"],
             **{f"{name}_{k}": value for name, s in by_stage.items()
                for k, value in s.items() if k in ("clean", "compact")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=("phoenix", "csl"), required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--architectures", nargs="+", choices=ARCH, default=list(ARCH))
    p.add_argument("--noise", nargs="+", choices=(*NOISE, *PROJECTION_NOISE), default=list(NOISE))
    p.add_argument("--variation-basis", type=Path)
    args = p.parse_args()
    if set(args.noise).intersection(PROJECTION_NOISE) and not args.variation_basis:
        p.error("Projected noise requires --variation-basis")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((args.cache / "cache.json").read_text())
    data = torch.load(args.cache / "coding_examples.pt", weights_only=True, map_location="cpu")
    axes = torch.load(args.basis, weights_only=True, map_location=dev)["basis"]
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    val = load_sign_smplx_split(cfg, "val")
    by_name = {r["name"]: r for r in val.inputs}
    rows = [by_name[n] for n in data["dev"]["names"]]
    rig = SigningEndpointLoss(None).to(dev).requires_grad_(False)
    standard = tuple(torch.as_tensor(t, device=dev) for t in standard_pose())
    reference = joint_data([q.numpy() for q in data["dev"]["reference"]])
    speed = dynamics_of(reference)
    results = {
        "data": args.data, "split": "dev", "train": len(data["fit"]["clean"]),
        "clips": len(rows), "nfe": 5, "updates": args.updates, "batch": args.batch,
        "latent": axes.shape[0], "context": axes.shape[0] - axes.shape[1],
        "stats": provenance, "arms": {}, "readout": {},
        "distortion_columns": ["body_mse", "hand_mse", "wrist_degrees", "finger_degrees",
                               "shape_distance_mse", "hand_velocity_mse"],
    }
    by_stage = {}
    base = score(args, "v3", rows, [p.numpy() for p in data["dev"]["v3"]],
                 reference, speed, None, args.output, results)
    codec, _ = load_space(Path(provenance["v3"]) / "checkpoints/ae.pt", dev, need_calibration=True)
    motion, diagnostics = evaluate_readout(
        None, lambda q, vae=codec: vae.decode_flow(
            q, torch.full((len(q),), FRAMES, device=q.device)),
        data, rig, standard, dev)
    by_stage["v3_grid"] = diagnostics
    results["readout"]["v3_grid"] = {k: np.mean(x, axis=0).tolist() for k, x in diagnostics.items()}
    score(args, "v3_grid", rows, motion, reference, speed, base, args.output, results)
    del codec
    clean = data["fit"]["clean"].to(dev).float()
    residual = data["fit"]["residual"].to(dev).float()
    goal = data["fit"]["ref"].to(dev).float()
    residual -= residual.mean(dim=0)
    projected = {}
    if args.variation_basis:
        learned = torch.load(args.variation_basis, map_location=dev, weights_only=True)
        for key, u in learned.items():
            retained = (residual @ u) @ u.T
            projected[key] = retained * (residual.norm() / retained.norm().clamp_min(1e-7))
    for structure in args.architectures:
        for family in args.noise:
            tag = f"{structure}_{family}"
            torch.manual_seed(1048)
            model = EndpointReadout(axes, structure == "factor").to(dev)
            results["trainable_parameters"] = sum(p.numel() for p in model.parameters())
            perturbations = model.coordinates(projected.get(family, residual))
            coords = model.coordinates(clean)
            results["sampled_train_bank"] = error_stats(perturbations.detach().cpu())
            draw = family if family not in PROJECTION_NOISE else "empirical"
            model = fit(model, coords, goal, perturbations, draw, rig, args.updates, args.batch)
            torch.save({"state": model.state_dict(), "factored": model.factored},
                       args.output / f"{tag}.pt")
            motion, diagnostics = evaluate_readout(model, lambda q: model(q, life(q)),
                                                   data, rig, standard, dev)
            by_stage[tag] = diagnostics
            results["readout"][tag] = {k: np.mean(x, axis=0).tolist()
                                      if k != "leakage_rms" else x for k, x in diagnostics.items()}
            score(args, tag, rows, motion, reference, speed, base, args.output, results)
    results["columns"] = list(results["arms"]["v3"]["scores"])
    (args.output / "scores.json").write_text(json.dumps(results, indent=2) + "\n")
    save_comparisons(args.output, results, by_stage, data, rows)


if __name__ == "__main__":
    main()
