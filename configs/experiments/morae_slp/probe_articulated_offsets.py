"""Separate a transportable pose offset from exemplar motion while preserving rotation increments."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_articulated_source_flow import hand_chart, write_chart
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import geometry, joint_data
from configs.experiments.morae_slp.probe_articulated_donors import (
    GRID,
    Patch,
    angular_errors,
    choose,
    collect,
    local_scores,
    matching_clips,
    standard_pose,
)
from configs.experiments.morae_slp.probe_shared_clock import sample
from configs.experiments.morae_slp.wrist_chart_pilot import inverse, product
from slp import geometry as G
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split

ARMS = ("base", "varying", "static", "varying_wrong", "static_wrong")


def plateau(n, device):
    ticks = (torch.arange(n, device=device) + .5) / n
    edge = torch.minimum(ticks, 1 - ticks)
    return ((edge * 4).clamp_max(1.) * (torch.pi / 2)).sin().square()


def offset_patch(original, good, wrong, stats, strength):
    x = hand_chart(original, stats)
    donors = hand_chart(torch.stack((good, wrong)), stats)
    delta = G.quat_to_aa(product(donors, inverse(x[None])))
    w = plateau(len(x), x.device)
    avg = (delta * w[None, :, None, None]).sum(1, keepdim=True) / w.sum()
    values = torch.stack((delta[0], avg[0].expand_as(delta[0]),
                          delta[1], avg[1].expand_as(delta[1])))
    angle = torch.zeros_like(values)
    for part in (slice(0, 2), slice(2, None)):
        current = values[..., part, :] * w[None, :, None, None]
        rms = current.square().mean((1, 2, 3)).sqrt()
        step = strength * rms.min() / rms.clamp_min(1e-8)
        angle[..., part, :] = current * step[:, None, None, None]
    out = write_chart(original[None].expand(len(angle), -1, -1),
                      product(G.aa_to_quat(angle), x[None]), stats)
    # A constant left multiplier leaves Q_t^{-1}Q_(t+1) invariant on the plateau.
    r = hand_chart(out, stats)
    p = product(inverse(r[:, :-1]), r[:, 1:])
    before = product(inverse(x[:-1]), x[1:])
    equiv = G.geodesic_distance(before, G.align_sign(p, before))
    active = (w[1:] >= 1. - 1e-6) & (w[:-1] >= 1. - 1e-6)
    middle = equiv[:, active].mean((1, 2))
    return out, middle


def predicted_intervals(args, cfg, library):
    with np.load(args.generation, allow_pickle=False) as file:
        bank = dict(file)
    labels = {w.casefold(): w for w in library[0]}
    plans = dict(line.split(":", 1) for line in args.caption_plans.read_text().splitlines())
    split = load_sign_smplx_split(cfg, "val")
    if set(plans) != {r["name"] for r in split.inputs}:
        raise ValueError("Predicted plan manifest differs from the pose dataset")
    cohort = np.arange(len(split.inputs))
    if 0 < args.clips < len(cohort):
        cohort = np.sort(np.random.default_rng(4325).choice(cohort, args.clips, replace=False))
    output = []
    for index in cohort:
        row = split.inputs[index]
        name = row["name"]
        baseline = bank.get(name, bank.get(name.replace("/", "__")))
        if baseline is None:
            raise ValueError(f"Missing V3 generation: {name}")
        pred = [labels.get(w.casefold(), w) for w in plans[name].split()]
        truth = split.targets[index]
        patches = []
        if len(pred) > 2:
            ticks = np.rint(np.linspace(0., len(baseline), len(pred) + 1)).astype(int)
            # All selection below uses the planned glosses and generated proximal motion.
            query = {"gloss": " ".join(pred), "text": row["text"]}
            for i in range(1, len(pred) - 1):
                left, right = ticks[i:i + 2]
                if right - left < 4:
                    continue
                p = baseline[left:right]
                q = sample(p, np.linspace(0, len(p) - 1, GRID))
                near = pred[i - 1], pred[i + 1]
                matched = choose(pred[i], near, q, len(p), "", query, library)
                if matched is None:
                    continue
                a, b, *_ = matched
                rel = np.arange(left, right) * (len(truth) - 1) / (len(baseline) - 1)
                patches.append(Patch(left, right, sample(truth, rel), a, b, {}))
        output.append((row, baseline, truth, patches))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=("phoenix", "csl"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    parser.add_argument("--train-spans", type=Path)
    parser.add_argument("--dev-spans", type=Path)
    parser.add_argument("--caption-plans", type=Path)
    parser.add_argument("--strength", type=float, default=.70)
    parser.add_argument("--clips", type=int, default=96)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    library = collect(args, cfg)
    packed = (predicted_intervals(args, cfg, library) if args.caption_plans
              else matching_clips(args, cfg, library))
    rows, base, truth, regions = zip(*packed, strict=True)
    std = standard_pose()
    stats = tuple(torch.as_tensor(t, device=device) for t in std)
    args.output.mkdir(parents=True, exist_ok=True)
    outcomes, locals_, invariant = defaultdict(list), defaultdict(list), []
    for original, patches in zip(base, regions, strict=True):
        signed = {k: original.copy() for k in ARMS}
        scores = defaultdict(list)
        for a, b, target, good, wrong, _ in patches:
            source, same, no = [torch.as_tensor(q, device=device, dtype=torch.float32)
                                for q in (original[a:b],
                                          sample(good.motion, np.linspace(0, GRID - 1, b - a)),
                                          sample(wrong.motion, np.linspace(0, GRID - 1, b - a)))]
            arms, preserved = offset_patch(source, same, no, stats, args.strength)
            invariant.append(preserved.cpu().numpy())
            for mode, value in zip(ARMS, [original[a:b], *arms.cpu().numpy()], strict=True):
                signed[mode][a:b] = value
                scores[mode].append((*angular_errors(value, target, std), value, target))
        for k in ARMS:
            outcomes[k].append(signed[k])
            locals_[k].append(scores[k])
    if not invariant:
        raise ValueError("No paired donor intervention in this cohort")
    verified = [k for k, x in enumerate(regions) if x]
    changed_frames = sum(p.end - p.begin for spans in regions for p in spans)
    fraction = changed_frames / sum(map(len, base))
    ref = joint_data(truth)
    report = {"data": args.data, "clips": len(rows), "signs": len(invariant),
              "edited_clips": len(verified), "frame_coverage": fraction,
              "caption_plans": None if args.caption_plans is None else str(args.caption_plans),
              "local_columns": ["palm_deg", "finger_deg", "hand_jpe_cm", "hand_pa_cm",
                                "hand_velocity_error_cm_per_frame"], "arms": {},
              "plateau_delta_so3_degrees": dict(zip(
                  ARMS[1:], np.rad2deg(2 * np.stack(invariant).mean(0)).tolist(), strict=True))}
    summary = {}
    for mode, poses in outcomes.items():
        if mode not in args.arms:
            continue
        full = geometry(joint_data(poses), ref)
        within = local_scores([locals_[mode][i] for i in verified])
        report["full_columns"] = list(full)
        f = np.stack(list(full.values()), axis=-1)
        summary[mode] = within, f
        report["arms"][mode] = {"local": within.mean(0).tolist(), "full": f.mean(0).tolist()}
        folder = args.output / mode
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / "generation.npz",
                            **{r["name"]: x for r, x in zip(rows, poses, strict=True)})
        print(mode, report["arms"][mode], flush=True)
    report["paired"] = {
        f"{a}_minus_{b}": {
            "local": paired_intervals(summary[a][0] - summary[b][0], [rows[i] for i in verified]),
            "full": paired_intervals(summary[a][1] - summary[b][1], rows),
        }
        for a, b in (("static", "varying"), ("static", "base"), ("static", "static_wrong"),
                     ("varying", "base"), ("varying", "varying_wrong"))
        if a in summary and b in summary
    }
    (args.output / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(args.output / "by_clip.npz", ids=[r["name"] for r in rows],
             edited=np.array(verified), **{f"{k}_local": v[0] for k, v in summary.items()},
             **{f"{k}_full": v[1] for k, v in summary.items()})


if __name__ == "__main__":
    main()
