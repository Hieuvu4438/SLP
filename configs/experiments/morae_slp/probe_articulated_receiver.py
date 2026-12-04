"""Factor the effect of the coarse proximal condition out of a fixed source-side flow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_articulated_source_flow import (
    PART,
    AnchoredField,
    construct,
    encode_words,
    hand_chart,
    render,
    rollout,
    shrunk_source,
)
from configs.experiments.morae_slp.probe_articulated_donors import (
    GRID,
    collect,
    local_scores,
    matching_clips,
    standard_pose,
)
from configs.experiments.morae_slp.probe_shared_clock import sample
from slp.config import load_yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=("phoenix", "csl"), required=True)
    p.add_argument("--generation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    p.add_argument("--train-spans", type=Path)
    p.add_argument("--dev-spans", type=Path)
    p.add_argument("--clips", type=int, default=96)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    packed = matching_clips(args, cfg, collect(args, cfg))
    weights = torch.load(args.weights / "shrunk_temporal.pt", map_location=device,
                         weights_only=True)
    calibration = torch.load(args.weights / "calibration.pt", map_location=device,
                             weights_only=True)
    if weights["data"] != args.data:
        raise ValueError("Checkpoint data does not match the requested receiver")
    vocab = weights["vocabulary"]
    field = AnchoredField(len(vocab) + 1).to(device).eval()
    field.load_state_dict(weights["model"])
    stats = tuple(torch.as_tensor(t, device=device) for t in standard_pose())
    spans = [(base[p.begin:p.end], p) for _, base, _, items in packed for p in items]
    if not spans:
        raise ValueError("No eligible regions for the receiver intervention")

    def grid(poses):
        return construct([sample(p, np.linspace(0, len(p) - 1, GRID)) for p in poses], device)

    generated = grid([base for base, _ in spans])
    target = grid([p.goal for _, p in spans])
    donor = construct([p.positive.motion for _, p in spans], device)
    labels = encode_words([(p.details["neighbors"][0], p.positive.word, p.details["neighbors"][1])
                           for _, p in spans], vocab, device)
    signer = torch.tensor([weights["signers"].get(p.details["receiver_signer"], 0)
                           for _, p in spans], device=device)
    near = (generated[..., 12:24] - donor[..., 12:24]).square().mean((1, 2))
    cue = hand_chart(donor, stats)
    center = shrunk_source(calibration["means"][labels[:, 1], signer], cue, near,
                           calibration["shrinkage"])
    rng = torch.Generator(device=device).manual_seed(887)
    eps = torch.randn(cue.shape, device=device, generator=rng)
    rows = [item[0] for item in packed]
    outcomes = {}
    for name, condition in (("generated", generated), ("oracle_proximal", target)):
        q = rollout(field, eps, center, weights["sigma"], condition[..., PART], cue,
                    labels, 5, weights["clock"])
        _, ready = render(packed, q, stats, .80)
        outcomes[name] = local_scores(ready)
    result = {
        "data": args.data, "clips": len(rows), "signs": len(spans),
        "columns": ["palm_deg", "finger_deg", "hand_jpe_cm", "hand_pa_cm",
                    "hand_velocity_error_cm_per_frame"],
        "mean": {k: v.mean(0).tolist() for k, v in outcomes.items()},
        "oracle_minus_generated": paired_intervals(
            outcomes["oracle_proximal"] - outcomes["generated"], rows
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
