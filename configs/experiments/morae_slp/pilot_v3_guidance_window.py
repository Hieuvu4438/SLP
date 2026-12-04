"""Compare equal-cost classifier-free guidance windows on a frozen V3 flow."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_retimed_flow import evaluate
from configs.experiments.morae_slp.probe_v3_caption_time import TIMES, token_data
from methods.morae_slp.data import valid_frames
from methods.morae_slp.flow import cfg_combine, to_velocity
from methods.morae_slp.method import Method
from methods.morae_slp.training import precision_context
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.tracking.run import RunContext

WINDOWS = {
    "base": (), "early": (0, 1), "middle": (1, 2), "late": (3, 4), "all": (0, 1, 2, 3, 4),
}


@torch.inference_mode()
def follow(model, conditioning, rows, ids, window, scale):
    features, valid_text, languages, frames = conditioning
    lens = frames[ids].tolist()
    device = model.device
    n = len(ids)
    lengths = torch.as_tensor(lens, device=device)
    valid = valid_frames(lengths, max(lens))
    no_drop = torch.zeros(n, dtype=torch.bool, device=device)
    frame = model._noise([f"{int(languages[i])}/{rows[i]['name']}" for i in ids], lens)
    current = frame * model.sampler["temperature"]
    with precision_context(device, model.precision):
        conditional = model.gen.dit.condition(features[ids], valid_text[ids], languages[ids],
                                               no_drop)
        uncond = (model.gen.dit.condition(features[ids], valid_text[ids], languages[ids],
                                          ~no_drop) if window else None)
    for step in range(5):
        time = current.new_full((n,), TIMES[step])
        with precision_context(device, model.precision):
            output = model.gen.dit(current, time, valid, conditional).float()
            if step in window:
                no_caption = model.gen.dit(current, time, valid, uncond).float()
                output = cfg_combine(output, no_caption, scale)
        step_size = TIMES[step + 1] - TIMES[step]
        velocity = to_velocity(output, current, time, model.prediction)
        current = (current + step_size * velocity) * valid[..., None]
    pose = model.space.decode_flow(current.float(), lengths).cpu().numpy()
    return [x[:f].copy() for x, f in zip(pose, lens, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temperature", required=True, type=float)
    parser.add_argument("--clips", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--windows", choices=list(WINDOWS), nargs="+",
                        default=["base", "early", "middle", "late", "all"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_yaml(args.run / "config.yaml")
    dev = load_sign_smplx_split(cfg, "val")
    ids = sorted(np.random.default_rng(619).choice(len(dev.inputs), args.clips, replace=False))
    rows, ref = [dev.inputs[i] for i in ids], [dev.targets[i] for i in ids]
    cfg["method"]["sampler"].update(solver="euler", steps=5, cfg_scale=1., ensemble=1,
                                    temperature=args.temperature)
    cfg["method"]["export_predictions"] = False
    args.output.mkdir(parents=True, exist_ok=True)
    model = Method(cfg, RunContext(args.output, args.seed, logging.getLogger("v3_guidance")))
    model.load_checkpoint(args.run / "checkpoints/model.pt")
    if model.memory_args:
        raise ValueError("This comparison expects text-only V3")
    conditioning = token_data(model, rows)
    rollouts = {}
    for k in args.windows:
        rollouts[k] = []
        for start in range(0, len(rows), 12):
            n = np.arange(start, min(len(rows), start + 12))
            rollouts[k].extend(follow(model, conditioning, rows, n, WINDOWS[k], args.scale))
    del model, conditioning
    result = {"split": "val", "dataset": cfg["data"]["name"], "n": len(rows),
              "temperature": args.temperature, "guidance_scale": args.scale, "arms": {}}
    baseline = None
    for tag in sorted(rollouts, key=lambda k: k != "base"):
        scores, dynamics = evaluate(rollouts[tag], ref)
        row = {"metrics": {k: float(v.mean()) for k, v in scores.items()} | dynamics,
               "field_calls": 5 + len(WINDOWS[tag]), "window": WINDOWS[tag]}
        if tag == "base":
            baseline = scores
        elif baseline:
            delta = np.stack([scores[k] - baseline[k] for k in scores], axis=1)
            row["delta_from_base"] = paired_intervals(delta, rows)
            row["delta_columns"] = list(scores)
        result["arms"][tag] = row
        path = args.output / tag
        path.mkdir(exist_ok=True)
        np.savez_compressed(path / "generation.npz",
                            **{r["name"]: p for r, p in zip(rows, rollouts[tag], strict=True)})
        (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(tag, row["metrics"], flush=True)


if __name__ == "__main__":
    main()
