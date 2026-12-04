"""Apply fixed readouts to full native-length V3 samples without the 61-frame resample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.pilot_receiver_slot_flow import score
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, joint_data
from configs.experiments.morae_slp.prepare_rwth_timeline import load_v3
from configs.experiments.morae_slp.probe_v3_latent_headroom import capture_latent
from methods.morae_slp.data import valid_frames
from methods.morae_slp.endpoint_readout import EndpointReadout
from slp.data.sign_smplx import load_sign_smplx_split


@torch.inference_mode()
def decode(model, latents, device):
    output = []
    for start in range(0, len(latents), 16):
        batch = latents[start:start + 16]
        lengths = torch.tensor([len(z) for z in batch], device=device)
        stack = pad_sequence(batch, batch_first=True).to(device)
        valid = valid_frames(lengths, stack.shape[1])
        pose = model(stack, valid).cpu().numpy()
        output.extend(p[:n].copy() for p, n in zip(pose, lengths.tolist(), strict=True))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--readouts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--arms", nargs="+", default=["factor_clean", "factor_empirical"])
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.cache / "cache.json").read_text())
    cfg, method = load_v3(Path(config["v3"]), args.output)
    method.sampler.update(solver="euler", steps=5, cfg_scale=1., ensemble=1,
                          decoder="mean", temperature=args.temperature, lengths_from_npz=None)
    val = load_sign_smplx_split(cfg, "val")
    with np.load(args.readouts / "v3/generation.npz", allow_pickle=False) as frozen:
        known = frozen.files
    index = {row["name"]: i for i, row in enumerate(val.inputs)}
    ids = [index[name] for name in known]
    rows = [val.inputs[i] for i in ids]
    motions, latents = capture_latent(method, rows)
    device = method.device
    del method
    refs = joint_data([val.targets[k] for k in ids])
    speed = dynamics_of(refs)
    result = {"split": "dev", "nfe": 5, "clips": len(ids), "resampled_grid": False, "arms": {}}
    base = score(args, "v3", rows, motions, refs, speed, None, args.output, result)
    for arm in args.arms:
        saved = torch.load(args.readouts / f"{arm}.pt", map_location=device, weights_only=True)
        state = saved["state"]
        keep = state["body_mask"]
        basis = state["chart"][:, ~keep]
        model = EndpointReadout(basis, saved["factored"]).to(device)
        model.load_state_dict(state)
        model.eval()
        poses = decode(model, latents, device)
        score(args, arm, rows, poses, refs, speed, base, args.output, result)


if __name__ == "__main__":
    main()
