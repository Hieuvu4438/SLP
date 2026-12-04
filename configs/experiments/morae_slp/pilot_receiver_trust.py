"""Learn an out-of-fold estimate of when a geometrical exemplar should be applied."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_receiver_slot_flow import (
    HINT,
    group_error,
    native_motion,
    pose_chart,
    score,
)
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, joint_data
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from methods.morae_slp.receiver_slot_flow import (
    PROXIMAL,
    TemporalStack,
    apply,
    bounds_from_logits,
    hand_chart,
    relative,
    slot_hint,
)
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split


class Trust(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.inp = nn.Linear(len(PROXIMAL) + 128 + 96 + 1, width)
        self.motion = TemporalStack(width, 3)
        self.out = nn.Linear(width, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, .8472979)

    def forward(self, coarse, q, delta, support):
        z = torch.cat((coarse[..., PROXIMAL], q.flatten(-2), delta.flatten(-2),
                       support[..., None]), dim=-1)
        gate = self.out(self.motion(self.inp(z))).float().sigmoid()
        signal = F.avg_pool1d(F.pad(gate.transpose(1, 2), (2, 2), mode="replicate"), 5, 1)
        return signal.transpose(1, 2)


def apply_group_gate(delta, gate):
    wrist = delta[..., :2, :] * gate[..., :1, None]
    finger = delta[..., 2:, :] * gate[..., 1:, None]
    return torch.cat((wrist, finger), dim=-2)


def matched_flat(delta, gate):
    """Match updated squared angular amplitude per clip and joint group."""
    yaw = delta.square()
    energy = torch.stack((yaw[..., :2, :].sum((-1, -2)),
                          yaw[..., 2:, :].sum((-1, -2))), dim=-1)
    keep = (energy * gate.square()).sum(dim=1)
    scale = (keep / energy.sum(dim=1).clamp_min(1e-10)).sqrt()
    return scale[:, None].expand_as(gate)


def compute_hint(q, words, donors, atlas):
    bounds = bounds_from_logits(torch.zeros_like(words, dtype=torch.float32), words > 0)
    return slot_hint(q, atlas[donors].float(), bounds, donors > 0)


def fit(train, atlas, stats, updates):
    torch.manual_seed(3902)
    dev = atlas.device
    field = Trust().to(dev)
    rng = torch.Generator(device=dev).manual_seed(829)
    opt = torch.optim.AdamW(field.parameters(), lr=4e-4, weight_decay=.02,
                            fused=dev.type == "cuda")
    q = pose_chart(train["coarse"], stats)
    gt = pose_chart(train["target"], stats)
    gt_velocity = relative(gt[:, 1:], gt[:, :-1])
    for k in range(updates):
        i = torch.randint(len(q), (32,), generator=rng, device=dev)
        donor = train["donors"][i]
        alternate = torch.roll(donor, 1, dims=0)
        replace = torch.rand(donor.shape, device=dev, generator=rng) < .15
        donor = torch.where(replace & (alternate > 0) & (donor > 0), alternate, donor)
        d, support = compute_hint(q[i], train["words"][i], donor, atlas)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            g = field(train["coarse"][i].float(), q[i], d, support)
        pred = apply(q[i], apply_group_gate(d, g))
        geo = group_error(relative(gt[i], pred).square())
        rate = relative(pred[:, 1:], pred[:, :-1])
        vel = group_error((rate - gt_velocity[i]).square())
        loss = geo + .6 * vel
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (k + 1) % 300 == 0 or k + 1 == updates:
            print("trust", k + 1, [round(x.item(), 6) for x in (geo, vel)], flush=True)
    return field.eval()


@torch.no_grad()
def evaluate(args, data, model, atlas, stats, cfg, archive):
    device = atlas.device
    split = load_sign_smplx_split(cfg, "val")
    selection = np.arange(len(split.inputs))
    if 0 < args.clips < len(selection):
        selection = np.sort(np.random.default_rng(6546).choice(
            selection, args.clips, replace=False))
    ids = torch.tensor(selection)
    entries = [split.inputs[i] for i in selection]
    with np.load(archive, allow_pickle=False) as f:
        motion = [f[x["name"] if x["name"] in f else x["name"].replace("/", "__")] for x in entries]
    refs = joint_data([split.targets[i] for i in selection])
    speed = dynamics_of(refs)
    source = data["source"][ids].to(device).float()
    q = hand_chart(source, stats)
    phase = data["predicted"]
    delta, gating = [], []
    for i, x, y in zip(ids.split(40), source.split(40), q.split(40), strict=True):
        feat, support = compute_hint(y, phase["words"][i].to(device),
                                     phase["donors"][i].to(device), atlas)
        delta.append(feat)
        gating.append(model(x, y, feat, support))
    delta, gating = torch.cat(delta), torch.cat(gating)
    variants = {"raw_uniform": HINT * delta, "trust": apply_group_gate(delta, gating),
                "same_energy_flat": apply_group_gate(delta, matched_flat(delta, gating))}
    summary = {"data": args.data, "clips": len(ids), "split": "dev", "base_nfe": 5,
               "hand_gate_mean": gating.mean((0, 1)).cpu().tolist(), "arms": {}}
    out = args.output
    base = score(args, "base", entries, motion, refs, speed, None, out, summary)
    bars = {}
    for name, actual in variants.items():
        out_pose = native_motion(motion, actual.cpu().numpy(), stats)
        bars[name] = score(args, name, entries, out_pose, refs, speed, base, out, summary)
    summary["trust_vs_matched_flat"] = paired_intervals(
        bars["trust"] - bars["same_energy_flat"], entries)
    summary["trust_vs_raw"] = paired_intervals(bars["trust"] - bars["raw_uniform"], entries)
    summary["columns"] = list(summary["arms"]["base"]["scores"])
    (out / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, choices=("phoenix", "csl"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=1200)
    p.add_argument("--clips", type=int, default=160)
    args = p.parse_args()
    torch.set_num_threads(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    meta = json.loads((args.cache / "data.json").read_text())
    atlas = torch.load(args.cache / "atlas.pt", map_location="cpu", weights_only=True)["poses"]
    fit_data = torch.load(args.cache / "fit.pt", map_location="cpu", weights_only=True)
    dev_data = torch.load(args.cache / "dev.pt", map_location="cpu", weights_only=True)["v3"]
    fit_data = {k: v.to(dev) for k, v in fit_data.items() if torch.is_tensor(v)}
    stats = tuple(torch.as_tensor(t, device=dev) for t in standard_pose())
    atlas_q = torch.cat([pose_chart(x.to(dev), stats).half() for x in atlas.split(512)])
    args.output.mkdir(parents=True, exist_ok=True)
    field = fit(fit_data, atlas_q, stats, args.updates)
    torch.save(field.state_dict(), args.output / "trust.pt")
    evaluate(args, dev_data, field, atlas_q, stats, cfg, Path(meta["v3_dev"]))


if __name__ == "__main__":
    main()
