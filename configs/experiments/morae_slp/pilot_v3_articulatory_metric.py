"""Fine-tune the V3 vector field with pose loss or factorized hand geometry."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.pilot_receiver_slot_flow import score
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import (
    dynamics_of,
    generate,
    joint_data,
    tensor_data,
)
from configs.experiments.morae_slp.prepare_rwth_timeline import load_v3
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from configs.experiments.morae_slp.probe_decoder_selective_oracle import fingertip_shape
from methods.morae_slp.autoencoder import PoseFKLoss, evenly_spaced_frames
from methods.morae_slp.data import valid_frames
from methods.morae_slp.flow import sample_time, to_target, training_pair
from methods.morae_slp.layers import masked_mean
from methods.morae_slp.receiver_slot_flow import hand_chart, relative
from methods.morae_slp.training import precision_context
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.fingertip_fk import SigningEndpointLoss


class LowRank(nn.Module):
    def __init__(self, base, rank=16):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class ReadoutUpdate(nn.Module):
    def __init__(self, base, basis, rms_cap=None):
        super().__init__()
        self.base = base
        self.update = nn.Linear(base.in_features, basis.shape[-1], bias=False)
        self.register_buffer("basis", basis)
        self.rms_cap = rms_cap
        nn.init.zeros_(self.update.weight)

    def forward(self, x):
        delta = self.update(x) @ self.basis.T
        if self.rms_cap is not None:
            rms = delta.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
            delta = delta * (self.rms_cap / rms).clamp_max(1.).to(delta.dtype)
        return self.base(x) + delta


def tune(dit, device, basis=None):
    if basis is not None:
        dit.final.linear = ReadoutUpdate(dit.final.linear, basis, rms_cap=.08).to(device)
        return list(dit.final.linear.update.parameters())
    for block in dit.blocks:
        block.mlp[3] = LowRank(block.mlp[3]).to(device)
    dit.final.linear = LowRank(dit.final.linear).to(device)
    return [p for p in dit.parameters() if p.requires_grad]


def endpoint_loss(pred, target, keep, lengths, arm, stats, fk):
    # Every decoder frame participates in the same angular-velocity loss.
    qa, qb = hand_chart(pred, stats), hand_chart(target, stats)
    rv = (relative(qa[:, 1:], qa[:, :-1]) - relative(qb[:, 1:], qb[:, :-1])).square()
    velocity = masked_mean(rv.flatten(-2), keep[:, 1:])
    if arm == "pose":
        mse = (pred - target).square()
        geometry = (.45 * masked_mean(mse[..., 24:30], keep)
                    + .55 * masked_mean(mse[..., 30:120], keep))
    elif arm == "physical":
        angle = relative(qb, qa).square().flatten(-2)
        world = masked_mean(angle[..., :6], keep)
        fingers = masked_mean(angle[..., 6:], keep)
        _, positional = fk(pred, target, lengths, 6)
        geometry = (3.0 * world + 7.0 * fingers + .25 * positional)
    else:
        angle = relative(qb, qa).square().flatten(-2)
        shape_frames = evenly_spaced_frames(lengths, 12)
        ids = torch.arange(len(pred), device=pred.device)[:, None]
        a, b = (fingertip_shape(fk, x[ids, shape_frames]) for x in (pred, target))
        geometry = (2. * masked_mean(angle[..., :6], keep) + .5 * masked_mean(angle[..., 6:], keep)
                    + 4. * (a - b).square().mean())
    return geometry + .7 * velocity


def fit(model, args, train, poses):
    dev = model.device
    torch.manual_seed(723)
    count = len(train["latents"])
    nearby = np.argsort([len(x) for x in train["latents"]])
    groups = np.array_split(nearby, max(count // 240, 1))
    rng = np.random.default_rng(418)
    gaussian = torch.Generator(device=dev).manual_seed(7759)
    dit = model.gen.dit
    basis = None
    if args.basis is not None:
        basis = torch.load(args.basis, map_location=dev, weights_only=True)["basis"]
        if args.direction == "random":
            rng_basis = torch.Generator(device=dev).manual_seed(9979)
            basis = torch.linalg.qr(torch.randn(basis.shape, device=dev, generator=rng_basis)).Q
    parameters = tune(dit, dev, basis)
    opt = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=.015, fused=dev.type == "cuda")
    stats = tuple(torch.as_tensor(t, device=dev) for t in standard_pose())
    fk = SigningEndpointLoss(None).to(dev) if args.arm == "shape" else PoseFKLoss().to(dev)
    for k in range(args.updates):
        ids = rng.choice(groups[rng.integers(len(groups))], size=args.batch, replace=False)
        ls = torch.tensor([len(train["latents"][i]) for i in ids], device=dev)
        ref, q = [pad_sequence([data[i] for i in ids], batch_first=True).to(dev).float()
                  for data in (poses, train["latents"])]
        keep = valid_frames(ls, q.shape[1])
        time = sample_time(len(ls), "uniform", dev, gaussian)
        noise = torch.randn(q.shape, device=dev, generator=gaussian)
        state, _ = training_pair(q, noise, time)
        # Evaluate the clean endpoint under the same caption and retain the original CFM.
        lang = torch.zeros(len(ls), dtype=torch.long, device=dev)
        keep_text = torch.zeros_like(lang, dtype=torch.bool)
        with precision_context(dev, model.precision):
            c = dit.condition(train["text"][ids].float(), train["valid"][ids], lang, keep_text)
            value = dit(state, time, keep, c).float()
            endpoint = to_target(value, state, time, model.prediction)
            pred = model.space.decode_flow(endpoint, ls)
        regular = masked_mean((endpoint - q).square(), keep)
        # Apply the decoded endpoint loss only above a minimum motion signal.
        match = (time >= .2) | (time == time.max())
        physical = endpoint_loss(pred[match], ref[match], keep[match], ls[match],
                                 args.arm, stats, fk)
        loss = regular + .2 * physical
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.)
        opt.step()
        if (k + 1) % 160 == 0 or k + 1 == args.updates:
            print(args.arm, k + 1, round(regular.item(), 5), round(physical.item(), 5), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("pose", "physical", "shape"), required=True)
    p.add_argument("--v3", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=800)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--clips", type=int, default=160)
    p.add_argument("--basis", type=Path)
    p.add_argument("--direction", choices=("selective", "random"), default="selective")
    a = p.parse_args()
    torch.set_num_threads(1)
    a.output.mkdir(parents=True, exist_ok=True)
    _, model = load_v3(a.v3, a.output)
    cfg = load_yaml("configs/data/phoenix_smplx.yaml")
    fit_set, val_set = [load_sign_smplx_split(cfg, s) for s in ("train", "val")]
    train, val = tensor_data(a.cache, model.device)
    if train["v3"] != str(a.v3) or val["v3"] != str(a.v3):
        raise ValueError("Timeline cache belongs to a different baseline")
    if [r["name"] for r in train["rows"]] != [r["name"] for r in fit_set.inputs]:
        raise ValueError("Invalid train manifest")
    train_poses = [torch.from_numpy(fit_set.targets[i]).half() for i in range(len(fit_set.inputs))]
    fit(model, a, train, train_poses)
    torch.save({k: v for k, v in model.gen.dit.state_dict().items()
                if any(f".{part}." in k for part in ("down", "up", "update"))
                or k.endswith(".basis")}, a.output / "adapter.pt")
    ids = np.sort(np.random.default_rng(6546).choice(len(val_set.inputs), a.clips, replace=False))
    val = {k: ([v[i] for i in ids] if isinstance(v, list) else v[ids])
           for k, v in val.items() if k in ("rows", "text", "valid", "length")}
    refs = joint_data([val_set.targets[i] for i in ids])
    dyn = dynamics_of(refs)
    gen = generate(model, val, None, None, 5, 24, 1.)
    result = {"data": "phoenix", "split": "dev", "clips": len(ids), "nfe": 5,
              "arm": a.arm, "updates": a.updates, "batch": a.batch,
              "basis": None if a.basis is None else str(a.basis),
              "direction": None if a.basis is None else a.direction, "arms": {}}
    tag = a.arm if a.basis is None or a.arm == "shape" else a.direction
    score(a, tag, val["rows"], gen, refs, dyn, None, a.output, result)


if __name__ == "__main__":
    main()
