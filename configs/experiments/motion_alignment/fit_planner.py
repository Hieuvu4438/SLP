"""Fit only the phase planner on an existing frozen codec, retaining the original flow."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from methods.motion_alignment.data import MotionClipDataset
from methods.motion_alignment.method import Method
from methods.motion_alignment.models.planner import PhasePlanner
from methods.motion_alignment.training.optim import atomic_torch_save, cosine_warmup_lr_factor
from methods.motion_alignment.training.stages import (
    _collate_cached_flow_indices,
    _precompute_flow_split,
)
from slp.data.sign_smplx import load_sign_smplx_split
from slp.utils.seed import set_seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--eval-every", type=int, default=250)
    args = p.parse_args()
    torch.set_num_threads(3)
    cfg = yaml.safe_load((args.run / "config.yaml").read_text())
    seed = cfg["seed"]
    set_seed(seed, True)
    model = Method(cfg, SimpleNamespace(seed=seed))
    model.load(args.run / "checkpoints")
    dev = model.device
    dim = model.codec.latent_dim
    data = {}
    for split in ["train", "val"]:
        ds = MotionClipDataset([load_sign_smplx_split(cfg, split)], preload_poses=True)
        cache = _precompute_flow_split(
            ds, model.codec, model.standardizer, model.text_encoder, dev, batch_size=32
        )
        data[split] = ds, cache
        print(split, len(ds), flush=True)
    net = PhasePlanner(model.text_encoder.output_dim, dim).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05, betas=(0.9, 0.95))

    def loss_for(split, indices):
        ds, cache = data[split]
        y, mask, t, tm, lang, _, _ = _collate_cached_flow_indices(indices, cache, ds, dev)
        pred = net(t, tm, lang, mask)
        return ((pred - y).square().mean(-1) * mask).sum(1) / mask.sum(1)

    best = float("inf")
    for i in range(1, args.updates + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 3e-4 * cosine_warmup_lr_factor(
            i - 1, min(200, args.updates // 10), args.updates, 0.05
        )
        idx = torch.randint(len(data["train"][0]), (args.batch,)).tolist()
        loss = loss_for("train", idx).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if i % args.eval_every == 0 or i == args.updates:
            net.eval()
            n = len(data["val"][0])
            with torch.no_grad():
                val = (
                    torch.cat(
                        [
                            loss_for("val", range(j, min(n, j + args.batch)))
                            for j in range(0, n, args.batch)
                        ]
                    )
                    .mean()
                    .item()
                )
            print(i, loss.item(), val, flush=True)
            if val < best:
                best = val
                atomic_torch_save(
                    dict(
                        planner=net.state_dict(),
                        step=i,
                        val=val,
                        seed=seed,
                        stats=model.standardizer.metadata,
                        updates=args.updates,
                        batch=args.batch,
                    ),
                    args.out,
                )


if __name__ == "__main__":
    main()
