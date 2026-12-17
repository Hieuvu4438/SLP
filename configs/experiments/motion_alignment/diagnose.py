"""Paired development-only sampling diagnostics on a saved Motion Alignment run."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from methods.motion_alignment.data import lang_to_id, masked_text_mean
from methods.motion_alignment.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.method import Method
from methods.motion_alignment.models import sample_flow_latents
from methods.motion_alignment.models.planner import PhasePlanner, combine_trajectories
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import dtw_cost, lowpass_kinematics, pairwise_part_cost
from slp.evaluation.smplx_fk import UPPER_BODY_IDX


def measure(fk, seq):
    j, left, right = fk.forward_sparse(torch.as_tensor(seq, device=fk.mean.device))
    body = j[:, UPPER_BODY_IDX] - j[:, :1]
    hand = torch.cat([left - left[:, :1], right - right[:, :1]], 1)
    return (body, left, right), np.array(
        [*lowpass_kinematics(body.cpu().numpy()), *lowpass_kinematics(hand.cpu().numpy())]
    )


def scores(fk, seq, ref):
    parts, kin = measure(fk, seq)
    errors = [
        dtw_cost(pairwise_part_cost(g, t, align="root"))[0] for g, t in zip(parts[1:], ref[1:])
    ]
    # body already pelvis-centred, so pairwise_part_cost needs an explicit root.
    b, t = parts[0], ref[0]

    def root(p):
        return torch.cat([torch.zeros_like(p[:, :1]), p], 1)

    body = dtw_cost(pairwise_part_cost(root(b), root(t), wanted=list(range(1, 13))))[0]
    return [body, np.mean(errors), *kin, len(seq)]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--planner", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--arms",
        nargs="+",
        default=[
            "base",
            "oracle",
            "shuffle",
            "cfg15",
            "euler15",
            "noise07",
            "noise04",
            "zero",
            "mean4",
            "mean4cfg15",
        ],
    )
    args = p.parse_args()
    torch.set_num_threads(3)
    cfg = yaml.safe_load((args.run / "config.yaml").read_text())
    method = Method(cfg, SimpleNamespace(seed=cfg["seed"]))
    method.load(args.run / "checkpoints")
    dev = method.device
    planner = None
    if args.planner:
        ck = torch.load(args.planner, weights_only=True, map_location="cpu")
        assert ck["stats"] == method.standardizer.metadata
        planner = (
            PhasePlanner(method.text_encoder.output_dim, method.codec.latent_dim).to(dev).eval()
        )
        planner.load_state_dict(ck["planner"])
        print("planner step", ck["step"])
    fk = DifferentiableSMPLXFK().to(dev).eval()
    ds = load_sign_smplx_split(cfg, "val")
    ids = np.arange(len(ds.inputs))
    if args.limit:
        ids = np.sort(np.random.default_rng(17).permutation(ids)[: args.limit])
    texts = [ds.inputs[i]["text"] for i in ids]
    lens = np.array([len(ds.targets[i]) for i in ids])
    order = np.argsort(lens, kind="stable")
    perm = np.empty_like(order)
    perm[order] = np.roll(order, 1)
    print(
        "n",
        len(ids),
        "shuffled unchanged",
        sum(texts[i] == texts[j] for i, j in enumerate(perm)),
        flush=True,
    )
    refs = [measure(fk, ds.targets[i]) for i in ids]
    refkin = np.mean([a[1] for a in refs], axis=0)
    args.output.mkdir(exist_ok=True, parents=True)
    rows = {}
    for arm in args.arms:
        if arm not in p.get_default("arms") and not arm.startswith(
            ("plan_", "planZero_", "planShuffle_")
        ):
            raise ValueError(f"Unknown arm: {arm}")
        values = []
        for start in range(0, len(ids), args.batch):
            sel = ids[start : start + args.batch]
            items = [ds.inputs[i] for i in sel]
            lang = torch.tensor([lang_to_id(x["lang"], x["src"]) for x in items], device=dev)
            text = method.text_encoder([x["text"] for x in items], lang, device=dev)
            length = method.duration_head.predict_frames(
                masked_text_mean(text["tokens"], text["mask"]), lang, text["lengths"]
            )
            if arm == "oracle":
                length = torch.tensor(lens[start : start + len(sel)], device=dev)
            if arm == "shuffle":
                text = method.text_encoder(
                    [texts[j] for j in perm[start : start + len(sel)]], lang, device=dev
                )
            ys = []
            for k in range(4 if arm.startswith("mean4") else 1):
                y, mask, _ = sample_flow_latents(
                    method.ema_flow,
                    text["tokens"],
                    text["mask"],
                    lang,
                    length // method.codec.stride,
                    clip_ids=[x["src"] + ":" + x["name"] for x in items],
                    train_seed=cfg["seed"],
                    sample_idx=k,
                    steps=15 if arm == "euler15" else 5,
                    solver="euler",
                    prediction=method.hparams["flow"]["prediction"],
                    cfg=1.5 if arm.endswith("cfg15") else 1.0,
                    source_std={"zero": 0.0, "noise04": 0.4, "noise07": 0.7}.get(arm, 1.0),
                )
                ys.append(y)
            y_hat = torch.stack(ys).mean(0)
            if arm.startswith("plan"):
                if planner is None:
                    raise ValueError("Missing --planner")
                if arm.startswith("planShuffle_"):
                    text = method.text_encoder(
                        [texts[j] for j in perm[start : start + len(sel)]], lang, device=dev
                    )
                plan = planner(text["tokens"], text["mask"], lang, mask)
                if arm.startswith("planZero_"):
                    plan = torch.zeros_like(plan)
                _, weight, radius = arm.split("_")
                y_hat = combine_trajectories(
                    y_hat, plan, mask, strength=float(weight), radius=int(radius)
                )
            z = method.standardizer.inverse(y_hat, mask)
            poses = method.codec.decode(z, mask).float().cpu().numpy()
            for j, n in enumerate(length.tolist()):
                values.append(scores(fk, poses[j, :n], refs[start + j][0]))
        a = np.array(values)
        out = np.r_[
            a[:, :2].mean(0),
            a[:, 2:6].mean(0) / refkin,
            a[:, 6].mean(),
            np.abs(a[:, 6] - lens).mean(),
        ]
        rows[arm] = dict(
            zip(
                ["body", "hand", "speed_b", "acc_b", "speed_h", "acc_h", "frames", "mae"],
                out.tolist(),
            )
        )
        print(arm, out.round(5), flush=True)
        np.savez(args.output / (arm + ".npz"), indices=ids, gt_lengths=lens, values=a)
        (args.output / "summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
