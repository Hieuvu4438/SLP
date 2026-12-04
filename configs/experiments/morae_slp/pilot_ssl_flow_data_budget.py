"""Hold PHOENIX codecs fixed and vary the paired data available to the flow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.diagnose_generation import group
from configs.experiments.morae_slp.pilot_ssl_hand_masks import (
    CODEC, ci, encode, fit_flow, generate, metrics, write_json,
)
from configs.experiments.morae_slp.wrist_chart_pilot import feature_parents
from methods.morae_slp.autoencoder import LatentSpace
from methods.morae_slp.stages import atomic_save
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import soke_kinematics
from slp.evaluation.smplx_fk import default_fk

ARMS = ("clean_pose", "block_pose", "block_jepa")
KEYS = ("hand_jpe", "hand_pa", "body_jpe", "hand_speed", "hand_jpe_cm_per_step")


def train_indices(items, fraction, seed):
    broadcast = np.array([group("phoenix", row["name"]) for row in items])
    _, cluster = np.unique(broadcast, return_inverse=True)
    n = int(cluster.max()) + 1
    order = np.random.default_rng(seed).permutation(n)
    selected = order[:max(1, round(fraction * n))]
    return np.flatnonzero(np.isin(cluster, selected)).tolist()


def read(path):
    return json.loads(path.read_text())


def score(pred, wrong, refs, fk, mean, parents, groups, ref_speed):
    correct = metrics(pred, refs, fk, mean, parents)
    swapped = metrics(wrong, refs, fk, mean, parents)
    values = {k: correct[k] for k in KEYS}
    values["hand_swap_gap"] = swapped["hand_jpe"] - correct["hand_jpe"]
    return values, {
        **{k: float(v.mean()) for k, v in values.items()},
        "hand_speed_ratio": float(values["hand_speed"].mean() / ref_speed),
        "caption_swap": ci(values["hand_swap_gap"], groups),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=.25)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    args = parser.parse_args()
    if not 0 < args.fraction < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a fraction strictly between 0 and 1 and distinct seeds")
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    base = args.pilot / f"seed{args.seeds[0]}"
    plan = read(base / "plan.json")
    cfg = load_yaml(Path(plan["source"]) / "config.yaml")
    train, dev = [load_sign_smplx_split(cfg, split) for split in ("train", "val")]
    txt_train, txt_dev, lengths, swaps, _, _ = torch.load(
        args.cache, map_location="cpu", weights_only=True
    )
    if len(txt_train) != len(train.inputs) or len(txt_dev) != len(plan["ids"]):
        raise ValueError("Frozen text cache and split sizes disagree")
    args.output.mkdir(parents=True, exist_ok=False)
    labels = [group("phoenix", name) for name in plan["ids"]]
    lookup = {row["name"]: i for i, row in enumerate(dev.inputs)}
    ids = [lookup[name] for name in plan["ids"]]
    rows = [dev.inputs[i] for i in ids]
    truth = [dev.targets[i] for i in ids]
    fk = default_fk("cuda")
    mean = fk.layer.pose_mean[36:159].detach().float()
    parents = feature_parents(fk.layer)
    ref_speed = soke_kinematics(truth)["hand_speed"].mean()
    report = {"fraction_requested": args.fraction, "cohort": plan["ids"],
              "baseline": str(args.pilot), "update_budget_matched": True,
              "fixed_prior_text_and_codec_saw_all_train": True, "seeds": {}}
    all_delta = {arm: {} for arm in ARMS[1:]}
    for seed in args.seeds:
        path = args.pilot / f"seed{seed}"
        this_plan = read(path / "plan.json")
        this_pairs = read(path / "caption_swaps.json")
        if this_plan["ids"] != plan["ids"] or this_pairs["lengths"] != lengths or this_pairs["indices"] != swaps:
            raise ValueError(f"Seed {seed} used a different evaluation design")
        selected = train_indices(train.inputs, args.fraction, seed + 7041)
        pose = [torch.from_numpy(train.targets[i]) for i in selected]
        text = [txt_train[i] for i in selected]
        options = argparse.Namespace(seed=seed, flow=this_plan["flow"], batch=this_plan["batch"])
        output = args.output / f"seed{seed}"
        output.mkdir()
        details = {"train_ids": [train.inputs[i]["name"] for i in selected],
                   "train_clips_total": len(train.inputs), "arms": {}}
        report["seeds"][str(seed)] = details
        values, full = {}, {}
        for arm in ARMS:
            print(f"seed={seed} arm={arm} n_train={len(pose)}", flush=True)
            weight = torch.load(path / f"{arm}.pt", map_location="cpu", weights_only=True)
            codec = LatentSpace("jepa", **CODEC).cuda().eval().requires_grad_(False)
            codec.load_state_dict(weight["codec"])
            del weight
            latent = encode(pose, codec)
            mu, std = codec.latent_mean.cpu(), codec.latent_std.cpu()
            latent = [((x - mu) / std).bfloat16() for x in latent]
            model = fit_flow(latent, text, arm, options)
            atomic_save(model.state_dict(), output / f"{arm}_flow.pt")
            pred = generate(codec, model, txt_dev, rows, lengths, options, list(range(len(rows))))
            swap = generate(codec, model, txt_dev, rows, lengths, options, swaps)
            np.savez_compressed(output / f"{arm}_predictions.npz", **dict(zip(plan["ids"], pred, strict=True)))
            values[arm], details["arms"][arm] = score(pred, swap, truth, fk, mean, parents, labels, ref_speed)
            np.savez_compressed(output / f"{arm}_scores.npz", **values[arm])
            with np.load(path / f"{arm}_scores.npz", allow_pickle=False) as f:
                full[arm] = {k: f[k] for k in KEYS}
                full[arm]["hand_swap_gap"] = f["swap_hand_jpe"] - f["hand_jpe"]
            print(details["arms"][arm], flush=True)
            write_json(args.output / "results.json", report)
            del codec, model, latent
        for arm, baseline in (("block_pose", "clean_pose"), ("block_jepa", "block_pose")):
            all_delta[arm][seed] = {
                k: values[arm][k] - values[baseline][k] - (full[arm][k] - full[baseline][k])
                for k in values[arm]
            }
        report["fraction_interaction"] = {
            arm: {k: ci(np.stack([rows[k] for rows in seeds.values()]).mean(0), labels)
                  for k in next(iter(seeds.values()))}
            for arm, seeds in all_delta.items() if seeds
        }
        write_json(args.output / "results.json", report)


if __name__ == "__main__":
    main()
