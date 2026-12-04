"""Measure caption-dependent endpoint errors in fitted PHOENIX SSL flows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.diagnose_generation import group
from configs.experiments.morae_slp.pilot_ssl_hand_masks import CODEC
from configs.experiments.morae_slp.wrist_chart_pilot import batch_pose, batch_text, make_condition
from methods.morae_slp.autoencoder import LatentSpace
from methods.morae_slp.data import PART_SLICES
from methods.morae_slp.dit import LatentDiT
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci

TIMES = (0., .2, .5, .8, .95)
REGIONS = {**PART_SLICES, "wrist": slice(24, 30)}


def paired_ci(delta, labels):
    return list(cluster_bootstrap_ci(delta, labels)[:3])


def clip_mean(array, valid):
    return ((array.mean(-1) * valid).sum(-1) / valid.sum(-1)).cpu().numpy()


def append(rows, name, array, valid):
    rows.setdefault(name, []).extend(clip_mean(array, valid).tolist())


def summarize(rows, labels):
    summary = {name: float(np.mean(values)) for name, values in rows.items()}
    for name, values in rows.items():
        if name.startswith("correct_"):
            measure = name.removeprefix("correct_")
            summary[f"swap_gap_{measure}"] = paired_ci(
                np.asarray(rows[f"swap_{measure}"]) - values, labels
            )
    return summary


@torch.inference_mode()
def recover(space, flow, texts, data, swaps, args, labels):
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(args.seed)
    results = {str(t): {} for t in TIMES}
    for start in range(0, len(data), 16):
        idx = list(range(start, min(start + 16, len(data))))
        pose, valid = batch_pose(data, idx, device)
        lens = valid.sum(-1)
        with torch.autocast("cuda", torch.bfloat16):
            clean = space.encode_flow(pose, lens)
            reconstructed = space.decode_flow(clean, lens)
        noise = torch.randn(clean.shape, device=device, generator=rng)
        conditions = {}
        for name, selected in (("correct", idx), ("swap", [swaps[i] for i in idx])):
            x, mask = batch_text(texts, selected, device)
            conditions[name] = make_condition(
                flow, x, mask, torch.zeros(len(idx), device=device, dtype=torch.bool), device
            )
        for t in TIMES:
            rows = results[str(t)]
            state = torch.lerp(noise, clean, t)
            time = torch.full((len(idx),), t, device=device)
            for name, cond in conditions.items():
                with torch.autocast("cuda", torch.bfloat16):
                    endpoint = state + (1. - t) * flow(state, time, valid, cond).float()
                    decoded = space.decode_flow(endpoint, lens)
                append(rows, f"{name}_latent", (endpoint - clean).square(), valid)
                for part, channels in REGIONS.items():
                    y = decoded[..., channels]
                    raw = pose[..., channels]
                    rec = reconstructed[..., channels]
                    append(rows, f"{name}_pose_{part}", (y - raw).square(), valid)
                    append(rows, f"{name}_codec_{part}", (y - rec).square(), valid)
            for part, channels in REGIONS.items():
                delta = (reconstructed[..., channels] - pose[..., channels]).square()
                append(rows, f"reconstruction_{part}", delta, valid)
    summaries = {time: summarize(rows, labels) for time, rows in results.items()}
    return summaries, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--seed", type=int, default=640)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    pilot = args.pilot
    plan = json.loads((pilot / "plan.json").read_text())
    arms = args.arms or plan["arms"]
    if not set(arms) <= set(plan["arms"]) or len(arms) != len(set(arms)):
        raise ValueError("Choose distinct arms from the pilot plan")
    cfg = load_yaml(Path(plan["source"]) / "config.yaml")
    dev = load_sign_smplx_split(cfg, "val")
    indices = {row["name"]: i for i, row in enumerate(dev.inputs)}
    ids = plan["ids"]
    labels = [group("phoenix", name) for name in ids]
    data = [torch.from_numpy(dev.targets[indices[name]]) for name in ids]
    _, texts, lengths, swaps, _, _ = torch.load(pilot / "text_cache.pt", map_location="cpu",
                                                 weights_only=True)
    pair_plan = json.loads((pilot / "caption_swaps.json").read_text())
    if (len(texts) != len(ids) or lengths != pair_plan["lengths"] or swaps != pair_plan["indices"]):
        raise ValueError("The cached text and swaps do not agree with the plan")
    args.output.mkdir(parents=True, exist_ok=False)
    summary, per_arm = {}, {}
    for arm in arms:
        weights = torch.load(pilot / f"{arm}.pt", map_location="cpu", weights_only=True)
        space = LatentSpace("jepa", **CODEC).cuda().eval().requires_grad_(False)
        space.load_state_dict(weights["codec"])
        model = LatentDiT(CODEC["latent_dim"], texts[0].shape[-1], width=192, depth=4, heads=4,
                          ff=576, dropout=0.).cuda().eval().requires_grad_(False)
        model.load_state_dict(weights["flow"])
        summary[arm], per_arm[arm] = recover(space, model, texts, data, swaps, args, labels)
        print(arm, {t: v["swap_gap_pose_rhand"] for t, v in summary[arm].items()}, flush=True)
        del space, model
    paired = {}
    for arm, control in (("block_jepa", "block_pose"), ("joint_jepa", "joint_pose")):
        if arm in per_arm and control in per_arm:
            paired[arm] = {}
            for time, rows in per_arm[arm].items():
                ref = per_arm[control][time]
                paired[arm][time] = {}
                for part in REGIONS:
                    a = np.array(rows[f"swap_pose_{part}"]) - rows[f"correct_pose_{part}"]
                    b = np.array(ref[f"swap_pose_{part}"]) - ref[f"correct_pose_{part}"]
                    paired[arm][time][part] = paired_ci(a - b, labels)
    payload = {"pilot": str(pilot), "clips": ids, "noise_seed": args.seed, "arms": summary,
               "jepa_minus_pose_swap_gap": paired}
    (args.output / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    (args.output / "per_clip.json").write_text(json.dumps(per_arm, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
