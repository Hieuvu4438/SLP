"""Render the same train donor identities at different boundaries on frozen V3 dev."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.pilot_articulated_source_flow import interp_rotations
from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import geometry, joint_data
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from configs.experiments.morae_slp.probe_articulated_offsets import plateau
from methods.morae_slp.receiver_slot_flow import hand_chart, write_chart
from methods.morae_slp.segmental_grounding import frame_occurrence, segmental_decode
from slp import geometry as G
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split


def oracle_partitions(partitions, data):
    """Best in-list placement using annotated dev gloss frames."""
    direct = partitions["uniform"]
    grid = int(direct[0][-1])
    pred = partitions["word_ids"]
    ref = data["known"]["words"]
    bounds = data["bounds"]
    out = list(direct)
    for j, i in enumerate(data["known_ids"].tolist()):
        proposal = pred[i, pred[i] > 0].numpy()
        label = ref[j, ref[j] > 0].numpy()
        truth = label[frame_occurrence(bounds[j, :len(label) + 1].numpy(), grid)]
        lexical = (proposal[None, :] == truth[:, None]) & (truth[:, None] > 1)
        path = segmental_decode(lexical.astype(np.float32), np.ones(len(proposal)),
                                motion_weight=12., drop_cost=1.)
        out[i] = torch.from_numpy(path)
    return out


def local_bands(path, length):
    return np.rint(path.numpy() * (length / int(path[-1]))).astype(np.int64)


@torch.inference_mode()
def deform(poses, schedules, donors, atlas, stats, strength):
    result, per_clip = [], []
    for original, cuts, row in zip(poses, schedules, donors, strict=True):
        cuts = local_bands(cuts, len(original))
        source = torch.as_tensor(original, device=stats[0].device)
        output = source.clone()
        slots, frames = 0, 0
        for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
            index = int(row[k])
            if not index or b - a < 4:
                continue
            pose = source[a:b]
            q = hand_chart(pose, stats)
            goal = interp_rotations(atlas[index], len(pose))
            w = strength * plateau(len(pose), q.device)[:, None, None]
            out = G.geodesic(q, G.align_sign(goal, q), w)
            output[a:b] = write_chart(pose, out, stats)
            slots += 1
            frames += len(pose)
        result.append(output.cpu().numpy())
        per_clip.append((slots, frames))
    return result, np.asarray(per_clip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=("phoenix", "csl"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=("uniform", "v3_hands_oof_prior", "v3_hands_oof_ordered",
                                                       "v3_hands_oof_time_shuffled", "oracle_list"))
    parser.add_argument("--keep-poses", nargs="*", default=[])
    parser.add_argument("--strength", type=float, default=.70)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    dev = load_sign_smplx_split(cfg, "val")
    names = [r["name"] for r in dev.inputs]
    tracks = torch.load(args.partitions, weights_only=True, mmap=True)
    labels = torch.load(args.cache / "dev.pt", weights_only=True, mmap=True)["v3"]
    if names != tracks["fmt_names"] or names != labels["predicted"]["names"]:
        raise ValueError("Dev partitions, receiver and manifest must refer to the same captions")
    if not torch.equal(tracks["word_ids"], labels["predicted"]["words"]):
        raise ValueError("Different candidate lists")
    if "oracle_list" in args.arms:
        tracks["oracle_list"] = oracle_partitions(tracks, labels)
    meta = json.loads((args.cache / "data.json").read_text())
    with np.load(meta["v3_dev"], allow_pickle=False) as f:
        raw = [f[n if n in f else n.replace("/", "__")] for n in names]
    refs = joint_data([dev.targets[i] for i in range(len(names))])
    args.output.mkdir(parents=True, exist_ok=True)
    supported = labels["predicted"]["donors"]
    library = torch.load(args.cache / "atlas.pt", weights_only=True, mmap=True)["poses"]
    needed = supported.unique().tolist()
    stats = tuple(torch.as_tensor(t, device=device) for t in standard_pose())
    quats = torch.cat([hand_chart(library[k].to(device=device, dtype=torch.float32), stats)
                       for k in torch.tensor(needed).split(128)])
    atlas = dict(zip(needed, quats, strict=True))
    annotations = np.asarray(labels["known_ids"].tolist(), dtype=int)
    group = [dev.inputs[i] for i in annotations]
    rel = int(tracks["uniform"][0][-1])
    if any(int(x[-1]) != rel for a in args.arms for x in tracks[a]):
        raise ValueError("Different time grids between arms")
    report = {"data": args.data, "scope": "official dev", "clips": len(raw), "aligned_clips": len(group),
              "atlas_fixed_main_comparison": True, "strength": args.strength, "v3": meta["v3_dev"],
              "receiver_nfe": 5, "arms": {}}
    all_errors = {}
    all_spans = {}
    for arm in ("v3", *args.arms):
        exact_same = next((k for k in all_errors if k != "v3" and
                           all(torch.equal(a, b) for a, b in zip(tracks[k], tracks[arm], strict=True))), None)
        if exact_same is None:
            if arm == "v3":
                poses, spans = raw, np.zeros((len(raw), 2))
            else:
                poses, spans = deform(raw, tracks[arm], supported, atlas, stats, args.strength)
            results = geometry(joint_data(poses), refs)
            report["columns"] = list(results)
            numbers = np.stack(list(results.values()), axis=1)
            if arm in args.keep_poses:
                np.savez_compressed(args.output / f"{arm}.npz", **dict(zip(names, poses, strict=True)))
            del poses
        else:
            numbers, spans = all_errors[exact_same], all_spans[exact_same]
        all_errors[arm], all_spans[arm] = numbers, spans
        report["arms"][arm] = {"full": dict(zip(report["columns"], numbers.mean(0).tolist(), strict=True)),
                               "aligned": dict(zip(report["columns"], numbers[annotations].mean(0).tolist(),
                                                   strict=True)),
                               "slots": int(spans[:, 0].sum()), "edited_frames": int(spans[:, 1].sum()),
                               "edited_clips": int((spans[:, 0] > 0).sum()), "identical_to": exact_same}
        print(arm, report["arms"][arm], flush=True)
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    report["paired"] = {}
    for arm, values in all_errors.items():
        for baseline in ("v3", "uniform", arm.removesuffix("_ordered") + "_prior"):
            if arm == baseline or baseline not in all_errors:
                continue
            diff = values - all_errors[baseline]
            report["paired"][arm + "_minus_" + baseline] = {
                "full": paired_intervals(diff, dev.inputs),
                "aligned": paired_intervals(diff[annotations], group),
            }
    np.savez_compressed(args.output / "by_clip.npz", names=names, aligned=annotations, **all_errors)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
