"""Test a frozen local lexical reader as supervision on generated hand endpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_receiver_slot_flow import (
    fit,
    generate,
    native_motion,
    pose_chart,
    score,
)
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, gloss_error, joint_data
from configs.experiments.morae_slp.pilot_segmental_grounding import articulated_representation, normalize, partition
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from methods.morae_slp.receiver_slot_flow import write_chart
from methods.morae_slp.segmental_grounding import LocalGlossEvidence, gloss_loss
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.fingertip_fk import SigningEndpointLoss


class EndpointSupervision:
    def __init__(self, checkpoint, vocabulary, device, stats, coefficient, shape_weight):
        state = torch.load(checkpoint, weights_only=True, map_location=device)
        self.stats = stats
        self.rig = SigningEndpointLoss(None).to(device).eval()
        self.model = LocalGlossEvidence(len(state["offset"][0]), vocabulary).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.model.requires_grad_(False)
        self.moments = state["offset"]
        self.coefficient = coefficient
        self.shape_weight = shape_weight

    def __call__(self, source, generated, target, words, bounds):
        pose = write_chart(source, generated, self.stats)
        features = normalize(articulated_representation(pose, self.rig), self.moments)
        loss = features.new_zeros(())
        if self.coefficient:
            scores = self.model(features, words)
            loss = self.coefficient * gloss_loss(scores, words, bounds)
        if self.shape_weight:
            with torch.no_grad():
                ref = normalize(articulated_representation(target, self.rig), self.moments)
            loss = loss + self.shape_weight * F.smooth_l1_loss(features[..., -30:], ref[..., -30:], beta=.5)
        return loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--readers", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=700)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--clips", type=int, default=160)
    p.add_argument("--coefficient", type=float, default=.08)
    p.add_argument("--shape-weight", type=float, default=0.)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml("configs/data/phoenix_smplx.yaml")
    fit_set = load_sign_smplx_split(cfg, "train")
    dev_set = load_sign_smplx_split(cfg, "val")
    bank, dev, library = (torch.load(args.cache / f"{key}.pt", weights_only=True, mmap=True)
                          for key in ("fit", "dev", "atlas"))
    train, _ = partition(bank["names"], fit_set.inputs, dev_set.inputs)
    fit_data = {key: bank[key][train].to(device) for key in ("words", "donors", "coarse", "target", "bounds")}
    stats = tuple(torch.as_tensor(x, device=device) for x in standard_pose())
    atlas = pose_chart(library["poses"].to(device), stats).half()
    args.vocabulary = max(library["vocab"].values()) + 1
    auxiliary = EndpointSupervision(args.teacher, args.vocabulary, device, stats, args.coefficient, args.shape_weight)
    control = None
    if args.shape_weight:
        control = EndpointSupervision(args.teacher, args.vocabulary, device, stats, 0., args.shape_weight)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {"data": "phoenix", "scope": "official dev subsample", "teacher": str(args.teacher),
               "fit_clips": len(train), "coefficient": args.coefficient, "shape_weight": args.shape_weight,
               "updates": args.updates,
               "receiver_nfe": 3, "hand_nfe": 2, "fixed_uniform_plan": True, "arms": {}}
    models = {}
    for label, loss in (("geometry", control), ("lexical", auxiliary)):
        print("fit", label, flush=True)
        models[label] = fit(args, fit_data, atlas, stats, "coarse", auxiliary=loss)
        torch.save(models[label].state_dict(), args.output / f"{label}.pt")
    del fit_data
    val = dev["coarse"]
    names = [r["name"] for r in dev_set.inputs]
    if names != val["predicted"]["names"]:
        raise ValueError("Different evaluation manifests")
    ids = np.sort(np.random.default_rng(6546).choice(len(names), min(args.clips, len(names)), replace=False))
    rows = [dev_set.inputs[i] for i in ids]
    refs = joint_data([dev_set.targets[i] for i in ids])
    speed = dynamics_of(refs)
    info = json.loads((args.cache / "data.json").read_text())
    with np.load(info["coarse_dev"], allow_pickle=False) as f:
        raw = [f[names[i] if names[i] in f else names[i].replace("/", "__")] for i in ids]
    uncertainty = torch.as_tensor(ids, dtype=torch.long)
    original = score(args, "coarse", rows, raw, refs, speed, None, args.output, results)
    results["arms"]["coarse"]["independent_pose_ctc_wer"] = gloss_error(
        device, raw, {"rows": fit_set.inputs}, {"rows": rows}, args.readers,
    )
    comparisons = {}
    for key, field in models.items():
        delta = generate(field, val, uncertainty, atlas, stats, fixed=True, raw=False)
        poses = native_motion(raw, delta, stats)
        comparisons[key] = score(args, key, rows, poses, refs, speed, original, args.output, results)
        results["arms"][key]["independent_pose_ctc_wer"] = gloss_error(
            device, poses, {"rows": fit_set.inputs}, {"rows": rows}, args.readers,
        )
        print(key, results["arms"][key]["independent_pose_ctc_wer"], flush=True)
    results["lexical_minus_geometry"] = paired_intervals(comparisons["lexical"] - comparisons["geometry"], rows)
    results["columns"] = list(results["arms"]["coarse"]["scores"])
    (args.output / "scores.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
