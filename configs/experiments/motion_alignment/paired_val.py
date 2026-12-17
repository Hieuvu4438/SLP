"""Paired dev audit of SOKE JPE and kinematics on exported predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import (
    cluster_bootstrap_ci,
    dtw_cost,
    lowpass_kinematics,
    pairwise_part_cost,
)
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, SMPLXJoints


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--arms", nargs="+", default=["a4", "p07"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--siclip", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    ds = load_sign_smplx_split(yaml.safe_load(open("configs/data/phoenix_smplx.yaml")), "val")
    ids = [x["name"] for x in ds.inputs]
    clusters = [x.rsplit("-", 1)[0] for x in ids]
    if args.siclip:
        siclip = json.loads(args.siclip.read_text())
        assert siclip["ids"] == ids
    fk = SMPLXJoints("cpu")

    def dynamics(parts):
        j, left, right = parts
        body = j[:, UPPER_BODY_IDX] - j[:, :1]
        hand = torch.cat((left - left[:, :1], right - right[:, :1]), 1)
        return [*lowpass_kinematics(body.numpy()), *lowpass_kinematics(hand.numpy())]

    baseline = {}
    numbers = {}
    gt = [fk(x, chunk=48) for x in ds.targets]
    kin = np.mean([dynamics(x) for x in gt], axis=0)
    for arm in args.arms:
        values = []
        with np.load(args.folder / f"{arm}.npz", allow_pickle=False) as src:
            assert set(src.files) == set(ids)
            for name, parts in zip(ids, gt, strict=True):
                pred = fk(src[name], chunk=48)
                body = dtw_cost(pairwise_part_cost(pred[0], parts[0], UPPER_BODY_IDX))[0]
                hand = np.mean([dtw_cost(pairwise_part_cost(pred[i], parts[i]))[0] for i in (1, 2)])
                all_jpe = dtw_cost(pairwise_part_cost(pred[0], parts[0]))[0]
                values.append([body, hand, all_jpe, *(np.asarray(dynamics(pred)) / kin)])
        rows = dict(
            zip(
                ["body", "hand", "all", "speed_b", "acc_b", "speed_h", "acc_h"],
                np.array(values).T,
                strict=True,
            )
        )
        if args.siclip:
            rows["R1"] = 100.0 * (np.asarray(siclip["scores"][arm]["ranks_zero_based"]) == 0)
        if not baseline:
            baseline = rows
        numbers[arm] = {}
        for key, v in rows.items():
            groups = np.arange(len(ids)) // siclip["batch_size"] if key == "R1" else clusters
            numbers[arm][key] = {
                "mean": v.mean(),
                "delta_ci95": cluster_bootstrap_ci(v - baseline[key], groups, n_boot=10000)[:3],
            }
        print(arm, numbers[arm], flush=True)
        args.out.write_text(json.dumps(numbers, indent=2) + "\n")


if __name__ == "__main__":
    main()
