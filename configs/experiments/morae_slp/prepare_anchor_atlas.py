"""Store train-only hand trajectories with signer and retrieval provenance."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from configs.experiments.morae_slp.build_proximal_oof import input_folds
from configs.experiments.morae_slp.prepare_anchor_set_cache import write_cache
from configs.experiments.morae_slp.prepare_receiver_oof import atlas
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from methods.morae_slp.receiver_slot_flow import hand_chart
from slp import geometry as G
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, choices=("phoenix", "csl"))
    p.add_argument("--receiver", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--train-spans", type=Path)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    train = load_sign_smplx_split(cfg, "train").inputs
    folds = {r["name"]: int(f) for r, f in zip(train, input_folds(train), strict=True)}
    pose, names, signers, texts, near, lengths, fold, by_word = atlas(args, cfg, folds)
    receiver = torch.load(args.receiver / "atlas.pt", weights_only=True, mmap=True)
    x = torch.from_numpy(pose)
    if not torch.equal(x.half(), receiver["poses"]):
        raise ValueError("Atlas order differs from the receiver cache")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = tuple(torch.as_tensor(a, device=device) for a in standard_pose())
    encoded = []
    # Three within-sign anchors retain onset-to-offset motion for each candidate.
    ticks = torch.tensor([2, 5, 9])
    for block in x.split(1024):
        q = hand_chart(block.index_select(1, ticks).to(device), stats)
        r = G.quat_to_matrix(q)[..., :2].flatten(-3)
        encoded.append(r.half().cpu())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_cache(args.output, {"poses": torch.cat(encoded), "names": names.tolist(),
                              "signers": signers.tolist(), "texts": texts.tolist(), "near": near.tolist(),
                              "length": torch.from_numpy(lengths), "fold": torch.from_numpy(fold),
                              "by_word": {k: torch.from_numpy(v) for k, v in by_word.items()}})
    print("atlas", len(x) - 1, "signs, shape", encoded[0].shape[1:], flush=True)


if __name__ == "__main__":
    main()
