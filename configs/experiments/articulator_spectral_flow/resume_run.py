"""Resume a dev experiment with its model, optimizer, data and RNG state."""

import argparse
from pathlib import Path

import torch

from scripts.run import run_one
from slp.config import load_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--epochs", required=True, type=int, help="total epochs including the source run")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    path = args.checkpoints.resolve()
    state_path = path / "training.pt"
    if not state_path.is_file() or not (path / "model.pt").is_file():
        parser.error("resume requires both training.pt and model.pt")
    cfg = load_yaml(path.parent / "config.yaml")
    if cfg["method_name"] != "articulator_spectral_flow" or cfg["eval_split"] != "val":
        parser.error("resume requires an ASF dev checkpoint")

    with torch.no_grad():
        state = torch.load(state_path, weights_only=True, map_location="cpu", mmap=True)
        previous_epoch = state["epoch"]
        previous_step = state["step"]
        del state
    if args.epochs <= previous_epoch:
        parser.error(f"total epochs must exceed the checkpoint's {previous_epoch} epochs")

    opt = cfg["method"]["optimization"]
    opt.update(epochs=args.epochs, resume_from=str(path), initialize_from=None)
    print(f"Continuing epoch {previous_epoch}, step {previous_step}, through epoch {args.epochs}", flush=True)
    run_one(cfg, cfg["seed"], args.name, "val", dev_limit=opt["val_limit"] or None)


if __name__ == "__main__":
    main()
