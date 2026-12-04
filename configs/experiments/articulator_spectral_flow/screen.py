"""Run an equal-update PHOENIX dev comparison without test access."""

import argparse
import gc

import torch

from scripts.run import run_one
from slp.config import compose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=["flat", "parts", "temporal", "spectral"],
                        default=["flat", "parts", "spectral"])
    parser.add_argument("--event-gate", action="store_true")
    parser.add_argument("--band-normalization", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default="phoenix_smplx")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train-limit", type=int, default=1024, help="0 uses all training clips")
    parser.add_argument("--dev-limit", type=int, default=128, help="0 evaluates the entire dev split")
    parser.add_argument("--bucket-window-batches", type=int, default=0)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--coupling", choices=["independent", "pose_ot", "spectral_ot"], default="independent")
    parser.add_argument("--name-prefix", default="asf_screen")
    args = parser.parse_args()
    for mode in args.modes:
        cfg = compose("articulator_spectral_flow", args.data, [
            f"method.model.mode={mode}", f"method.optimization.epochs={args.epochs}",
            f"method.optimization.train_limit={args.train_limit}", f"method.optimization.val_limit={args.dev_limit}",
            f"method.model.event_gate={str(args.event_gate).lower()}",
            "method.optimization.batch_size=16", f"method.model.width={args.width}",
            f"method.optimization.bucket_window_batches={args.bucket_window_batches}",
            f"method.model.depth={args.depth}", "method.model.heads=4", "method.flow.detail_weight=0",
            f"method.flow.coupling={args.coupling}",
            f"method.flow.band_normalization={str(args.band_normalization).lower()}",
        ])
        label = mode + ("_event" if args.event_gate else "") + ("_bandnorm" if args.band_normalization else "")
        run_one(cfg, args.seed, f"{args.name_prefix}_{args.data}_{label}", "val",
                dev_limit=args.dev_limit or None)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
