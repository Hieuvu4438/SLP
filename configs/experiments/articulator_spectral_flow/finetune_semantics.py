"""Compare an auxiliary training change with equal-update continuation."""

import argparse
import gc
from pathlib import Path

import torch

from scripts.run import run_one
from slp.config import compose, deep_merge, load_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    ablation = parser.add_mutually_exclusive_group(required=True)
    ablation.add_argument("--teacher", type=Path)
    ablation.add_argument("--text-last-layers", type=int)
    ablation.add_argument("--handshape-weight", type=float)
    ablation.add_argument("--endpoint-jpe-weight", type=float)
    ablation.add_argument("--trajectory-weight", type=float)
    ablation.add_argument("--caption-response-weight", type=float)
    ablation.add_argument("--rotation-paths", action="store_true")
    ablation.add_argument("--retrieval-tokens", type=int)
    parser.add_argument("--sampler-steps", type=int)
    parser.add_argument("--retrieval-representative", choices=("first", "medoid"), default="first")
    parser.add_argument("--retrieval-source-time", type=float, default=0.)
    donor_augmentation = parser.add_mutually_exclusive_group()
    donor_augmentation.add_argument("--retrieval-source-dropout", type=float, default=0.)
    donor_augmentation.add_argument("--retrieval-source-uniform-mix", type=float, default=0.,
                                    help="probability of using a uniform [0, 1] donor gain during training")
    parser.add_argument("--retrieval-proximal-gain", type=float, default=1.)
    parser.add_argument("--retrieval-dc-gain", type=float, default=1.)
    parser.add_argument("--retrieval-dynamics-gain", type=float, default=1.)
    parser.add_argument("--seed", type=int, help="fine-tune seed, defaults to source checkpoint's seed")
    parser.add_argument("--only-arm", help="run one named arm when matched outputs already exist")
    parser.add_argument("--caption-response-pairs", type=int, default=4)
    parser.add_argument("--text-lr", type=float, default=2e-5)
    parser.add_argument("--name", default="asf_semantic_ablation")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight", type=float, default=0.5)
    parser.add_argument("--dev-limit", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--bucket-window-batches", type=int, default=8)
    parser.add_argument("--text-cache-mib", type=int, help="default 512 for frozen mBART, otherwise 0")
    args = parser.parse_args()
    donor_gains = (args.retrieval_proximal_gain, args.retrieval_dc_gain, args.retrieval_dynamics_gain)
    source_probabilities = (args.retrieval_source_dropout, args.retrieval_source_uniform_mix)
    if (args.epochs < 1 or min(args.lr, args.weight, args.text_lr) <= 0 or
            (args.text_last_layers is not None and args.text_last_layers < 1) or
            any(w is not None and not 0 < w < float("inf")
                for w in (args.handshape_weight, args.trajectory_weight, args.caption_response_weight,
                          args.endpoint_jpe_weight)) or
            args.caption_response_pairs < 1 or not 0 <= args.retrieval_source_time < 1 or
            not all(0. <= probability < 1. for probability in source_probabilities) or
            (any(source_probabilities) and not args.retrieval_source_time) or
            ((args.retrieval_source_time or args.retrieval_representative != "first")
             and not args.retrieval_tokens) or
            not all(0. <= gain <= 1. for gain in donor_gains) or
            (any(gain != 1. for gain in donor_gains) and not args.retrieval_source_time) or
            (args.seed is not None and args.seed < 0) or
            any(n is not None and n < 1 for n in (args.retrieval_tokens, args.sampler_steps)) or
            min(args.dev_limit, args.train_limit, args.bucket_window_batches, args.text_cache_mib or 0) < 0):
        parser.error("checks require positive epochs, LR, weight and non-negative limits")
    if not (args.checkpoints / "model.pt").is_file():
        parser.error("provide a trained ASF checkpoint")
    if args.teacher and not args.teacher.is_file():
        parser.error("provide a valid monolingual pose translator teacher")
    source = load_yaml(args.checkpoints.parent / "config.yaml")
    if source["method_name"] != "articulator_spectral_flow" or source["method"]["optimization"].get("multilingual"):
        parser.error("initialization requires a monolingual ASF source run")
    cfg = deep_merge(compose(source["method_name"], source["data"]["name"], []), source)
    text = cfg["method"]["text"]
    suffix = cfg["method"]["optimization"].get("text_last_layers", 0)
    if args.text_last_layers is not None and (suffix or text["backend"] != "mbart" or text["finetune"]):
        parser.error("suffix ablation requires a source checkpoint with frozen mBART")
    if args.text_last_layers is not None and args.text_cache_mib:
        parser.error("use uncached mBART for a matched suffix ablation")
    cache_default = 512 if text["backend"] == "mbart" and not (text["finetune"] or suffix or args.text_last_layers) else 0
    cfg["method"]["optimization"].update({
        "initialize_from": str(args.checkpoints.resolve()), "resume_from": None,
        "selection": "last", "epochs": args.epochs, "lr": args.lr,
        "train_limit": args.train_limit, "val_limit": args.dev_limit,
        "bucket_window_batches": args.bucket_window_batches,
        "text_cache_mib": cache_default if args.text_cache_mib is None else args.text_cache_mib,
    })
    if args.sampler_steps is not None:
        cfg["method"]["sampler"]["steps"] = args.sampler_steps
    if args.rotation_paths:
        arms = [(path, {"flow": {"rotation_path": path}})
                for path in ("linear", "projected_chord", "geodesic")]
    elif args.retrieval_tokens is not None:
        if cfg["method"].get("retrieval_tokens"):
            parser.error("retrieval ablation resumes from a checkpoint without the retrieval adapter")
        if args.retrieval_source_time:
            cfg["method"]["flow"]["text_dropout"] = 0.
        arms = [("control", {"retrieval_tokens": 0}),
                ("retrieval", {"retrieval_tokens": args.retrieval_tokens,
                               "retrieval_representative": args.retrieval_representative,
                               "retrieval_source_time": args.retrieval_source_time,
                               "retrieval_source_dropout": args.retrieval_source_dropout,
                               "retrieval_source_uniform_mix": args.retrieval_source_uniform_mix,
                               "retrieval_proximal_gain": args.retrieval_proximal_gain,
                               "retrieval_dc_gain": args.retrieval_dc_gain,
                               "retrieval_dynamics_gain": args.retrieval_dynamics_gain})]
    elif args.caption_response_weight is not None:
        arms = [("control", {"flow": {"caption_response_weight": 0.0}}),
                ("caption_response", {"flow": {"caption_response_weight": args.caption_response_weight,
                                               "caption_response_pairs": args.caption_response_pairs}})]
    elif any(x is not None for x in (args.handshape_weight, args.trajectory_weight, args.endpoint_jpe_weight)):
        label = next(key for key in ("handshape", "trajectory", "endpoint_jpe")
                     if getattr(args, f"{key}_weight") is not None)
        key = f"{label}_weight"
        arms = [("control", {"flow": {key: 0.0}}),
                (label, {"flow": {key: getattr(args, key)}})]
    else:
        control = {"flow": {"semantic_weight": 0.0, "semantic_checkpoint": None}}
        if args.teacher:
            candidate = ("semantic", {"flow": {"semantic_weight": args.weight,
                                               "semantic_checkpoint": str(args.teacher.resolve())}})
        else:
            candidate = ("text_tuned", deep_merge(control, {"optimization": {
                "text_last_layers": args.text_last_layers, "text_lr": args.text_lr,
            }}))
        arms = [("control", control), candidate]
    if args.only_arm and args.only_arm not in dict(arms):
        parser.error("--only-arm must name an arm in this ablation")
    seed = source["seed"] if args.seed is None else args.seed
    for name, overrides in arms:
        if args.only_arm and name != args.only_arm:
            continue
        run_cfg = deep_merge(cfg, {"method": overrides})
        run_one(run_cfg, seed, f"{args.name}_{name}", "val", dev_limit=args.dev_limit or None)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
