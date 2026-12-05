"""Run the multilingual train/validation pipeline or generate a manual SOKE clip."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from slp.config import compose
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.paths import PROJECT_ROOT
from slp.utils.git import git_info
from slp.utils.seed import set_seed

from .data import index_clips, load_clip
from .pose import export_soke
from .method import load_inference, load_training_splits, predict, save_inference
from .training import STAGES, Trainer


def data_configs(names):
    return [yaml.safe_load((PROJECT_ROOT / "configs" / "data" / (n + ".yaml")).read_text())
            for n in names]


@torch.inference_mode()
def validate_checkpoint(args):
    trainer = load_inference(args.checkpoint, args.device)
    hp = trainer.hp
    metrics = compose("multimask_jepa_rae")["eval"]["metrics"]
    hand_mean, mean, std = [t.cpu() for t in trainer.export_buffers]
    report = {}
    names = args.data or hp["corpora"]
    for name, cfg in zip(names, data_configs(names)):
        split = load_sign_smplx_split(cfg, "val")
        clips = index_clips([split], hp["fps"], hp["source_fps"], limit=args.limit)
        keep = [c for c in clips if 2 <= c.length <= hp["max_frames"] and c.coverage == 1.0]
        if not keep:
            raise ValueError(f"No fully observed {name} clips for the SOKE evaluator")
        targets = [export_soke(load_clip(c, hand_mean, hp["fps"])[0], hand_mean, mean, std).numpy()
                   for c in keep]
        preds = predict(trainer, [c.item for c in keep])
        report[name] = evaluate(preds, targets, metrics) | {
            "clips": len(keep),
            "excluded_in_sample": len(clips) - len(keep),
            "length_mae_frames": float(np.mean([abs(len(p) - len(t))
                                                for p, t in zip(preds, targets)])),
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    fit = modes.add_parser("fit")
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--data", nargs="+")
    fit.add_argument("--until", choices=STAGES, default="length")
    fit.add_argument("--seed", type=int)
    fit.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    fit.add_argument("--cpu-threads", type=int)
    validate = modes.add_parser("validate", help="manual-only validation using repository SOKE metrics")
    validate.add_argument("--checkpoint", type=Path, required=True)
    validate.add_argument("--data", nargs="+")
    validate.add_argument("--limit", type=int, help="evenly spaced validation clips per corpus")
    validate.add_argument("--device")
    generate = modes.add_parser("generate")
    generate.add_argument("--checkpoint", type=Path, required=True)
    generate.add_argument("--text", required=True)
    generate.add_argument("--lang", choices=["de_DGS", "zh_CSL", "en_ASL"], required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--device")
    args = parser.parse_args(argv)
    if args.command == "validate":
        print(json.dumps(validate_checkpoint(args), indent=2))
        return
    if args.command == "generate":
        trainer = load_inference(args.checkpoint, args.device)
        pose = predict(trainer, [{"text": args.text, "lang": args.lang}], normalized=False)[0]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, soke_pose=pose, fps=trainer.hp["fps"])
        return

    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    cfg = compose("multimask_jepa_rae", None, args.override)
    names = args.data or cfg["method"]["corpora"]
    configs = data_configs(names)
    args.output.mkdir(parents=True, exist_ok=True)
    seed = cfg["method"]["seed"] if args.seed is None else args.seed
    config_dump = yaml.safe_dump(dict(method=cfg["method"], seed=seed, corpora=configs),
                                 sort_keys=False)
    recipe = args.output / "config.resolved.yaml"
    if recipe.exists() and recipe.read_text() != config_dump:
        raise ValueError("Resolved recipe differs from the existing experiment")
    recipe.write_text(config_dump)
    revision_path = args.output / "code.json"
    if not revision_path.exists():
        revision_path.write_text(json.dumps(git_info(), indent=2))
    # Deterministic data order/noise with the backend's default GPU attention kernels.
    set_seed(seed, deterministic=False)
    trainer = Trainer(cfg["method"], args.output, seed, log=lambda s: print(s, flush=True))
    train, val = load_training_splits(configs)
    trainer.fit(train, val, until=args.until)
    if args.until == "length":
        save_inference(trainer)


if __name__ == "__main__":
    main()
