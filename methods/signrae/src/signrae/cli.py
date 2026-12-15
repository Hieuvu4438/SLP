"""Run the SignRAE recipe used for the reported benchmark rows."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from .autoencoder import LatentSpace
from .data import ConcatSplit, load_split
from .evaluate import SMPLXJoints, evaluate
from .method import Method
from .stages import calibrate, load_jepa, save_space, space_spec, train_autoencoder, train_jepa
from .training import RunContext

CONFIG = Path(__file__).with_name("config.yaml")
ASSETS = Path("third_party/SOKE/deps")


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_device(requested: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested


def seed_run(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def start_run(out: Path, seed: int, config: dict) -> RunContext:
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return RunContext(out, seed, logging.getLogger("signrae"))


def pretrain(args, config: dict, stats: Path) -> None:
    hp = config["method"]
    if args.mask_policy != "units":
        hp["jepa"]["mask"] = {**hp["jepa"]["mask"], "policy": args.mask_policy}
    device = torch.device(resolve_device(args.device))
    names = list(config["datasets"])
    datasets = config["datasets"].values()
    train = ConcatSplit([load_split(data, "train", stats) for data in datasets])
    val = ConcatSplit([load_split(data, "val", stats) for data in datasets])
    val_limit = hp["val_limit"] * len(names)
    ctx = start_run(args.out, args.seed, {"method": hp, "seed": args.seed, "datasets": names,
                                         "stage": args.stage, "init_jepa": str(args.jepa)})
    if args.stage == "jepa":
        train_jepa(train, val, hp, device, hp["precision"], ctx, args.out / "jepa.pt",
                   val_limit=val_limit)
        return

    jepa, arch = load_jepa(args.jepa, device)
    spec = space_spec(hp, arch)
    torch.manual_seed(args.seed)
    space = LatentSpace(**spec).to(device)
    space.load_teacher(jepa)
    del jepa
    path = args.out / "ae.pt"
    train_autoencoder(space, spec, train, val, hp, device, hp["precision"], ctx, path,
                      val_limit=val_limit)
    space.eval().requires_grad_(False)
    info = calibrate(space, train, hp, device)
    save_space(space, spec, path, {"calibration": info, "data": names, "init_jepa": str(args.jepa)})


def train(args, config: dict, stats: Path) -> None:
    recipe = config["runs"][args.recipe]
    dataset = recipe["dataset"]
    hp = copy.deepcopy(config["method"])
    hp["device"] = args.device
    hp["init_ae"] = str(args.ae.resolve())
    hp["init_flow"] = str(args.flow.resolve()) if args.flow else None
    hp["latent"]["recalibrate"] = args.recipe != "csl_stage2"
    hp["flow"].update({k: recipe[k] for k in ("updates", "lr", "warmup_updates") if k in recipe})
    hp["sampler"]["temperature"] = recipe.get("temperature", 1.0)
    data = config["datasets"][dataset]
    train_split = load_split(data, "train", stats)
    dev = load_split(data, "val", stats)
    cfg = {"method": hp, "data": {"name": dataset, **data}, "recipe": args.recipe, "seed": args.seed}
    ctx = start_run(args.out, args.seed, cfg)
    Method(cfg, ctx).fit(train_split, dev)


def predict(args, config: dict, stats: Path) -> None:
    cfg = load_config(args.run / "config.yaml")
    cfg["method"]["device"] = args.device
    sampler = cfg["method"]["sampler"]
    if (cfg.get("recipe") == "csl_stage1" or sampler.get("solver", "euler") != "euler"
            or sampler.get("cfg_scale", 1) != 1 or sampler.get("ensemble", 1) != 1
            or sampler.get("length_scale", 1) != 1 or sampler.get("lengths_from_npz")):
        raise ValueError("The benchmark uses the final single-sample Euler recipe")
    if args.input:
        with args.input.open(encoding="utf-8") as handle:
            inputs = [json.loads(line) for line in handle if line.strip()]
    else:
        dataset = config["datasets"][cfg["data"]["name"]]
        inputs = load_split(dataset, args.split, stats).inputs
    if not inputs:
        raise ValueError("No input sentences")
    ctx = RunContext(args.out.parent, cfg["seed"], logging.getLogger("signrae"))
    model = Method(cfg, ctx)
    model.load_checkpoint(args.run / "checkpoints" / "model.pt")
    poses = model.predict(inputs)
    keys = [str(item.get("name", i)).replace("/", "__") for i, item in enumerate(inputs)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **dict(zip(keys, poses, strict=True)))


def score(args, config: dict, stats: Path) -> None:
    split = load_split(config["datasets"][args.dataset], args.split, stats)
    keys = [item["name"].replace("/", "__") for item in split.inputs]
    with np.load(args.predictions, allow_pickle=False) as pack:
        if len(keys) != len(set(keys)) or set(pack.files) != set(keys):
            raise ValueError("Prediction IDs must exactly match the selected split")
        predictions = [pack[key] for key in keys]
    model_dir = os.environ.get("SLP_SMPLX_DIR", str(ASSETS / "smpl_models"))
    fk = SMPLXJoints(model_dir, stats, resolve_device(args.device))
    print(json.dumps(evaluate(predictions, split.targets, fk), indent=2))


def main(argv: list[str] | None = None) -> None:
    config = load_config(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    stages = commands.add_parser("pretrain", help="fit Sign-JEPA or the compact autoencoder")
    stages.add_argument("stage", choices=("jepa", "ae"))
    stages.add_argument("--jepa", type=Path)
    stages.add_argument("--mask-policy", choices=("units", "jcw"), default="units",
                        help="Sign-JEPA masking: the released joint/chain/hand units, or an "
                             "equal J / C_h / W mixture")
    stages.add_argument("--out", type=Path, required=True)
    stages.set_defaults(action=pretrain)

    fit = commands.add_parser("train", help="fit one dataset-specific flow")
    fit.add_argument("recipe", choices=tuple(config["runs"]))
    fit.add_argument("--ae", type=Path, required=True)
    fit.add_argument("--flow", type=Path, help="stage-one model.pt for the CSL continuation")
    fit.add_argument("--out", type=Path, required=True)
    fit.set_defaults(action=train)

    generate = commands.add_parser("predict", help="generate poses with a trained flow")
    generate.add_argument("--run", type=Path, required=True)
    source = generate.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="JSONL with name, text and lang")
    source.add_argument("--split", choices=("val", "test"))
    generate.add_argument("--out", type=Path, required=True, help="destination .npz file")
    generate.set_defaults(action=predict)

    measure = commands.add_parser("evaluate", help="score the four reported DTW metrics")
    measure.add_argument("dataset", choices=tuple(config["datasets"]))
    measure.add_argument("--predictions", type=Path, required=True)
    measure.add_argument("--split", choices=("val", "test"), default="test")
    measure.set_defaults(action=score)

    for command in (stages, fit, generate, measure):
        command.add_argument("--device", default="auto")
    for command in (stages, fit):
        command.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "pretrain" and args.stage == "ae" and args.jepa is None:
        parser.error("pretrain ae requires --jepa")
    if args.command == "pretrain" and args.stage == "ae" and args.mask_policy != "units":
        parser.error("--mask-policy only applies to pretrain jepa")
    if args.command == "train" and (args.recipe == "csl_stage2") != bool(args.flow):
        parser.error("--flow is required for csl_stage2 and used only there")
    if args.command == "predict" and args.out.suffix != ".npz":
        parser.error("predict --out must have an .npz extension")
    if resolve_device(args.device) == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed_run(getattr(args, "seed", 0))
    stats = Path(os.environ.get("SLP_SOKE_STATS", str(ASSETS / "stats"))).expanduser()
    args.action(args, config, stats)
