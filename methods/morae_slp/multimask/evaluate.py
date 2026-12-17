"""Evaluate a trained MoRAE V3 + Multi-Mask flow checkpoint on a chosen split without retraining.

``train.py`` only scores DEV. This CLI loads ``<flow-dir>/checkpoints/model.pt`` (the compact latent
and the generator are inside it) and the ``config.yaml`` written next to it, generates the requested
split with the saved sampler settings, and scores it with the shared SOKE evaluator.

``--split test`` follows the repository protocol (docs/experiment_protocol.md): it refuses a dirty
git tree unless ``--allow-dirty`` is given (the result is then marked non-reportable) and appends an
entry to ``results/test_access_log.jsonl`` exactly like ``scripts/run.py``.

Example:
    python -u -m methods.morae_slp.multimask.evaluate \
        --flow-dir outputs/morae_slp/multimask/v3_jcw_seed0/run/flow/phoenix_smplx --split val
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from slp import config as config_lib
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.paths import TEST_ACCESS_LOG
from slp.tracking.run import RunContext
from slp.utils.git import git_info
from slp.utils.logging import get_logger
from slp.utils.seed import set_seed

from ..v3.method import Method


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flow-dir", required=True, help="Stage 3 directory with config.yaml and "
                                                     "checkpoints/model.pt")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--allow-dirty", action="store_true",
                   help="allow --split test with uncommitted changes (NOT reportable)")
    p.add_argument("--limit", type=int, default=None,
                   help="score only the first N clips (validation split only)")
    p.add_argument("--seed", type=int, default=None, help="default: seed stored in config.yaml")
    return p.parse_args(argv)


def refuse_dirty_test(split: str, dirty: bool, allow_dirty: bool) -> None:
    """Same rule as scripts/run.py: reportable test numbers need a clean, committed tree."""
    if split == "test" and dirty and not allow_dirty:
        raise SystemExit("Refusing to evaluate on TEST with a dirty git tree. Commit first "
                         "(or pass --allow-dirty for a non-reportable check).")


def append_test_access(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.limit is not None and (args.split != "val" or args.limit < 1):
        raise SystemExit("--limit needs a positive value and --split val")
    git = git_info()
    refuse_dirty_test(args.split, git["dirty"], args.allow_dirty)

    flow_dir = Path(args.flow_dir).resolve()
    checkpoint = flow_dir / "checkpoints" / "model.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"Missing checkpoint {checkpoint}")
    cfg = config_lib.load_yaml(flow_dir / "config.yaml")
    seed = int(cfg["seed"] if args.seed is None else args.seed)
    cfg = {**cfg, "eval_split": args.split}

    out_dir = flow_dir / f"eval_{args.split}{'' if args.limit is None else f'_first{args.limit}'}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(f"morae_multimask.eval.{args.split}", out_dir / "log.txt")
    ctx = RunContext(out_dir, seed, logger)
    set_seed(seed, True)

    split = load_sign_smplx_split(cfg, args.split)
    inputs, targets = split.inputs, split.targets
    if args.limit is not None:
        inputs, targets = inputs[:args.limit], [targets[i] for i in range(min(args.limit, len(inputs)))]

    method = Method(cfg, ctx)
    method.load(flow_dir / "checkpoints")
    logger.info("Evaluating %d %s clips from %s", len(inputs), args.split, checkpoint)
    t0 = time.monotonic()
    preds = method.predict(inputs)
    gen_seconds = time.monotonic() - t0
    np.savez_compressed(out_dir / "predictions.npz",
                        **{str(item.get("name", i)): np.asarray(p, dtype=np.float32)
                           for i, (item, p) in enumerate(zip(inputs, preds, strict=True))})
    scores = evaluate(preds, targets, cfg["eval"]["metrics"])
    elapsed = time.monotonic() - t0

    reportable = not git["dirty"]
    result = {**scores, "split": args.split, "n_clips": len(inputs), "seed": seed,
              "generation_seconds": gen_seconds, "wall_seconds": elapsed,
              "checkpoint_sha256": file_sha256(checkpoint), "commit": git["commit"],
              "git_dirty": git["dirty"], "reportable": reportable and args.limit is None}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    (out_dir / "meta.json").write_text(json.dumps(
        {"command": " ".join(sys.argv), "git": git, "time": datetime.now().isoformat(timespec="seconds")},
        indent=2))
    logger.info("[%s] %s", args.split, " ".join(f"{k}={v:.4f}" for k, v in scores.items()))

    if args.split == "test":
        append_test_access(TEST_ACCESS_LOG, {
            "time": datetime.now().isoformat(timespec="seconds"),
            "experiment": cfg.get("experiment", flow_dir.name), "method": cfg["method_name"],
            "data": cfg["data"]["name"], "seed": seed, "commit": git["commit"],
            "run_dir": str(out_dir), "metrics": scores,
        })
    return result


if __name__ == "__main__":
    main()
