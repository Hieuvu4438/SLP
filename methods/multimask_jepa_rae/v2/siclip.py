"""Run the released MaDiS SiCLIP against a hash-verified PHOENIX prediction archive."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from slp.data.sign_smplx import madis_crop
from slp.paths import PROJECT_ROOT

from ..soke_eval import PHOENIX_RAW, annotation_path, read_annotations, sha256, test_audit, write_json

MADIS = PROJECT_ROOT / "third_party/MaDiS"


def align_archive(evaluation, raw_root):
    report = json.loads((evaluation/"metrics.json").read_text())
    split = report["split"]
    if split not in ("val", "test") or report["dataset"] != "phoenix_smplx":
        raise ValueError("This SiCLIP adapter expects a PHOENIX development or locked test archive")
    path = evaluation / "predictions_25fps.npz"
    if sha256(path) != report["predictions_sha256"]:
        raise ValueError("Prediction archive digest differs from the geometry report")
    if sha256(annotation_path(raw_root, split)) != report["annotation_sha256"]:
        raise ValueError("PHOENIX annotations differ from the geometry report")
    keys = report["ids"]
    if len(set(keys)) != len(keys) or not keys:
        raise ValueError("Invalid clip list")
    key_set = set(keys)
    annotations = read_annotations(raw_root, split)
    rows = []
    with np.load(path, allow_pickle=False) as predictions:
        if set(predictions.files) != key_set:
            raise ValueError("Prediction archive and declared cohort disagree")
        # Official evaluation batches follow annotation order, with 45 candidates per batch.
        for info in annotations:
            key = info["name"].replace("/", "__")
            if key in key_set:
                pose = predictions[key]
                if (not len(pose) or pose.ndim != 2 or pose.shape[1] != 133
                        or not np.isfinite(pose).all()):
                    raise ValueError(f"Invalid SiCLIP pose {key}")
                rows.append((key, info["text"], torch.from_numpy(
                    madis_crop(pose, lo=40, hi=400, unit=4).astype(np.float32))))
    if len(rows) != len(keys) or (split == "test" and len(rows) != len(annotations)):
        raise ValueError("Incomplete SiCLIP test cohort or unmatched IDs")
    return report, rows


@torch.inference_mode()
def evaluate(args):
    from omegaconf import OmegaConf

    from mGPT.config import get_module_config
    from mGPT.data.build_data import build_data
    from mGPT.metrics.clip import CLIPMetrics
    from mGPT.models.build_model import build_model
    from mGPT.utils.load_checkpoint import load_pretrained

    geometry, rows = align_archive(args.evaluation, args.raw_root)
    cfg_dir = args.madis_root / "configs"
    setting = cfg_dir / "evaluator/clip_test_phoenix.yaml"
    cfg = get_module_config(
        OmegaConf.merge(OmegaConf.load(cfg_dir/"default.yaml"), OmegaConf.load(setting)), str(cfg_dir)
    )
    root = args.madis_root / "hf_assets"
    cfg.TRAIN.PRETRAINED_VAE = str(root / "tokenizer.ckpt")
    cfg.TEST.CHECKPOINTS = str(root / "siclip.ckpt")
    cfg.DATASET.H2S.MEAN_PATH = str(root / "mean.pt")
    cfg.DATASET.H2S.STD_PATH = str(root / "std.pt")
    cfg.TEST.SPLIT = geometry["split"]
    cfg.FOLDER = str(args.evaluation / "siclip_output")
    # Construct datamodule metadata only. Annotation rows and archive supply the exact scored inputs.
    dm = build_data(cfg, phase="test")
    model = load_pretrained(cfg, build_model(cfg, dm), phase="test").to(args.device).eval()
    metric = CLIPMetrics().to(args.device)
    batch_size = int(cfg.TEST.BATCH_SIZE)
    for start in range(0, len(rows), batch_size):
        keys, text, poses = zip(*rows[start:start + batch_size])
        batch = {"text": list(text), "length": [len(x) for x in poses],
                 "motion": pad_sequence(poses, batch_first=True).to(args.device)}
        sim = model.val_clip_forward(batch)
        metric.update(sim, ["phoenix"] * len(keys), list(keys))
    release = subprocess.check_output(
        ["git", "-C", str(args.madis_root), "rev-parse", "HEAD"], text=True).strip()
    result = {"split": geometry["split"], "clips": len(rows), "batch_size": batch_size,
              "cohort": "full_split" if len(rows) == geometry["official_split_clips"] else "dev_subset",
              "batch_order": "original PHOENIX annotation order; final batch retained",
              "scorer": "MaDiS released SiCLIP pose-to-text in-batch retrieval",
              "madis_release": release, "scorer_checkpoint_sha256": sha256(root/"siclip.ckpt"),
              "tokenizer_checkpoint_sha256": sha256(root/"tokenizer.ckpt"),
              "config_sha256": sha256(setting), "annotation_sha256": geometry["annotation_sha256"],
              "predictions_sha256": geometry["predictions_sha256"],
              "scores": {k: float(v) for k, v in metric.compute().items() if k.startswith("phoenix_")}}
    write_json(args.evaluation / "siclip.json", result)
    if geometry["split"] == "test":
        test_audit("test_siclip_completed", result)
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evaluation", type=Path, required=True)
    cli.add_argument("--raw-root", type=Path, default=PHOENIX_RAW)
    cli.add_argument("--madis-root", type=Path, default=MADIS)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args(argv)
    if Path.cwd() != args.madis_root.resolve():
        raise ValueError("Run from the MaDiS directory to resolve its pinned local assets")
    print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()
