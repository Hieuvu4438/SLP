"""Score matched SLP motion archives with the released MaDiS SiCLIP checkpoint.

Run in the existing MaDiS Python environment with this repository's src on
PYTHONPATH. Retrieval is pose-to-text within each configured batch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
import yaml

from slp.data.sign_smplx import load_sign_smplx_split, load_stats, madis_crop

ROOT = Path(__file__).resolve().parents[3]
RELEASE = ROOT / "third_party/MaDiS"
DATASETS = {"phoenix": "phoenix_smplx", "csl": "csl_smplx", "how2sign": "how2sign_smplx_soke"}


def prepare(corpus, paths):
    cfg = yaml.safe_load((ROOT / "configs/data" / f"{DATASETS[corpus]}.yaml").read_text())
    cfg["data"]["root"] = str(ROOT / cfg["data"]["root"])
    cfg["data"]["stats"] = str(ROOT / cfg["data"]["stats"])
    dev = load_sign_smplx_split(cfg, "val")
    mapping = {row["name"]: i for i, row in enumerate(dev.inputs)}
    expected = set(mapping)
    variants = {}
    for tag, path in paths.items():
        with np.load(path, allow_pickle=False) as archive:
            if not variants:
                keys = set(archive.files)
                if not keys or not keys <= expected:
                    raise ValueError(f"{path} must contain only official dev IDs")
                # Keep the release's unshuffled order inside its retrieval batches.
                names = [name for name in mapping if name in keys]
                ids = [mapping[name] for name in names]
                texts = [dev.inputs[i]["text"] for i in ids]
                targets = [dev.targets[i] for i in ids]
            elif set(archive.files) != keys:
                raise ValueError(f"Different cohort in {path}")
            variants[tag] = [archive[name] for name in names]
    variants["ground_truth"] = targets
    variants["static_zero_pose"] = [np.zeros_like(x) for x in targets]
    return names, texts, variants, load_stats(cfg["data"]["stats"])


def load_scorer(corpus):
    sys.path.insert(0, str(RELEASE))
    os.chdir(RELEASE)
    from mGPT.config import get_module_config
    from mGPT.data.build_data import build_data
    from mGPT.models.build_model import build_model
    from mGPT.utils.load_checkpoint import load_pretrained
    from omegaconf import OmegaConf

    default = OmegaConf.load("configs/default.yaml")
    scorer = OmegaConf.load(f"configs/evaluator/clip_test_{corpus}.yaml")
    cfg = get_module_config(OmegaConf.merge(default, scorer), "configs")
    cfg = OmegaConf.merge(cfg, OmegaConf.load("configs/assets.yaml"))
    cfg.DEBUG = False
    cfg.TRAIN.PRETRAINED_VAE = "hf_assets/tokenizer.ckpt"
    cfg.TEST.CHECKPOINTS = "hf_assets/siclip.ckpt"
    cfg.DATASET.H2S.MEAN_PATH = "hf_assets/mean.pt"
    cfg.DATASET.H2S.STD_PATH = "hf_assets/std.pt"
    data = build_data(cfg, phase="test")
    model = build_model(cfg, data)
    load_pretrained(cfg, model, phase="test")
    stats = data.hparams.mean.numpy(), data.hparams.std.numpy()
    crop = (cfg.DATASET.H2S.MIN_MOTION_LEN, cfg.DATASET.H2S.MAX_MOTION_LEN,
            cfg.DATASET.H2S.UNIT_LEN)
    return model.cuda().eval(), cfg.TEST.BATCH_SIZE, stats, crop


@torch.inference_mode()
def evaluate(model, batch_size, text, poses, source, target, crop):
    sm, ss = source
    tm, ts = target
    ranks, margins = [], []
    for i in range(0, len(poses), batch_size):
        rows = []
        for x in poses[i:i + batch_size]:
            if x.ndim != 2 or x.shape[1] != 133 or len(x) == 0 or not np.isfinite(x).all():
                raise ValueError("Expected a finite nonempty T x 133 prediction")
            normalized = x if np.array_equal(sm, tm) and np.array_equal(ss, ts) else (
                (x * (ss + 1e-10) + sm - tm) / (ts + 1e-10)
            )
            rows.append(torch.as_tensor(np.ascontiguousarray(madis_crop(normalized, *crop)),
                                        dtype=torch.float32))
        matrix = model.val_clip_forward({
            "text": text[i:i + len(rows)],
            "motion": pad_sequence(rows, batch_first=True).cuda(),
            "length": [len(x) for x in rows],
        })
        identity = torch.arange(len(rows), device=matrix.device)
        ranking = matrix.argsort(dim=1, descending=True)
        ranks.extend((ranking == identity[:, None]).nonzero(as_tuple=True)[1].cpu().tolist())
        if len(rows) > 1:
            off_diag = matrix.masked_fill(torch.eye(len(rows), dtype=torch.bool, device=matrix.device),
                                          -torch.inf)
            margins.extend((matrix.diag() - off_diag.amax(1)).cpu().tolist())
        else:
            margins.append(None)
    return {"recall": {f"R@{k}": float(100 * (np.asarray(ranks) < k).mean()) for k in (1, 5, 10)},
            "ranks_zero_based": ranks, "top1_margins": margins}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=DATASETS, required=True)
    parser.add_argument("--archive", action="append", required=True, metavar="ARM=PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any("=" not in spec for spec in args.archive):
        parser.error("Use --archive ARM=PATH for each arm")
    entries = [spec.split("=", 1) for spec in args.archive]
    archives = {arm: Path(path).resolve(strict=True) for arm, path in entries}
    if len(archives) != len(entries) or {"ground_truth", "static_zero_pose"} & archives.keys():
        parser.error("Use distinct arm names outside the reserved reference names")
    torch.set_num_threads(2)
    output = args.output.resolve()
    names, text, arms, stats = prepare(args.corpus, archives)
    model, batch_size, scorer_stats, crop = load_scorer(args.corpus)
    data = {"corpus": args.corpus, "split": "val", "ids": names, "batch_size": batch_size,
            "candidate_counts": [min(batch_size, len(names) - i)
                                 for i in range(0, len(names), batch_size)],
            "scorer": str(RELEASE / "hf_assets/siclip.ckpt"),
            "archives": {name: str(path) for name, path in archives.items()}, "scores": {}}
    for label, poses in arms.items():
        data["scores"][label] = evaluate(model, batch_size, text, poses, stats, scorer_stats, crop)
        print(label, data["scores"][label]["recall"], flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(output)


if __name__ == "__main__":
    main()
