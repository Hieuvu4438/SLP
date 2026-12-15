"""Run the released MaDiS SiCLIP against a hash-verified v2 or legacy SOKE prediction archive."""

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
from .data import DEFAULT_PACKED, NAMES, released_annotations

MADIS = PROJECT_ROOT / "third_party/MaDiS"
CONFIGS = {
    "phoenix": "evaluator/clip_test_phoenix.yaml",
    "csl": "evaluator/clip_test_csl.yaml",
    "how2sign": "evaluator/clip_test_how2sign.yaml",
}


def _load_valid_pose(predictions, key):
    pose = predictions[key]
    if not len(pose) or pose.ndim != 2 or pose.shape[1] != 133 or not np.isfinite(pose).all():
        raise ValueError(f"Invalid SiCLIP pose {key}")
    return torch.from_numpy(madis_crop(pose, lo=40, hi=400, unit=4).astype(np.float32))


def align_v2_bundle(evaluation, packed, corpora=None):
    """Align a v2 test/dev bundle (`soke_table1.json` + `predictions_native.npz`) per corpus."""
    bundle = json.loads((evaluation / "soke_table1.json").read_text())
    split = bundle["split"]
    if split not in ("val", "test"):
        raise ValueError(f"Unexpected SiCLIP split {split!r}")
    archive = evaluation / bundle["predictions_file"]
    if sha256(archive) != bundle["predictions_sha256"]:
        raise ValueError("Prediction archive digest differs from soke_table1.json")
    selected = list(bundle["corpora"]) if corpora is None else list(corpora)
    if not selected or not set(selected) <= set(bundle["corpora"]):
        raise ValueError(f"Requested corpora {selected} not present in bundle {list(bundle['corpora'])}")
    per_corpus = {}
    with np.load(archive, allow_pickle=False) as predictions:
        expected_all = {k for row in bundle["corpora"].values() for k in row["ids"]}
        if set(predictions.files) != expected_all:
            raise ValueError("Prediction archive and soke_table1.json IDs disagree")
        for corpus in selected:
            track = bundle["corpora"][corpus]
            annotations, ann_path = released_annotations(packed / NAMES[corpus], corpus, split)
            if sha256(ann_path) != track["annotation_sha256"]:
                raise ValueError(f"{corpus} annotations differ from soke_table1.json")
            key_set = set(track["ids"])
            rows = []
            # Official evaluation batches follow annotation order, with 45 candidates per batch.
            for info in annotations:
                key = (corpus + "/" + info["name"]).replace("/", "__")
                if key in key_set:
                    rows.append((key, info["text"], _load_valid_pose(predictions, key)))
            if len(rows) != len(track["ids"]) or (split == "test" and len(rows) != len(annotations)):
                raise ValueError(f"Incomplete SiCLIP cohort or unmatched IDs for {corpus}/{split}")
            per_corpus[corpus] = {
                "rows": rows, "official_split_clips": len(annotations),
                "annotation_sha256": track["annotation_sha256"],
            }
    return bundle, per_corpus


def align_archive(evaluation, raw_root):
    """Align a legacy `evaluate-soke` PHOENIX archive (`metrics.json` + `predictions_25fps.npz`)."""
    report = json.loads((evaluation / "metrics.json").read_text())
    split = report["split"]
    if split not in ("val", "test") or report["dataset"] != "phoenix_smplx":
        raise ValueError("This legacy SiCLIP path expects a PHOENIX evaluate-soke archive")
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
        for info in annotations:
            key = info["name"].replace("/", "__")
            if key in key_set:
                rows.append((key, info["text"], _load_valid_pose(predictions, key)))
    if len(rows) != len(keys) or (split == "test" and len(rows) != len(annotations)):
        raise ValueError("Incomplete SiCLIP test cohort or unmatched IDs")
    return report, rows


@torch.inference_mode()
def _score_corpus(args, corpus, split, rows):
    from omegaconf import OmegaConf

    from mGPT.config import get_module_config
    from mGPT.data.build_data import build_data
    from mGPT.metrics.clip import CLIPMetrics
    from mGPT.models.build_model import build_model
    from mGPT.utils.load_checkpoint import load_pretrained

    cfg_dir = args.madis_root / "configs"
    setting = cfg_dir / CONFIGS[corpus]
    cfg = get_module_config(
        OmegaConf.merge(OmegaConf.load(cfg_dir / "default.yaml"), OmegaConf.load(setting)), str(cfg_dir)
    )
    root = args.madis_root / "hf_assets"
    cfg.TRAIN.PRETRAINED_VAE = str(root / "tokenizer.ckpt")
    cfg.TEST.CHECKPOINTS = str(root / "siclip.ckpt")
    cfg.DATASET.H2S.MEAN_PATH = str(root / "mean.pt")
    cfg.DATASET.H2S.STD_PATH = str(root / "std.pt")
    cfg.TEST.SPLIT = split
    cfg.FOLDER = str(args.evaluation / "siclip_output")
    dm = build_data(cfg, phase="test")
    model = load_pretrained(cfg, build_model(cfg, dm), phase="test").to(args.device).eval()
    metric = CLIPMetrics().to(args.device)
    batch_size = int(cfg.TEST.BATCH_SIZE)
    for start in range(0, len(rows), batch_size):
        keys, text, poses = zip(*rows[start:start + batch_size])
        batch = {"text": list(text), "length": [len(x) for x in poses],
                 "motion": pad_sequence(poses, batch_first=True).to(args.device)}
        sim = model.val_clip_forward(batch)
        metric.update(sim, [corpus] * len(keys), list(keys))
    scores = {k: float(v) for k, v in metric.compute().items() if k.startswith(f"{corpus}_")}
    return scores, batch_size, setting


@torch.inference_mode()
def evaluate(args):
    root = args.madis_root / "hf_assets"
    release = subprocess.check_output(
        ["git", "-C", str(args.madis_root), "rev-parse", "HEAD"], text=True).strip()
    common = {
        "scorer": "MaDiS released SiCLIP pose-to-text in-batch retrieval",
        "madis_release": release,
        "scorer_checkpoint_sha256": sha256(root / "siclip.ckpt"),
        "tokenizer_checkpoint_sha256": sha256(root / "tokenizer.ckpt"),
    }
    if (args.evaluation / "soke_table1.json").is_file():
        corpora = [args.corpus] if getattr(args, "corpus", None) else None
        bundle, aligned = align_v2_bundle(args.evaluation, args.packed, corpora)
        split = bundle["split"]
        by_corpus = {}
        for corpus, info in aligned.items():
            scores, batch_size, setting = _score_corpus(args, corpus, split, info["rows"])
            r1 = scores[f"{corpus}_SiCLIP_R@1"]
            r5 = scores[f"{corpus}_SiCLIP_R@5"]
            r10 = scores[f"{corpus}_SiCLIP_R@10"]
            by_corpus[corpus] = {
                "clips": len(info["rows"]), "batch_size": batch_size,
                "cohort": "full_split" if len(info["rows"]) == info["official_split_clips"] else "dev_subset",
                "batch_order": f"original {corpus} annotation order; final batch retained",
                "config_sha256": sha256(setting),
                "annotation_sha256": info["annotation_sha256"],
                "scores": scores,
                "r1": r1, "r5": r5, "r10": r10,
            }
            benchmarks = bundle["corpora"][corpus].get("benchmarks")
            if isinstance(benchmarks, dict):
                if "MaDiS" in benchmarks:
                    benchmarks["MaDiS"].update(siclip_r1=r1, siclip_r5=r5, siclip_r10=r10)
                if "SEEL" in benchmarks:
                    benchmarks["SEEL"]["siclip_r1"] = r1
        result = common | {
            "split": split, "format": "v2_bundle",
            "predictions_sha256": bundle["predictions_sha256"],
            "corpora": by_corpus,
        }
        write_json(args.evaluation / "siclip.json", result)
        write_json(args.evaluation / "soke_table1.json", bundle)
        if split == "test":
            test_audit("test_siclip_completed", result)
        return result

    geometry, rows = align_archive(args.evaluation, args.raw_root)
    scores, batch_size, setting = _score_corpus(args, "phoenix", geometry["split"], rows)
    result = common | {
        "split": geometry["split"], "format": "legacy_phoenix", "clips": len(rows),
        "batch_size": batch_size,
        "cohort": "full_split" if len(rows) == geometry["official_split_clips"] else "dev_subset",
        "batch_order": "original PHOENIX annotation order; final batch retained",
        "config_sha256": sha256(setting), "annotation_sha256": geometry["annotation_sha256"],
        "predictions_sha256": geometry["predictions_sha256"],
        "scores": scores,
    }
    write_json(args.evaluation / "siclip.json", result)
    if geometry["split"] == "test":
        test_audit("test_siclip_completed", result)
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evaluation", type=Path, required=True)
    cli.add_argument("--corpus", choices=tuple(CONFIGS), help="Optional single corpus for v2 bundles")
    cli.add_argument("--packed", type=Path, default=DEFAULT_PACKED)
    cli.add_argument("--raw-root", type=Path, default=PHOENIX_RAW)
    cli.add_argument("--madis-root", type=Path, default=MADIS)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args(argv)
    if Path.cwd() != args.madis_root.resolve():
        raise ValueError("Run from the MaDiS directory to resolve its pinned local assets")
    print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()
