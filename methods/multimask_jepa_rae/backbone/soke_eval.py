"""PHOENIX evaluation with SOKE references, geometry and ID-aligned BLEU."""

import gzip
import hashlib
import importlib.util
import json
import pickle
import subprocess
from datetime import datetime
from time import perf_counter

import numpy as np
import torch
import yaml

from slp.data.sign_smplx import madis_crop
from slp.evaluation.smplx_fk import soke_stats
from slp.paths import PROJECT_ROOT

from ..v1_legacy_20fps.method import load_inference, predict
from .pose import export_soke, resample_features

SOKE_ROOT = PROJECT_ROOT / "third_party/SOKE"
PHOENIX_RAW = PROJECT_ROOT / "data/raw/soke/Phoenix_2014T"
PHOENIX_FPS = 25
PHOENIX_SPLIT_SIZES = {"val": 519, "test": 642}
METRICS = (
    "soke_dtw_jpe_body", "soke_dtw_jpe_hand",
    "soke_dtw_pa_jpe_body", "soke_dtw_pa_jpe_hand", "soke_dtw_pa_jpe_body_ua",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_release_file(path):
    spec = importlib.util.spec_from_file_location(f"soke_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load SOKE release file {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def annotation_path(raw_root, split):
    name = "dev" if split == "val" else split
    return raw_root / f"phoenix14t.{name}"


def read_annotations(raw_root, split):
    with gzip.open(annotation_path(raw_root, split), "rb") as stream:
        rows = pickle.load(stream)
    clip_ids = [row["name"] for row in rows]
    if not clip_ids or len(clip_ids) != len(set(clip_ids)):
        raise ValueError(f"Empty or duplicate PHOENIX {split} annotations")
    expected = PHOENIX_SPLIT_SIZES.get(split)
    if expected is not None and len(clip_ids) != expected:
        raise ValueError(f"Expected {expected} official PHOENIX {split} IDs, found {len(clip_ids)}")
    return rows


def reference_pose(loader, annotation, root, mean, std, length_rule):
    raw, text, name, _ = loader(annotation, root)
    if (raw is None or name != annotation["name"] or text != annotation["text"]
            or raw.ndim != 2 or raw.shape[1] != 133 or not np.isfinite(raw).all()):
        raise ValueError(f"Invalid PHOENIX reference for {annotation['name']}")
    normalized = (raw - mean) / (std + 1e-10)
    return madis_crop(normalized, **length_rule).astype(np.float32)


def prediction_at_25fps(raw, export_buffers, model_fps):
    hand_mean, mean, std = export_buffers
    if model_fps == PHOENIX_FPS:
        if raw.ndim != 2 or raw.shape[1] != 133 or not len(raw) or not np.isfinite(raw).all():
            raise ValueError("Invalid native PHOENIX prediction")
        return ((raw - mean.numpy()) / (std.numpy() + 1e-10)).astype(np.float32)
    rot, valid = resample_features(torch.from_numpy(raw), hand_mean, model_fps, PHOENIX_FPS)
    pose = export_soke(rot, hand_mean, mean, std).numpy()
    if not valid.all() or not np.isfinite(pose).all():
        raise ValueError("Invalid rotation in SOKE prediction")
    return pose


def test_audit(event, info):
    with (PROJECT_ROOT / "results/test_access_log.jsonl").open("a") as stream:
        stream.write(json.dumps({
            "time": datetime.now().astimezone().isoformat(), "event": event,
            "experiment": "multimask_jepa_rae_soke_phoenix",
            "method": "multimask_jepa_rae", "data": "phoenix_smplx", "eval_split": "test",
            **info,
        }, allow_nan=False) + "\n")


@torch.inference_mode()
def evaluate_phoenix(args):
    started = perf_counter()
    if args.limit is not None and (args.split != "val" or args.limit < 1):
        raise ValueError("--limit is only available for validation and must be positive")
    metrics_file = args.output / "metrics.json"
    archive_path = args.output / "predictions_25fps.npz"
    torch.set_num_threads(args.cpu_threads)
    release = subprocess.check_output(
        ["git", "-C", str(args.soke_root), "rev-parse", "HEAD"], text=True).strip()
    trainer = load_inference(args.checkpoint, args.device, flow_checkpoint=args.flow_checkpoint)
    lock_path = getattr(args, "v2_final_lock", None)
    if args.split == "test" and trainer.hp.get("v2"):
        if lock_path is None or args.flow_checkpoint is not None:
            raise ValueError("Use the v2 test command with a locked finalist")
        locked = json.loads(lock_path.read_text())
        digest = sha256(args.checkpoint)
        if not any(e["sha256"] == digest for e in
                   locked["permitted_test_checkpoints"][str(trainer.seed)].values()):
            raise ValueError("v2 checkpoint was not locked for final test")
    args.output.mkdir(parents=True)
    buffers = tuple(x.cpu() for x in trainer.export_buffers)
    model_dir = args.smplx_dir or args.soke_root/"deps/smpl_models"
    mean, std = soke_stats(str(args.soke_root/"deps/stats"))
    for value, ref in zip(buffers[1:], (mean, std), strict=True):
        torch.testing.assert_close(value, torch.from_numpy(ref), rtol=0, atol=0)
    config_file = args.soke_root/"configs/soke.yaml"
    loader_file = args.soke_root/"mGPT/data/humanml/load_data.py"
    dataset = yaml.safe_load(config_file.read_text())["DATASET"]["H2S"]
    crop = dict(lo=dataset["MIN_MOTION_LEN"], hi=dataset["MAX_MOTION_LEN"], unit=dataset["UNIT_LEN"])
    metadata = {
        "dataset": "phoenix_smplx", "split": args.split,
        "seed": trainer.seed, "soke_commit": release,
        "checkpoint_sha256": sha256(args.checkpoint),
        "generator_fps": trainer.hp["fps"], "evaluation_fps": PHOENIX_FPS,
        "predicted_duration": True, "predicted_expression": "neutral",
        "reference_expression": "original", "reference_length_rule": crop,
        "heun_steps": trainer.hp["flow"]["heun_steps"], "cfg": trainer.hp["flow"]["cfg"],
        "smplx_dir": str(model_dir),
        "soke_stats_dir": str(args.soke_root/"deps/stats"),
        "soke_config_sha256": sha256(config_file),
        "soke_loader_sha256": sha256(loader_file),
        "annotation_sha256": sha256(annotation_path(args.raw_root, args.split)),
    }
    if args.flow_checkpoint is not None:
        metadata["flow_checkpoint_sha256"] = sha256(args.flow_checkpoint)
        metadata["flow_checkpoint_step"] = trainer.flow_checkpoint_step
    if args.split == "test":
        test_audit("test_evaluation_started", metadata)
    annotations = read_annotations(args.raw_root, args.split)
    count = len(annotations)
    if args.split == "test":
        development = {i["name"] for split in ("train", "val")
                       for i in read_annotations(args.raw_root, split)}
        test_ids = {a["name"] for a in annotations}
        if development.intersection(test_ids):
            raise ValueError("Official PHOENIX test IDs overlap train/dev IDs")
        train_manifest = getattr(args, "v2_study_manifest", args.checkpoint.parent/"manifest.json")
        if train_manifest.is_file() and trainer.identity is not None:
            digest = sha256(train_manifest)
            if digest != trainer.identity["manifest"]:
                raise ValueError("Checkpoint and training manifest do not match")
            recorded = json.loads(train_manifest.read_text())
            if test_ids.intersection(row["id"] for split in ("train", "val")
                                     for row in recorded[split]):
                raise ValueError("PHOENIX test IDs overlap the checkpoint training manifest")
            metadata["checked_training_manifest_sha256"] = digest
    if args.limit is not None and args.limit < count:
        annotations = [annotations[i] for i in np.linspace(0, count - 1, args.limit, dtype=int)]
    inputs = [{"name": a["name"], "text": a["text"], "src": "phoenix", "lang": "de_DGS"}
              for a in annotations]
    loader = load_release_file(loader_file).load_phoenix_sample
    reference = [reference_pose(loader, a, args.raw_root, mean, std, crop)
                 for a in annotations]
    predictions = [prediction_at_25fps(x, buffers, trainer.hp["fps"])
                   for x in predict(trainer, inputs, normalized=False)]
    keys = [a["name"].replace("/", "__") for a in annotations]
    if len(set(keys)) != len(keys):
        raise ValueError("Encoded clip IDs collide in the SOKE prediction archive")
    tmp = archive_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **dict(zip(keys, predictions, strict=True)))
    tmp.replace(archive_path)
    # Pass the same assets as preprocessing. With default paths this matches the repo scorer.
    from .scoring import soke_geometry

    cards = soke_geometry(predictions, reference, device=str(trainer.device),
                          model_dir=model_dir, stats_dir=args.soke_root/"deps/stats")
    scores = {key: float(cards[key].mean()) for key in METRICS}
    if trainer.hp.get("v2"):
        from .scoring import score_tracks, sequence_joints
        from slp.evaluation.smplx_fk import SMPLXJoints

        fk = SMPLXJoints(str(trainer.device), model_dir=model_dir, stats=args.soke_root/"deps/stats")
        neutral = []
        for clip in reference:
            neutral_clip = clip.copy()
            neutral_clip[:, 120:] = -mean[120:] / (std[120:] + 1e-10)
            neutral.append(neutral_clip)
        pred_tracks = sequence_joints(predictions, fk)
        neutral_cards = score_tracks(pred_tracks, sequence_joints(neutral, fk), diagnostics=True)
        orig_cards = score_tracks(pred_tracks, sequence_joints(reference, fk), diagnostics=True)
        cards.update(orig_cards)
        cards.update({f"neutral_reference_{key}": value for key, value in neutral_cards.items()})
        metadata["neutral_reference_metrics"] = {key: float(neutral_cards[key].mean())
                                                 for key in METRICS}
        metadata["soke_bt_bleu4"] = None
    diagnostics = {
        f"hand_{name}_ratio": float(cards[f"prediction_hand_{name}"].mean()
                                   / max(cards[f"reference_hand_{name}"].mean(), 1e-12))
        for name in ("speed", "accel")
    }
    np.savez_compressed(args.output/"per_clip_metrics.npz", ids=keys, **cards)
    report = metadata | {
        "clips": len(keys), "official_split_clips": count, "ids": keys,
        "predictions_sha256": sha256(archive_path), "metrics": scores,
        "diagnostics": diagnostics,
        "back_translation": {"status": "requires_verified_pose_to_text_hypotheses"},
        "elapsed_seconds": perf_counter() - started,
    }
    write_json(metrics_file, report)
    if args.split == "test":
        test_audit("test_evaluation_completed", metadata | {"clips": len(keys), "metrics": scores,
                   "report": str(metrics_file.resolve())})
    return report


def soke_bleu_from_hypotheses(args):
    """Apply the SOKE release BLEU implementation to a frozen pose-to-text output."""
    evaluation = args.evaluation
    report = json.loads((evaluation/"metrics.json").read_text())
    payload = json.loads(args.hypotheses.read_text())
    keys = report["ids"]
    if len(keys) != len(set(keys)) or len(keys) != report["clips"]:
        raise ValueError("Invalid evaluation clip manifest")
    archive_hash = sha256(evaluation/"predictions_25fps.npz")
    if archive_hash != report["predictions_sha256"] or archive_hash != payload["predictions_sha256"]:
        raise ValueError("Back-translation hypotheses must refer to this exact prediction archive")
    checkpoint_hash = payload["scorer_checkpoint_sha256"]
    if (not isinstance(checkpoint_hash, str) or len(checkpoint_hash) != 64
            or any(c not in "0123456789abcdef" for c in checkpoint_hash)):
        raise ValueError("Provide the SHA-256 of the pose-to-text checkpoint")
    scorer = payload["scorer"]
    decode = payload["decode"]
    if not isinstance(scorer, str) or not scorer.strip() or not isinstance(decode, dict) or not decode:
        raise ValueError("Provide the pose-to-text scorer and decoding configuration")
    hypotheses = payload["hypotheses"]
    if (not isinstance(hypotheses, dict) or set(hypotheses) != set(keys)
            or any(not isinstance(t, str) for t in hypotheses.values())):
        raise ValueError("Provide exactly one string hypothesis for every evaluated clip ID")
    release = subprocess.check_output(
        ["git", "-C", str(args.soke_root), "rev-parse", "HEAD"], text=True).strip()
    if release != report["soke_commit"]:
        raise ValueError("Use the same SOKE revision for geometry and BLEU")
    annotation_hash = report.get("annotation_sha256")
    if annotation_hash and sha256(annotation_path(args.raw_root, report["split"])) != annotation_hash:
        raise ValueError("Use the same PHOENIX annotations for geometry and BLEU")
    by_id = {a["name"].replace("/", "__"): a["text"]
             for a in read_annotations(args.raw_root, report["split"])}
    if not set(keys).issubset(by_id):
        raise ValueError("Hypothesis IDs do not match official PHOENIX references")
    bleu = load_release_file(args.soke_root/"mGPT/metrics/sacrebleu.py")
    values = bleu.raw_corpus_bleu([hypotheses[k] for k in keys], [[by_id[k] for k in keys]]).scores
    result = {
        "bleu4": float(values[3]), "clips": len(keys), "split": report["split"],
        "soke_commit": release, "bleu_implementation": "SOKE raw_corpus_bleu (word)",
        "scorer": scorer, "scorer_checkpoint_sha256": payload["scorer_checkpoint_sha256"],
        "decode": payload["decode"], "predictions_sha256": archive_hash,
        "hypotheses_sha256": sha256(args.hypotheses),
    }
    write_json(evaluation/"back_translation.json", result)
    if report["split"] == "test":
        test_audit("test_back_translation_completed", result |
                   {"report": str((evaluation/"back_translation.json").resolve())})
    return result
