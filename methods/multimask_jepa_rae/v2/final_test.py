"""Locked SOKE final assessment for PHOENIX and optional native union studies."""

import torch

from ..method import load_inference
from ..soke_eval import sha256, test_audit, write_json
from .data import SPLIT_SIZES, Source, index_splits, release_identity
from .evaluate import DevelopmentEvaluator
from .paper_eval import write_paper_bundle

TEST_SIZES = {c: sizes[2] for c, sizes in SPLIT_SIZES.items()}


def evaluate_locked(args, checkpoint, state, recipe, manifest, lock):
    """Read test poses only after verifying the study and generator lock."""
    corpora = state["hparams"]["v2"]["data_scope"]
    out = args.output / "test" / f"seed{args.seed}" / args.candidate
    if release_identity(args.soke_root) != recipe["soke"]:
        raise ValueError("Final evaluation requires the locked SOKE assets")
    if (out/"metrics.json").is_file() and (out/"soke_table1.json").is_file():
        import json
        report = json.loads((out/"metrics.json").read_text())
        if (report["generator_sha256"] != sha256(checkpoint)
                or report["predictions_sha256"] != sha256(out/"predictions_native.npz")):
            raise ValueError(f"Completed test artifacts changed: {out}")
        return report
    trainer = load_inference(checkpoint, args.device)
    meta = {"experiment": "multimask_jepa_rae_v2_locked_union", "corpora": corpora,
            "dataset": "union_native_soke", "generator_sha256": sha256(checkpoint),
            "final_lock_sha256": sha256(lock), "seed": args.seed, "candidate": args.candidate}
    test_audit("test_evaluation_started", meta)
    splits, exclusions = index_splits(corpora, args.packed, args.soke_root/"deps/stats",
                                     manifest["cadence"]["csl_fps_verified_input"], splits=("test",))
    clips = splits["test"]
    counts = {name: sum(c.item["src"] == name for c in clips) for name in corpora}
    if counts != {name: TEST_SIZES[name] for name in corpora}:
        raise ValueError(f"Unexpected SOKE final cohort: {counts}")
    previous = [row for s in ("train", "val") for row in manifest[s]]
    if {c.key for c in clips} & {row["key"] for row in previous}:
        raise ValueError("Test IDs overlap train/dev in the study manifest")
    if {c.digest for c in clips} & {row["pose_sha256"] for row in previous}:
        raise ValueError("Test pose duplicates train/dev in the study manifest")
    out.mkdir(parents=True, exist_ok=True)
    source = Source(clips, trainer.export_buffers[0], state["hparams"], paired=True)
    evaluator = DevelopmentEvaluator(trainer, source, split="test")
    archive = out / "predictions_native.npz"
    with torch.inference_mode():
        report = evaluator.generated(clips, trainer.hp["flow"]["heun_steps"], prediction_file=archive)
        madis_ref = None
        if "how2sign" in corpora:
            import numpy as np

            with np.load(archive, allow_pickle=False) as saved:
                preds = [saved[c.key.replace("/", "__")] for c in clips]
            madis_ref = evaluator.score_madis_reference(clips, preds)
    report.update(meta, counts=counts, excluded=exclusions, split="test",
                  predictions_sha256=sha256(archive))
    if madis_ref is not None:
        report["madis_how2sign_reference_metrics"] = madis_ref
    write_paper_bundle(out, archive, report, clips, args.packed, madis_reference=madis_ref)
    write_json(out / "metrics.json", report)
    test_audit("test_evaluation_completed", meta | {"report": str(out / "metrics.json"),
                                                    "counts": counts})
    return report
