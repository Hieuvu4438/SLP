"""Run the native SOKE masking study, inspect its budget, or score a locked finalist."""

import argparse
import fcntl
import gc
import json
from pathlib import Path

import torch

from ..soke_eval import PHOENIX_RAW, SOKE_ROOT, sha256
from .budget import estimate
from .data import DEFAULT_PACKED, NAMES
from .final_test import evaluate_locked
from .paper_eval import score_back_translation
from .profile import measure
from .study import Study, config, read_json


def locked_test(args):
    """Only evaluate an explicitly locked model, after development selection is complete."""
    lock_path = args.output / "final_lock.json"
    lock = read_json(lock_path)
    for filename in ("recipe", "manifest"):
        if lock["identity"][filename] != sha256(args.output / f"{filename}.json"):
            raise ValueError(f"Study {filename} changed since the final lock")
    allowed = lock.get("permitted_test_checkpoints", {}).get(str(args.seed), {})
    if args.candidate not in allowed:
        raise ValueError(f"No locked test entry for seed {args.seed}, candidate {args.candidate}")
    entry = allowed[args.candidate]
    checkpoint = Path(entry["path"])
    if sha256(checkpoint) != entry["sha256"]:
        raise ValueError("Locked checkpoint digest does not match")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if any(state["identity"].get(k) != v for k, v in lock["identity"].items()):
        raise ValueError("Checkpoint belongs to a different study")
    return evaluate_locked(args, checkpoint, state, read_json(args.output/"recipe.json"),
                           read_json(args.output/"manifest.json"), lock_path)


def test_finalists(args, report):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    evaluations = {}
    for seed, candidates in report.get("permitted_test_checkpoints", {}).items():
        for candidate in candidates:
            args.seed, args.candidate = int(seed), candidate
            print(f"Locked SOKE test; seed={seed}; candidate={candidate}", flush=True)
            result = locked_test(args)
            evaluations[f"{seed}/{candidate}"] = result["corpus_metrics"]
    return report | {"test_geometry": evaluations}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    union = sub.add_parser("union", help="Train shared J-only SSL/codec and separate corpus generators")
    union.add_argument("--preflight", action="store_true", help="Verify and freeze train/dev inputs only")
    profile = sub.add_parser("profile")
    cost = sub.add_parser("estimate")
    test = sub.add_parser("test")
    bleu = sub.add_parser("score-bt", help="Score ID-locked pose-to-text output on a SOKE bundle")
    bleu.add_argument("--evaluation", type=Path, required=True)
    bleu.add_argument("--hypotheses", type=Path, required=True)
    bleu.add_argument("--corpus", choices=NAMES, required=True)
    bleu.add_argument("--level", choices=("word", "char"),
                      help="SOKE BLEU preprocessing; default char for CSL, word otherwise")
    bleu.add_argument("--packed", type=Path, default=DEFAULT_PACKED)
    bleu.add_argument("--soke-root", type=Path, default=SOKE_ROOT)
    for p in (run, union, profile, cost):
        p.add_argument("--config", type=Path)
    for p in (run, union, profile, test):
        p.add_argument("--output", type=Path, required=True, help="Study directory")
        p.add_argument("--device")
        p.add_argument("--soke-root", type=Path, default=SOKE_ROOT)
        p.add_argument("--raw-root", type=Path, default=PHOENIX_RAW)
        p.add_argument("--cpu-threads", type=int, default=4)
    for p in (run, union, profile, test):
        p.add_argument("--packed", type=Path, default=DEFAULT_PACKED)
    for p in (run, union, profile):
        p.add_argument("--csl-fps", type=float, help="Verified CSL source cadence; required for union")
    profile.add_argument("--steps", type=int, default=32)
    run.add_argument("--test-finalists", action="store_true",
                     help="After D, score the descriptively locked finalists in this same worker")
    run.add_argument("--until", choices=["audit", "A", "B", "C", "D"], default="D")
    test.add_argument("--seed", type=int, required=True)
    test.add_argument("--candidate", required=True)
    cost.add_argument("--profile", type=Path, help="Measured stage seconds/update and overhead")
    args = parser.parse_args(argv)
    if args.action == "score-bt":
        report = score_back_translation(args.evaluation, args.hypotheses, args.packed,
                                        args.soke_root, args.corpus, level=args.level)
    elif args.action == "estimate":
        report = estimate(config(args.config), read_json(args.profile) if args.profile else None)
    else:
        torch.set_num_threads(args.cpu_threads)
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".study.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise SystemExit(f"A worker already owns {args.output}") from error
            if args.action == "profile":
                report = measure(Study(args), args.steps)
            elif args.action == "union":
                from .union import UnionStudy

                study = UnionStudy(args)
                report = study.preflight() if args.preflight else study.train()
                if not args.preflight:
                    del study
                    report = test_finalists(args, report)
            elif args.action == "run":
                study = Study(args)
                if study.cfg.get("per_corpus_flow_updates"):
                    parser.error("Use the union command for a recipe with separate flows")
                report = study.execute(args.until)
                if args.test_finalists and args.until == "D":
                    del study
                    report = test_finalists(args, report)
            else:
                report = locked_test(args)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
