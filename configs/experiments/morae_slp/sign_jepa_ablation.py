"""Matched Sign-JEPA ablation. Run as a module from the SLP repository root."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from methods.morae_slp.frontier import columns
from methods.morae_slp.job import V2_COMMON, V2_FT
from methods.morae_slp.retrieval import normalise
from scripts.run import run_one
from slp import config
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.evaluation.metrics import cluster_bootstrap_ci
from slp.paths import OUTPUTS_DIR, PROJECT_ROOT, TEST_ACCESS_LOG
from slp.registry import get_method
from slp.tracking import create_run
from slp.utils.git import git_info
from slp.utils.seed import set_seed

METHOD = "morae_slp"
RECIPES = {
    "phoenix_smplx": (30_000, 1.0),
    "csl_smplx": (40_000, 0.7),
    "how2sign_smplx_soke": (40_000, 1.0),
}
UNION = ",".join(RECIPES)
LEGACY = OUTPUTS_DIR / METHOD / "pretrain" / "ae_union_jepa_d64"
TABLE3_ARMS = ("jepa", "ae", "vae")
PRIMARY = "soke_dtw_jpe_hand"
SECONDARY = "soke_dtw_pa_jpe_hand"
SCORE_KEYS = {PRIMARY: "jpe_hand", SECONDARY: "pa_hand"}
SMOKE = [
    "method.device=cpu", "method.precision=fp32", "method.debug_limit=12",
    "method.val_limit=3", "method.latent.dim=4", "method.text.backend=bytes",
    "method.text.byte_dim=8", "method.jepa.width=16", "method.jepa.depth=2",
    "method.jepa.heads=2", "method.jepa.feature_layers=2", "method.jepa.pred_width=8",
    "method.jepa.pred_depth=1", "method.jepa.pred_heads=2", "method.ae.compressor.attn_width=32",
    "method.ae.compressor.heads=4", "method.ae.decoder.width=16", "method.ae.decoder.depth=1",
    "method.ae.decoder.heads=2", "method.flow.width=16", "method.flow.depth=2",
    "method.flow.heads=2", "method.flow.ff=32", "method.sampler.batch_size=2",
    "method.sampler.max_frames=48",
] + [f"method.{stage}.{key}={value}" for stage in ("jepa", "ae", "flow")
     for key, value in {"updates": 2, "eval_every": 1, "warmup_updates": 1,
                        "batch_size": 4, "microbatch": 2}.items()]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="experiment ID; reuse it to resume")
    parser.add_argument("--data", default="phoenix_smplx",
                        help="comma-separated target dataset names (codec always uses the union)")
    parser.add_argument("--seeds", default="0", help="comma-separated training seeds")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--workers", type=int, default=6)
    arms = parser.add_mutually_exclusive_group()
    arms.add_argument("--main-only", action="store_true", help="run JEPA and VAE")
    arms.add_argument("--table3", action="store_true",
                      help="run the V3 adaptation of MoRAE Table 3: JEPA, AE and VAE")
    parser.add_argument("--reuse-seed0-codec", action="store_true", help="use the archived JEPA "
                        "union codec for seed 0 in a development pilot")
    parser.add_argument("--matched-length", action="store_true", help="also score controls with "
                        "the same predicted lengths as JEPA, on dev")
    parser.add_argument("--smoke", action="store_true", help="small real-data CPU check")
    parser.add_argument("--plan", action="store_true", help="print the recipe without running it")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.name):
        parser.error("--name must be an alphanumeric ID, optionally containing '_' and '-'")
    args.data = args.data.split(",")
    try:
        args.seeds = [int(seed) for seed in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds must contain integers")
    if len(set(args.data)) != len(args.data) or any(data not in RECIPES for data in args.data):
        parser.error(f"--data must list distinct names from {UNION}")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or args.workers < 0:
        parser.error("--seeds must be distinct and nonnegative and --workers must be nonnegative")
    if args.split == "test" and (args.matched_length or args.reuse_seed0_codec or args.smoke):
        parser.error("--matched-length, --reuse-seed0-codec and --smoke are dev options")
    if args.reuse_seed0_codec and (args.seeds != [0] or args.smoke):
        parser.error("--reuse-seed0-codec requires the full-size seed-0 pilot")
    return args


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text())


def subprocess_stage(name: str, command: list[str], output: Path) -> None:
    """Retain interrupted stages and resume at the last successfully finished stage."""
    finished = output / "complete.json"
    artifact = output / name
    if finished.exists():
        if not artifact.is_file() or read_json(finished)["command"] != command:
            raise RuntimeError(f"Stage metadata or artifact disagrees with the recipe in {output}")
        return
    if output.exists():
        output.rename(output.with_name(f"{output.name}.interrupted-{time.time_ns()}"))
    print(shlex.join(command), flush=True)
    start = time.perf_counter()
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    if not artifact.is_file():
        raise RuntimeError(f"Stage succeeded without creating {artifact}")
    write_json(finished, {"seconds": time.perf_counter() - start, "command": command})


def codec_overrides(arm: str, common: list[str]) -> list[str]:
    overrides = [*common, f"method.latent.kind={arm}"]
    if arm == "ae":
        overrides.append("method.ae.kl_weight=0.0")
    return overrides


def pretrain(root: Path, seed: int, arms: list[str], common: list[str], legacy: bool) -> dict:
    prefix = [sys.executable, "-m", f"methods.{METHOD}.pretrain"]
    prefix += ["--datasets", UNION, "--seed", str(seed)]
    trained = {}
    for arm in arms:
        if arm == "jepa" and legacy:
            trained[arm] = LEGACY / "ae.pt"
            continue
        out = root / "codecs" / f"seed{seed}"
        overrides = codec_overrides(arm, common)
        teacher = []
        if arm == "jepa":
            jepa = out / "teacher"
            subprocess_stage("jepa.pt", [*prefix, "--stage", "jepa", "--out", str(jepa),
                                         *overrides], jepa)
            teacher = ["--init-jepa", str(jepa / "jepa.pt")]
        codec = out / arm
        subprocess_stage("ae.pt", [*prefix, "--stage", "ae", "--out", str(codec), *teacher,
                                   *overrides], codec)
        trained[arm] = codec / "ae.pt"
    return trained


def legacy_provenance(common: list[str]) -> dict:
    path = LEGACY / "ae.pt"
    recorded = config.load_yaml(LEGACY / "config.yaml")
    current = config.compose(METHOD, list(RECIPES)[-1], common)
    if (recorded["pretrain"]["datasets"] != list(RECIPES)
            or recorded["pretrain"]["seed"] != 0
            or recorded["data"]["stats"] != current["data"]["stats"]
            or any(recorded["method"][key] != current["method"][key] for key in ("jepa", "ae"))
            or recorded["method"]["latent"]["kind"] != "jepa"
            or recorded["method"]["latent"]["dim"] != current["method"]["latent"]["dim"]):
        raise ValueError("The archived JEPA codec does not match the requested pilot")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest(),
            "provenance": str(LEGACY / "meta.json")}


def flow_config(data: str, arm: str, codec: Path, common: list[str]) -> dict:
    updates, temperature = RECIPES[data]
    return config.compose(METHOD, data, [
        *V2_COMMON, *V2_FT, f"method.latent.kind={arm}", f"method.init_ae={codec}",
        f"method.flow.updates={updates}", "method.sampler.solver=euler", "method.sampler.steps=5",
        "method.sampler.cfg_scale=1.0", f"method.sampler.temperature={temperature}",
        "method.sampler.ensemble=1", *common,
    ])


def csl_continuation(cfg: dict, checkpoint: Path, smoke: bool) -> dict:
    return config.deep_merge(cfg, {"method": {
        "init_ae": str(checkpoint / "ae.pt"), "init_flow": str(checkpoint / "model.pt"),
        "latent": {"recalibrate": False},
        "flow": {"lr": 1.5e-4, "warmup_updates": 1 if smoke else 500},
    }})


def fit_csl_first_phase(cfg: dict, name: str, seed: int, marker: Path,
                        source_git: dict | None, updates: int) -> Path:
    if marker.exists():
        checkpoint = Path(read_json(marker)["checkpoint"])
        if all((checkpoint / file).is_file() for file in ("ae.pt", "model.pt")):
            return checkpoint
        raise RuntimeError(f"Missing continuation checkpoint recorded in {marker}")
    setting = config.deep_merge(cfg, {"method": {"flow": {"updates": updates}}})
    start = time.perf_counter()
    set_seed(seed, setting["train"]["deterministic"])
    ctx = create_run(setting, seed, f"{name}_phase1", "val", source_git=source_git)
    method = get_method(METHOD)(setting, ctx)
    method.fit(load_sign_smplx_split(setting, "train"), load_sign_smplx_split(setting, "val"))
    method.save()
    write_json(marker, {"seconds": time.perf_counter() - start, "checkpoint": str(ctx.ckpt_dir)})
    return ctx.ckpt_dir


def save_scores(path: Path, split, preds) -> None:
    scores = columns(preds, split.targets)
    keys = [str(item["name"]) for item in split.inputs]
    clusters = [normalise(item["text"]) for item in split.inputs]
    arrays = {metric: scores[key] for metric, key in SCORE_KEYS.items()}
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise ValueError(f"Non-finite clip scores for {path}")
    np.savez_compressed(path, keys=keys, clusters=clusters, **arrays)


def score_flow(args, root: Path, cfg: dict, arm: str, data: str, seed: int,
               reference: Path | None, source_git: dict | None) -> dict:
    output = root / "flows" / data / f"seed{seed}" / arm
    output.mkdir(parents=True, exist_ok=True)
    name = f"{args.name}_{arm}"
    phase = output / "phase1.json"
    metrics_file = output / "complete.json"
    if metrics_file.exists():
        record = read_json(metrics_file)
        expected = ["scores.npz"] + (["matched.npz"] if reference else [])
        if (all((output / file).is_file() for file in expected)
                and (Path(record["run"]) / "predictions.npz").is_file()):
            return record
        raise RuntimeError(f"Missing clip scores or predictions for {output}")
    if data == "csl_smplx":
        ckpt = fit_csl_first_phase(cfg, name, seed, phase, source_git, 2 if args.smoke else 60_000)
        cfg = csl_continuation(cfg, ckpt, args.smoke)
    start = time.perf_counter()

    def collect(ctx, method, split, preds, metrics):
        save_scores(output / "scores.npz", split, preds)
        matched = None
        if reference is not None:
            method.sampler = {**method.sampler, "lengths_from_npz": str(reference)}
            method.hparams = {**method.hparams, "export_predictions": False}
            resampled = method.predict(split.inputs)
            matched = evaluate(resampled, split.targets, cfg["eval"]["metrics"])
            save_scores(output / "matched.npz", split, resampled)
        write_json(metrics_file, {
            "data": data, "arm": arm, "seed": seed, "metrics": metrics, "matched": matched,
            "run": str(ctx.run_dir), "seconds": time.perf_counter() - start,
            "first_phase_seconds": read_json(phase)["seconds"] if phase.exists() else 0,
        })

    run_one(cfg, seed, name, args.split, on_evaluated=collect, source_git=source_git,
            dev_limit=3 if args.smoke else None)
    return read_json(metrics_file)


def diagnostics(args, root: Path, codec: Path, arm: str, data: str, seed: int) -> None:
    output = root / "diagnostics" / data / f"seed{seed}" / arm
    clips = 3 if args.smoke else 519 if data == "phoenix_smplx" else 400
    device = "cpu" if args.smoke else "auto"
    command = [sys.executable, "-m", f"methods.{METHOD}.diagnostics", "--ae", str(codec),
               "--data", data, "--device", device, "--recon", str(clips), "--out",
               str(output / "codec.json")]
    if not args.smoke and data != "how2sign_smplx_soke":
        command.append("--probe")
    subprocess_stage("codec.json", command, output)


def summarise(root: Path, data: str, arms: list[str], seeds: list[int]) -> dict:
    score_root = root / "flows" / data
    rows = []
    comparisons = []
    representations = {}
    timings = {}
    for arm in arms:
        items = [read_json(score_root / f"seed{seed}" / arm / "complete.json") for seed in seeds]
        diag_dirs = [root / "diagnostics" / data / f"seed{seed}" / arm for seed in seeds]
        diagnostics = [read_json(path / "codec.json") for path in diag_dirs]
        representations[arm] = {
            "reconstruction": {
                key: moments([entry["reconstruction"][key] for entry in diagnostics])
                for key in diagnostics[0]["reconstruction"] if key != "clips"
            },
            "reconstruction_clips": diagnostics[0]["reconstruction"]["clips"],
        }
        probes = [entry.get("gloss_probe", {}) for entry in diagnostics]
        if all("latent" in probe for probe in probes):
            representations[arm]["gloss_probe_map"] = {
                name: moments([probe[name]["dev_map"] for probe in probes])
                for name in ("raw", "teacher", "latent")
            }
        timings[arm] = [
            {"seed": seed, "flow_and_scoring": item["seconds"],
             "flow_csl_first_phase": item["first_phase_seconds"],
             "codec_diagnostics": read_json(path / "complete.json")["seconds"]}
            for seed, item, path in zip(seeds, items, diag_dirs, strict=True)
        ]
        for field, lengths in (("metrics", "predicted"), ("matched", "jepa_predicted")):
            if any(item[field] is None for item in items):
                continue
            metric_names = items[0][field]
            rows.append({"data": data, "arm": arm, "lengths": lengths, "n_seeds": len(seeds),
                         **{f"{key}_{stat}": value for key in metric_names
                            for stat, value in moments([item[field][key] for item in items]).items()}})
        if arm == "jepa":
            continue
        modes = [("scores.npz", "predicted")]
        if items[0]["matched"] is not None:
            modes.append(("matched.npz", "jepa_predicted"))
        for file, lengths in modes:
            for metric in SCORE_KEYS:
                diffs = []
                keys = clusters = None
                for seed in seeds:
                    path = score_root / f"seed{seed}"
                    with np.load(path / "jepa" / "scores.npz") as ref, np.load(path / arm / file) as ctrl:
                        if keys is None:
                            keys, clusters = ref["keys"], ref["clusters"]
                        for src in (ref, ctrl):
                            if (not np.array_equal(keys, src["keys"])
                                    or not np.array_equal(clusters, src["clusters"])):
                                raise ValueError(f"Clip alignment failed for {data}, {arm}, seed {seed}")
                        diffs.append(ctrl[metric] - ref[metric])
                delta, low, high, _ = cluster_bootstrap_ci(np.mean(diffs, axis=0), clusters)
                comparisons.append({
                    "control": arm, "lengths": lengths, "metric": metric, "delta": delta,
                    "clip_cluster_ci95": [low, high],
                    "seed_deltas": [float(diff.mean()) for diff in diffs],
                    "paired_seed_std": moments([float(diff.mean()) for diff in diffs])["std"],
                    "n_clips": len(keys), "n_clusters": len(np.unique(clusters)),
                })
    return {"data": data, "seeds": seeds, "rows": rows, "representation": representations,
            "control_minus_jepa": comparisons, "timings_seconds": timings}


def moments(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1
            else None}


def test_source(origin: dict) -> dict:
    """An earlier seed may already have appended to the repo's tracked test audit log."""
    current = git_info()
    audit = TEST_ACCESS_LOG.relative_to(PROJECT_ROOT).as_posix()
    if current["commit"] != origin["commit"] or set(current["status"].splitlines()) - {f" M {audit}"}:
        raise RuntimeError("Test scoring requires a clean, committed source tree")
    if current["dirty"]:
        before = subprocess.check_output(["git", "show", f"HEAD:{audit}"], cwd=PROJECT_ROOT)
        if not TEST_ACCESS_LOG.read_bytes().startswith(before):
            raise RuntimeError("The test audit log must be append-only")
    return {**current, "status": "", "dirty": False}


def main(argv=None) -> None:
    args = parse_args(argv)
    arms = ["jepa", "vae"] if args.main_only else ["jepa", "vae", "random"]
    if args.table3:
        arms = list(TABLE3_ARMS)
    common = ["method.workers=0", *SMOKE] if args.smoke else [f"method.workers={args.workers}"]
    root = OUTPUTS_DIR / METHOD / "ssl_ablation" / args.name
    origin = git_info()
    plan = {
        "union": list(RECIPES), "datasets": args.data, "seeds": args.seeds, "arms": arms,
        "split": args.split, "smoke": args.smoke, "matched_length": args.matched_length,
        "common_overrides": common, "commit": origin["commit"],
        "codec": config.compose(METHOD, list(RECIPES)[-1], common)["method"],
        "flow": {data: flow_config(data, "jepa", Path("ae.pt"), common)["method"]
                 for data in args.data},
        "initial_csl_updates": (2 if args.smoke else 60_000) if "csl_smplx" in args.data else None,
        "archived_jepa": legacy_provenance(common) if args.reuse_seed0_codec else None,
    }
    if args.table3:
        plan["codec"] = {
            arm: config.compose(METHOD, list(RECIPES)[-1], codec_overrides(arm, common))["method"]
            for arm in arms
        }
        if "csl_smplx" in args.data:
            csl = flow_config("csl_smplx", "jepa", Path("ae.pt"), common)
            plan["csl_continuation"] = csl_continuation(csl, Path("phase1"), args.smoke)["method"]
            plan["flow"]["csl_smplx"]["flow"]["updates"] = plan["initial_csl_updates"]
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    if args.smoke:
        # The shared FK evaluator chooses its device independently of method.device.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "plan.json"
        if manifest.exists() and read_json(manifest) != plan:
            raise ValueError(f"Recipe differs from {manifest}. Use a new --name.")
        if args.split == "test":
            test_source(origin)
        write_json(manifest, plan)
        all_codecs = {seed: pretrain(root, seed, arms, common, args.reuse_seed0_codec)
                      for seed in args.seeds}
        reports = []
        for data in args.data:
            for seed in args.seeds:
                ref = None
                for arm, codec in all_codecs[seed].items():
                    source = test_source(origin) if args.split == "test" else None
                    cfg = flow_config(data, arm, codec, common)
                    run = score_flow(args, root, cfg, arm, data, seed, ref, source)
                    if arm == "jepa" and args.matched_length:
                        ref = Path(run["run"]) / "predictions.npz"
                    if torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
                    diagnostics(args, root, codec, arm, data, seed)
            reports.append(summarise(root, data, arms, args.seeds))
        write_json(root / "summary.json", reports)
        rows = [row for report in reports for row in report["rows"]]
        with (root / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Results and stage timings in {root}", flush=True)


if __name__ == "__main__":
    main()
