"""Guided-VAE study: does Sign-JEPA guidance give a better codec than plain reconstruction?

Run as a module from the SLP repository root. One process, one stage at a time, seed 0, dev.

Stage 0  representation probes of the existing encoders (H1 meaning, H2 detail)
         Sign-JEPA teacher, three frozen random encoders, raw pose, and the encoders and
         latents of the Table-3 codecs (Sign-JEPA codec, AE, VAE).
Stage 1  two guided VAE codecs on the union of the three train splits (30k updates, KL 1e-4,
         VA-VAE alignment w_hyper 0.1, margins 0.5 / 0.25, adaptive weight):
           vae_jepa    aligned to the Sign-JEPA teacher of the archived union pretraining
           vae_random  aligned to a frozen randomly initialised encoder (control)
Stage 2  probes of the guided codecs next to the plain VAE.
Stage 3  per dataset (PHOENIX, How2Sign, CSL-Daily): the Table-3 flow recipe on each guided
         codec, codec diagnostics, and a summary against the archived Table-3 arms
         (Sign-JEPA, AE, VAE; same seed, flow recipe and matched lengths).

    python -m configs.experiments.morae_slp.guided_vae --name guided_vae_seed0 --plan
    python -m configs.experiments.morae_slp.guided_vae --name guided_vae_seed0
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from configs.experiments.morae_slp.sign_jepa_ablation import (
    LEGACY, METHOD, RECIPES, SCORE_KEYS, SMOKE, UNION, diagnostics, flow_config, read_json,
    score_flow, subprocess_stage, write_json,
)
from slp import config
from slp.evaluation.metrics import cluster_bootstrap_ci
from slp.paths import OUTPUTS_DIR
from slp.utils.git import git_info

REFERENCE = OUTPUTS_DIR / METHOD / "ssl_ablation" / "table3_v3_seed0_reuse_20261204"
SMOKE_REFERENCE = OUTPUTS_DIR / METHOD / "ssl_ablation" / "table3_v3_seed0_smoke_20261204"
TEACHER = OUTPUTS_DIR / METHOD / "pretrain" / "jepa_union" / "jepa.pt"
REFERENCE_ARMS = ("jepa", "ae", "vae")
GUIDED_ARMS = ("vae_jepa", "vae_random")
DATA_ORDER = ("phoenix_smplx", "how2sign_smplx_soke", "csl_smplx")
# VA-VAE uses margins 0.5 / 0.25 on image features. On pose they are met by every codec within a
# few thousand updates (hinge ~1e-6) and a random guide is met by a constant projection, so the
# guidance would be inactive. Margins 0 keep a gradient at all times; the adaptive weight keeps
# its size proportional to the reconstruction gradient.
ALIGN = {"weight": 0.1, "cos_margin": 0.0, "dist_margin": 0.0, "adaptive": True}
PAIRS = (("vae_jepa", "vae"), ("vae_random", "vae"), ("vae_jepa", "vae_random"),
         ("vae_jepa", "jepa"), ("vae_jepa", "ae"), ("ae", "jepa"))
SEED = 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="experiment ID; reuse it to resume")
    parser.add_argument("--data", default=",".join(DATA_ORDER),
                        help="comma-separated target datasets, run in this order")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="tiny CPU check of every stage")
    parser.add_argument("--plan", action="store_true", help="print the recipe without running")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.name):
        parser.error("--name must be an alphanumeric ID, optionally containing '_' and '-'")
    args.data = [d for d in args.data.split(",") if d]
    if len(set(args.data)) != len(args.data) or any(d not in RECIPES for d in args.data):
        parser.error(f"--data must list distinct names from {UNION}")
    args.split = "val"
    return args


def guided_overrides(arm: str, teacher: Path) -> list[str]:
    target = {"vae_jepa": "jepa", "vae_random": "random"}[arm]
    out = ["method.latent.kind=vae", f"method.align.target={target}"]
    out += [f"method.align.{key}={str(value).lower() if isinstance(value, bool) else value}"
            for key, value in ALIGN.items()]
    if target == "jepa":
        out.append(f"method.align.teacher={teacher}")
    else:
        out.append(f"method.align.random_seed={SEED}")
    return out


def reference_layout(reference: Path, data: list[str]) -> dict:
    """Archived Table-3 codecs and flows; refuse an incomplete reference."""
    plan = read_json(reference / "plan.json")
    if plan["seeds"] != [SEED] or plan["split"] != "val" or list(plan["arms"]) != list(REFERENCE_ARMS):
        raise ValueError(f"{reference} is not the seed-0 dev Table-3 run")
    codecs = {}
    for arm in REFERENCE_ARMS:
        path = (LEGACY / "ae.pt" if arm == "jepa" and plan.get("archived_jepa")
                else reference / "codecs" / f"seed{SEED}" / arm / "ae.pt")
        if not path.is_file():
            raise FileNotFoundError(path)
        codecs[arm] = path
    for d in data:
        for arm in REFERENCE_ARMS:
            if not (reference / "flows" / d / f"seed{SEED}" / arm / "complete.json").is_file():
                raise FileNotFoundError(f"Reference flow {d}/{arm} is not complete")
    return {"plan": plan, "codecs": codecs}


def differences(archived: dict, current: dict, ignore: tuple[str, ...]) -> list[str]:
    """Dotted keys whose value differs between two method configs."""
    out = []

    def walk(a, b, prefix=""):
        for key in sorted(set(a) | set(b)):
            path = f"{prefix}{key}"
            if path in ignore:
                continue
            if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
                walk(a[key], b[key], path + ".")
            elif a.get(key) != b.get(key):
                out.append(f"{path}: archived={a.get(key)!r} current={b.get(key)!r}")

    walk(archived, current)
    return out


def flow_recipe_differences(reference_plan: dict, data: str, common: list[str]) -> list[str]:
    """Flow recipe keys that differ from the archived Table-3 run (codec path and kind aside)."""
    archived = reference_plan["flow"][data]
    current = flow_config(data, "jepa", Path("ae.pt"), common)["method"]
    if data == "csl_smplx":
        current = config.deep_merge(current, {"flow": {"updates": archived["flow"]["updates"]}})
    return differences(archived, current, ("init_ae", "latent.kind"))


def codec_recipe_differences(reference_plan: dict, arm: str, teacher: Path,
                             common: list[str]) -> list[str]:
    """Codec recipe keys that differ from the archived plain VAE, the alignment aside."""
    current = config.compose(METHOD, list(RECIPES)[-1],
                             [*common, *guided_overrides(arm, teacher)])["method"]
    return differences(reference_plan["codec"]["vae"], current, ("align",))


def probe_command(data: str, codecs: dict[str, Path], teacher: Path | None, smoke: bool,
                  out: Path, gloss: bool) -> list[str]:
    command = [sys.executable, "-m", f"methods.{METHOD}.representation_probe", "--data", data,
               "--out", str(out), "--r2", "--detail"]
    if gloss:
        command.append("--gloss")
    if teacher is not None:
        command += ["--jepa", str(teacher), "--random-seeds", "0,1,2"]
    else:
        command += ["--random-seeds", ""]
    for name, path in codecs.items():
        command += ["--codec", f"{name}={path}"]
    if smoke:
        command += ["--limit", "12", "--r2-clips", "6", "--r2-frames", "4", "--detail-clips", "3",
                    "--device", "cpu"]
    else:
        clips = 519 if data == "phoenix_smplx" else 400
        command += ["--detail-clips", str(clips)]
    return command


def has_glosses(data: str) -> bool:
    return data != "how2sign_smplx_soke"


def arm_dirs(root: Path, reference: Path, data: str, arm: str) -> tuple[Path, Path]:
    base = reference if arm in REFERENCE_ARMS else root
    return (base / "flows" / data / f"seed{SEED}" / arm,
            base / "diagnostics" / data / f"seed{SEED}" / arm)


def summarise(root: Path, reference: Path, data: str) -> dict:
    arms = [*REFERENCE_ARMS, *GUIDED_ARMS]
    rows, representation = [], {}
    for arm in arms:
        flow, diag = arm_dirs(root, reference, data, arm)
        record = read_json(flow / "complete.json")
        for field, lengths in (("metrics", "predicted"), ("matched", "jepa_predicted")):
            if record.get(field) is not None:
                rows.append({"data": data, "arm": arm, "lengths": lengths, **record[field]})
        codec = read_json(diag / "codec.json")
        representation[arm] = {"reconstruction": codec["reconstruction"],
                               "gloss_probe": codec.get("gloss_probe")}
    comparisons = []
    for a, b in PAIRS:
        for file, lengths in (("scores.npz", "predicted"), ("matched.npz", "jepa_predicted")):
            fa = arm_dirs(root, reference, data, a)[0] / file
            fb = arm_dirs(root, reference, data, b)[0] / file
            if b == "jepa" and file == "matched.npz":
                fb = arm_dirs(root, reference, data, b)[0] / "scores.npz"
            if a == "jepa" or not (fa.is_file() and fb.is_file()):
                continue
            with np.load(fa) as left, np.load(fb) as right:
                if (not np.array_equal(left["keys"], right["keys"])
                        or not np.array_equal(left["clusters"], right["clusters"])):
                    raise ValueError(f"Clip alignment failed for {data}: {a} vs {b}")
                for metric in SCORE_KEYS:
                    delta, low, high, _ = cluster_bootstrap_ci(left[metric] - right[metric],
                                                               left["clusters"])
                    comparisons.append({
                        "arm": a, "reference": b, "lengths": lengths, "metric": metric,
                        "delta": float(delta), "relative": float(delta / right[metric].mean()),
                        "clip_cluster_ci95": [float(low), float(high)],
                        "n_clips": int(len(left["keys"])),
                    })
    return {"data": data, "seed": SEED, "rows": rows, "representation": representation,
            "arm_minus_reference": comparisons,
            "note": "negative delta = the arm has lower error (better)"}


def write_summary(root: Path, reports: list[dict]) -> None:
    write_json(root / "summary.json", reports)
    rows = [row for report in reports for row in report["rows"]]
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (root / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def progress(root: Path, message: str) -> None:
    with (root / "progress.log").open("a") as stream:
        stream.write(f"{__import__('datetime').datetime.now().isoformat(timespec='seconds')} "
                     f"{message}\n")
    print(message, flush=True)


def main(argv=None) -> None:
    args = parse_args(argv)
    common = (["method.workers=0", *SMOKE] if args.smoke
              else [f"method.workers={args.workers}"])
    reference = SMOKE_REFERENCE if args.smoke else REFERENCE
    layout = reference_layout(reference, args.data)
    teacher = (reference / "codecs" / f"seed{SEED}" / "teacher" / "jepa.pt" if args.smoke
               else TEACHER)
    if not teacher.is_file():
        raise FileNotFoundError(teacher)
    root = OUTPUTS_DIR / METHOD / "guided_vae" / args.name
    plan = {
        "datasets": args.data, "seed": SEED, "smoke": args.smoke, "reference": str(reference),
        "teacher": str(teacher), "common_overrides": common, "align": ALIGN,
        "codec": {arm: config.compose(METHOD, list(RECIPES)[-1],
                                      [*common, *guided_overrides(arm, teacher)])["method"]
                  for arm in GUIDED_ARMS},
        "flow": {d: flow_config(d, "vae", Path("ae.pt"), common)["method"] for d in args.data},
        "flow_recipe_differences_vs_reference": {
            d: flow_recipe_differences(layout["plan"], d, common) for d in args.data},
        "codec_recipe_differences_vs_reference_vae": {
            arm: codec_recipe_differences(layout["plan"], arm, teacher, common)
            for arm in GUIDED_ARMS},
        "commit": git_info()["commit"],
    }
    if args.plan:
        print(json.dumps(plan, indent=2, default=str))
        return
    for key in ("flow_recipe_differences_vs_reference", "codec_recipe_differences_vs_reference_vae"):
        if any(plan[key].values()):
            raise ValueError(f"The current recipe differs from the archived Table-3 run: "
                             f"{key} = {plan[key]}")
    if args.smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "plan.json"
        stable = {k: v for k, v in plan.items() if k != "commit"}
        if manifest.exists():
            recorded = read_json(manifest)
            if {k: v for k, v in recorded.items() if k != "commit"} != json.loads(
                    json.dumps(stable, default=str)):
                raise ValueError(f"Recipe differs from {manifest}. Use a new --name.")
        else:
            write_json(manifest, json.loads(json.dumps(plan, default=str)))

        # Stage 0: probes of the existing encoders.
        for data in args.data:
            out = root / "probes" / "stage0" / data
            progress(root, f"stage 0 probes {data}")
            subprocess_stage("probe.json", probe_command(
                data, {f"{arm}_codec": path for arm, path in layout["codecs"].items()}, teacher,
                args.smoke, out / "probe.json", has_glosses(data)), out)

        # Stage 1: guided codecs on the union.
        codecs = {}
        prefix = [sys.executable, "-m", f"methods.{METHOD}.pretrain", "--datasets", UNION,
                  "--seed", str(SEED)]
        for arm in GUIDED_ARMS:
            out = root / "codecs" / f"seed{SEED}" / arm
            progress(root, f"stage 1 codec {arm}")
            subprocess_stage("ae.pt", [*prefix, "--stage", "ae", "--out", str(out), *common,
                                       *guided_overrides(arm, teacher)], out)
            codecs[arm] = out / "ae.pt"

        # Stage 2: probes of the guided codecs next to the plain VAE.
        for data in args.data:
            out = root / "probes" / "stage2" / data
            progress(root, f"stage 2 probes {data}")
            subprocess_stage("probe.json", probe_command(
                data, {"vae_codec": layout["codecs"]["vae"], **{f"{a}_codec": p
                                                                for a, p in codecs.items()}},
                None, args.smoke, out / "probe.json", has_glosses(data)), out)

        # Stage 3: flows, diagnostics and the summary, dataset by dataset.
        reports = []
        run_args = SimpleNamespace(name=args.name, smoke=args.smoke, split="val")
        for data in args.data:
            jepa_run = read_json(reference / "flows" / data / f"seed{SEED}" / "jepa"
                                 / "complete.json")["run"]
            lengths = Path(jepa_run) / "predictions.npz"
            if not lengths.is_file():
                raise FileNotFoundError(lengths)
            for arm, codec in codecs.items():
                progress(root, f"stage 3 flow {data} {arm}")
                cfg = flow_config(data, "vae", codec, common)
                score_flow(run_args, root, cfg, arm, data, SEED, lengths, None)
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
                diagnostics(run_args, root, codec, arm, data, SEED)
            reports.append(summarise(root, reference, data))
            write_summary(root, reports)
            progress(root, f"summary updated with {data}")
    progress(root, f"done; results in {root}")


if __name__ == "__main__":
    main()
