"""Run one sequential, single-process latent-flow pilot on PHOENIX dev."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from methods.morae_slp.articulation_transport import broadcast_key  # noqa: E402
from methods.morae_slp.latent_flow_pilot import PilotMethod  # noqa: E402
from methods.morae_slp.latent_transport import PATHS  # noqa: E402
from scripts.run import run_one  # noqa: E402
from slp.config import load_yaml  # noqa: E402
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_protocol_scores  # noqa: E402
from slp.paths import OUTPUTS_DIR  # noqa: E402
from slp.utils.git import git_info  # noqa: E402

SOURCE = (ROOT / "outputs/runs/morae_v2ctrl_phoenix_only/morae_slp"
          / "seed0_20261126-051306-101792")
KEYS = {"hand_jpe": "soke_dtw_jpe_hand", "hand_pa": "soke_dtw_pa_jpe_hand"}
WORK = OUTPUTS_DIR / "morae_slp/latent_flow_pilots"

def json_save(path: Path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def build_config(source: Path, arm: str, updates: int, device: str, smoke: bool) -> dict:
    cfg = load_yaml(source / "config.yaml")
    if cfg["method_name"] != "morae_slp" or cfg["data"]["name"] != "phoenix_smplx":
        raise ValueError("Source must be a SignRAE PHOENIX run")
    for name in ("ae.pt", "model.pt"):
        if not (source / "checkpoints" / name).is_file():
            raise FileNotFoundError(source / "checkpoints" / name)
    hp = cfg["method"]
    hp.update({"device": device, "workers": 0, "init_jepa": None,
               "init_ae": str(source / "checkpoints/ae.pt"),
               "init_flow": str(source / "checkpoints/model.pt"),
               "val_limit": 16 if smoke else 128, "debug_limit": 48 if smoke else None,
               "export_predictions": True})
    hp["latent"]["recalibrate"] = False
    hp["text"]["finetune"] = False
    hp["flow"].update(updates=updates, warmup_updates=min(250, updates // 10),
                      eval_every=min(updates, 1000), batch_size=4 if smoke else 64,
                      microbatch=2 if smoke else 16, lr=5e-5, min_lr_ratio=.1,
                      ema_decay=.995, select="last", snapshot_steps=[])
    hp["sampler"].update(solver="euler", steps=5, cfg_scale=1, temperature=1.,
                         ensemble=1, decoder="mean", length_scale=1., lengths_from_npz=None,
                         batch_size=4 if smoke else 16)
    hp["transport"] = {"kind": arm, "window": 12, "clock_shift": .25,
                       "correlation_strength": .45}
    return cfg


def capture_scores(ctx, _model, split, poses, metrics):
    if not all(np.isfinite(score) for score in metrics.values()):
        raise ValueError("Non-finite dev score")
    scores = soke_protocol_scores(poses, split.targets)
    np.savez_compressed(
        ctx.run_dir / "paired_dev.npz",
        names=[item["name"] for item in split.inputs],
        groups=[broadcast_key(item["name"]) for item in split.inputs],
        lengths=[len(pose) for pose in poses],
        hand_jpe=(scores["jpe_lhand"] + scores["jpe_rhand"]) / 2,
        hand_pa=(scores["pa_lhand"] + scores["pa_rhand"]) / 2,
    )


def record_progress(root, state):
    if not state["complete"]:
        return
    rows = {}
    for arm, record in state["complete"].items():
        with np.load(Path(record["run"]) / "paired_dev.npz", allow_pickle=False) as scores:
            rows[arm] = {k: scores[k] for k in scores.files}
    pairs = [(arm, "iid") for arm in rows if arm != "iid" and "iid" in rows]
    pairs.extend((a, b) for a, b in (
        ("band_clock", "common_clock"),
        ("phase_covariance", "fixed_covariance"),
        ("phase_covariance", "shuffled_phase"),
    ) if a in rows and b in rows)
    contrasts = {}
    for arm, baseline in pairs:
        a, b = rows[arm], rows[baseline]
        for key in ("names", "groups", "lengths"):
            if not np.array_equal(a[key], b[key]):
                raise RuntimeError(f"Different {key} for paired {arm} vs {baseline}")
        result = {}
        for key in KEYS:
            mean, low, high, _ = cluster_bootstrap_ci(a[key] - b[key], a["groups"])
            result[key] = {"delta": mean, "ci95": [low, high],
                           "percent": 100 * mean / float(b[key].mean())}
        contrasts[f"{arm} vs {baseline}"] = result
    json_save(root / "results.json", {"arms": state["complete"], "contrasts": contrasts})
    print("Finished arms: " + ", ".join(state["complete"]), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="phoenix_seed0_5k")
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--updates", type=int, default=5000)
    p.add_argument("--arms", nargs="+", choices=PATHS, default=PATHS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--min-free-gib", type=float, default=10)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--smoke", action="store_true", help="Tiny real-data wiring check")
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", a.name):
        p.error("Invalid job name")
    if (a.updates < 1 or a.threads < 1 or a.min_free_gib < 0
            or len(set(a.arms)) != len(a.arms)):
        p.error("Use positive updates and threads, distinct arms and nonnegative GPU memory")
    return a


def fingerprint(source: Path) -> dict:
    entries = [Path(__file__), ROOT / "scripts/run.py"]
    entries += sorted((ROOT / "methods/morae_slp").glob("*.py"))
    entries += [source / "config.yaml", source / "checkpoints/ae.pt",
                source / "checkpoints/model.pt"]
    hashes = {}
    for path in entries:
        with path.open("rb") as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(8 << 20), b""):
                digest.update(block)
        hashes[str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)] = digest.hexdigest()
    return hashes


def wait_for_device(device, minimum, root, state):
    if device != "cuda" or not minimum:
        return
    while True:
        free, total = torch.cuda.mem_get_info()
        if minimum * 2**30 > total:
            raise ValueError("Requested free memory exceeds the size of this device")
        if free >= minimum * 2**30:
            return
        state["status"] = "waiting_for_gpu"
        state["free_gib"] = round(free / 2**30, 2)
        json_save(root / "status.json", state)
        print(f"Waiting for GPU memory. Free {state['free_gib']:.2f} GiB.", flush=True)
        time.sleep(30)


def main():
    args = parser()
    source = args.source.resolve()
    arms = list(args.arms)
    configs = {
        arm: build_config(source, arm, args.updates, args.device, args.smoke) for arm in arms
    }
    if args.plan:
        print(json.dumps(configs, indent=2))
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    torch.set_num_threads(args.threads)
    root = WORK / args.name
    root.mkdir(parents=True, exist_ok=True)
    with (WORK / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("Another latent-flow job holds the single-process lock") from error
        plan = {"data": "phoenix_smplx", "split": "val", "seed": 0,
                "source": str(source), "arms": arms, "updates": args.updates,
                "smoke": args.smoke, "device": args.device, "threads": args.threads,
                "hashes": fingerprint(source)}
        plan_path = root / "plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise SystemExit("This job name belongs to a different source or recipe")
        json_save(plan_path, plan)
        state_path = root / "status.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {"complete": {}}
        state.update(pid=os.getpid(), status="running", arm=None)
        json_save(state_path, state)
        git = git_info()
        try:
            record_progress(root, state)
            for arm in arms:
                if arm in state["complete"]:
                    continue
                state["arm"] = arm
                wait_for_device(args.device, args.min_free_gib, root, state)
                state["status"] = "running"
                json_save(state_path, state)
                started = time.monotonic()
                current = {}
                def evaluated(ctx, model, split, poses, metrics):
                    capture_scores(ctx, model, split, poses, metrics)
                    current.update({
                        "run": str(ctx.run_dir), "clips": len(poses), "metrics": metrics,
                        "wall_seconds": round(time.monotonic() - started, 1),
                    })
                run_one(configs[arm], 0, f"{args.name}_{arm}", "val", on_evaluated=evaluated,
                        source_git=git, method_class=PilotMethod,
                        dev_limit=6 if args.smoke else None)
                if not current:
                    raise RuntimeError(f"No evaluation was saved for {arm}")
                next_state = {**state, "complete": {**state["complete"], arm: current}}
                record_progress(root, next_state)
                state = next_state
                json_save(state_path, state)
                gc.collect()
                if args.device == "cuda":
                    torch.cuda.empty_cache()
            state.update(status="completed", arm=None)
        except BaseException as error:
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            json_save(state_path, state)


if __name__ == "__main__":
    main()
