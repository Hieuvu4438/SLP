"""Resume unfinished Phoenix redesign arms from the shared pilot checkpoints."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile

from system_redesign_phoenix import (
    ARMS,
    ROOT,
    SEED,
    WORK,
    Job,
    contrasts,
    evaluate_arm,
    fit_flow,
    precompute,
    rollout_directions,
    save_json,
)

import numpy as np
import torch

from methods.morae_slp.assignment import ConvMatcher, WindowMatcher
from methods.morae_slp.autoencoder import PoseFKLoss
from methods.morae_slp.dit import DurationHead, LatentDiT
from methods.morae_slp.redesign_codec import AssignmentCodec, encode, local_landmark_cache
from slp.paths import OUTPUTS_DIR
from slp.utils.seed import set_seed


@contextmanager
def locked(path, *, shared=False):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield


def read_json(path):
    return json.loads(path.read_text())


def verify_sources(plan, current_file):
    """Keep the training and evaluation code identical to the initial pilot."""
    for filename, expected in plan["hashes"].items():
        if not filename.endswith((".py", ".yaml")):
            continue
        with (ROOT / filename).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Code or configuration changed since pilot start: {filename}")
    return hashlib.sha256(current_file.read_bytes()).hexdigest()


def restore_model(model, state, device):
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False)


def checkpoint(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def pairs_to_indices(names, entries):
    lookup = {name: i for i, name in enumerate(names)}
    return np.asarray([[lookup[a], lookup[b]] for a, b in entries], dtype=np.int64)


def restore_instruments(out, train, dev, device):
    state = checkpoint(out / "instrument.pt")
    text_dim = train.tokens[0].size(1)
    poses = train.poses[0].size(1)
    independent = restore_model(ConvMatcher(poses * 2, text_dim), state["independent"], device)
    with np.load(out / "pairs.npz", allow_pickle=False) as pairs:
        exact = [
            (pairs_to_indices(train.names, pairs[f"oof_exact_{i}"]),
             torch.from_numpy(pairs[f"oof_exact_{i}_posterior"]))
            for i in range(3)
        ]
        dev_pairs = {key: pairs_to_indices(dev.names, pairs[key]) for key in ("dev", "dev_exact")}
    return {"main": np.sort(np.concatenate(state["folds"][:3])), "pairs": dev_pairs,
            "exact": exact, "independent": independent,
            "independent_scale": state["independent_scale"]}


def restore_codec(out, key, cfg, plan, train, dev, device, geometry=None):
    settings, precision = plan["settings"], plan["precision"]
    codec = restore_model(AssignmentCodec(**settings["codec"]),
                          checkpoint(out / key / "codec.pt"), device)
    if geometry is None:
        fk = PoseFKLoss(cfg["data"]["stats"]).to(device).eval().requires_grad_(False)
        geometry = [local_landmark_cache(clips, fk.fk, device) for clips in (train, dev)]
    mean, std = codec.latent_mean.cpu(), codec.latent_std.cpu()
    q = [[(x - mean) / std for x in encode(codec, clips, geo, device, precision)]
         for clips, geo in zip((train, dev), geometry, strict=True)]
    return codec, q, geometry


def restore_critic(out, key, kind, text_dim, dim, device):
    state = checkpoint(out / key / f"critic_{kind}.pt")
    model = restore_model(WindowMatcher(dim, text_dim), state["critic"], device)
    return model, state["scales"], state["caps"]


class Lane:
    def __init__(self, out, lane, smoke):
        self.out = out
        self.worker = Job(out / f"lane_{lane}", smoke)
        self.worker.out.mkdir(exist_ok=True)
        self.progress = self.worker.progress

    def publish(self, completed=None):
        with locked(self.out / ".parallel-results.lock"):
            result = read_json(self.out / "results.json")
            if completed is not None:
                arm, arm_result = completed
                result["flow"][arm] = arm_result
                result["contrasts"] = contrasts(self.out, result["flow"], result["eval_steps"])
                save_json(self.out / "results.json", result)
            status = read_json(self.out / "status.json")
            active = {p.parent.name: read_json(p) for p in self.out.glob("lane_*/status.json")}
            expected = {arm for arm, _, _ in ARMS}
            finished = set(result["flow"]) | set(result["skipped"])
            done = expected <= finished
            status.update(status=("completed" if done else "parallel"),
                          stage=("completed" if done else "p2_parallel"),
                          flow_arms_completed=list(result["flow"]), lanes=active,
                          updated_at=max(row["updated_at"] for row in active.values()))
            if not done and any(row["status"] == "failed" for row in active.values()):
                status["status"] = "failed"
            save_json(self.out / "status.json", status)


def run_lanes(lane, arms, plan, cfg):
    out = lane.out
    device = torch.device(plan["device"])
    precision, settings = plan["precision"], plan["settings"]
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    result = read_json(out / "results.json")
    bins = result["common_train_calibration_bins"]
    set_seed(plan["seed"])
    torch.set_num_threads(plan["threads"])
    train, dev = precompute(cfg, plan, lane, device)
    instruments = restore_instruments(out, train, dev, device)
    text_dim = train.tokens[0].size(1)
    # All arms use this same originally fitted duration head.
    duration_from = next(iter(result["flow"]))
    duration_state = checkpoint(out / duration_from / "generator.pt")["duration"]
    duration = restore_model(DurationHead(text_dim, token_count=False), duration_state, device)
    cache = {}
    geometry = None
    for arm, key, kind in ARMS:
        if arm not in arms:
            continue
        with locked(out / f".{arm}.lock"):
            result = read_json(out / "results.json")
            if arm in result["flow"] or arm in result["skipped"]:
                continue
            if key not in cache:
                lane.progress("restore_p2_codec", codec=key)
                codec, (train_q, dev_q), geometry = restore_codec(
                    out, key, cfg, plan, train, dev, device, geometry,
                )
                endpoint = restore_model(
                    LatentDiT(codec.latent_dim, text_dim, width=192, depth=4, heads=4, ff=512,
                              dropout=0.),
                    checkpoint(out / key / "endpoint_reference.pt"), device,
                )
                cache[key] = codec, train_q, dev_q, endpoint
            codec, train_q, dev_q, endpoint = cache[key]
            soft = restore_critic(out, key, "soft", text_dim, codec.latent_dim, device)
            bundle = (restore_critic(out, key, kind, text_dim, codec.latent_dim, device)
                      if kind in ("hard", "shuffled") else soft)
            if kind == "shuffled":
                bundle = bundle[0], *soft[1:]
            if plan["smoke"]:
                soft = (soft[0], {**soft[1], .5: 1.}, {**soft[2], .5: 1.})
                bundle = (bundle[0], {**bundle[1], .5: 1.}, {**bundle[2], .5: 1.})
            started = time.monotonic()
            model_path = out / arm / "generator.pt"
            if model_path.is_file():
                lane.progress("resume_p2_evaluation", arm=arm)
                state = checkpoint(model_path)
                if state["version"] != 1 or state["dit_args"] != settings["dit"]:
                    raise ValueError(f"Incompatible trained flow checkpoint: {model_path}")
                model = restore_model(LatentDiT(codec.latent_dim, text_dim, **settings["dit"]),
                                      state["dit"], device)
            else:
                lane.progress("p2_flow_start", arm=arm)
                model = fit_flow(kind, train, train_q, instruments, settings["dit"], settings,
                                 device, precision, SEED + 700, lane.progress, arm,
                                 critic_bundle=bundle, bins=bins)
            scores, remaining = {}, []
            for steps in settings["eval_steps"]:
                folder = out / arm
                artifacts = (folder / f"metrics_{steps}nfe.json", folder / f"paired_{steps}nfe.npz",
                             folder / f"predictions_{steps}nfe.npz")
                if model_path.is_file() and all(file.is_file() for file in artifacts):
                    try:
                        with np.load(artifacts[1], allow_pickle=False) as paired:
                            np.testing.assert_array_equal(paired["names"], dev.names)
                        with np.load(artifacts[2], allow_pickle=False) as predictions:
                            if predictions.files != dev.names.tolist():
                                raise ValueError("Dev predictions differ from the current manifest")
                        scores[str(steps)] = read_json(artifacts[0])
                        continue
                    except (ValueError, AssertionError, OSError, KeyError, BadZipFile):
                        pass
                remaining.append(steps)
            if remaining:
                scores.update(evaluate_arm(
                    lane, cfg, arm, model, codec, duration, dev, instruments,
                    {**settings, "eval_steps": remaining}, device, precision,
                ))
            scores["directions"] = rollout_directions(
                model, duration, endpoint, soft, dev, instruments["pairs"]["dev_exact"],
                dev_q, device, SEED,
            )
            scores["wall_seconds"] = time.monotonic() - started
            lane.publish((arm, scores))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--lane", type=int, choices=(1, 2), required=True)
    parser.add_argument("--arms", nargs="+", choices=[arm for arm, _, _ in ARMS], required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    out = WORK / args.name
    if out.parent != WORK:
        parser.error("Use the name of a pilot directory")
    gpu_lock = OUTPUTS_DIR / "morae_slp/latent_flow_pilots/.runner.lock"
    with locked(gpu_lock, shared=True), locked(out / f".lane_{args.lane}.lock"):
        plan = read_json(out / "plan.json")
        cfg = read_json(out / "config.json")
        checksum = verify_sources(plan, Path(__file__))
        with locked(out / ".parallel-results.lock"):
            result = read_json(out / "results.json")
            if not result["flow"]:
                raise ValueError("Complete an initial flow arm before resuming")
            result["eval_steps"] = plan["settings"]["eval_steps"]
            result["continuation_source_sha256"] = checksum
            save_json(out / "results.json", result)
        lane = Lane(out, args.lane, plan["smoke"])
        lane.progress("restore_p2", requested_arms=args.arms)
        lane.publish()
        try:
            run_lanes(lane, set(args.arms), plan, cfg)
        except BaseException as error:
            lane.worker.state.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        else:
            lane.worker.state["status"] = "completed"
        finally:
            lane.progress(lane.worker.state["status"])
            lane.publish()


if __name__ == "__main__":
    main()
