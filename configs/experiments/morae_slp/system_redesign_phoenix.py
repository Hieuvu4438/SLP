"""Single-process, seed-0 PHOENIX train/dev pilot for the proposed SignRAE redesign."""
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
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from methods.morae_slp.assignment import ConvMatcher, assignment_scores, load_clips  # noqa: E402
from methods.morae_slp.autoencoder import PoseFKLoss  # noqa: E402
from methods.morae_slp.redesign_codec import (  # noqa: E402
    fit_and_audit_codec,
    fit_codec,
    fit_encoder,
    local_landmark_cache,
)
from methods.morae_slp.redesign_flow import (  # noqa: E402
    fit_critic,
    fit_duration,
    fit_endpoint,
    fit_flow,
    rollout_directions,
    sample,
)
from methods.morae_slp.redesign_instrument import fit_instrument, read_logits  # noqa: E402
from methods.morae_slp.stages import atomic_save  # noqa: E402
from methods.morae_slp.text import TextEncoder  # noqa: E402
from slp import config as config_lib  # noqa: E402
from slp.data.sign_smplx import load_sign_smplx_split  # noqa: E402
from slp.evaluation import evaluate  # noqa: E402
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_protocol_scores  # noqa: E402
from slp.paths import OUTPUTS_DIR  # noqa: E402
from slp.utils.git import git_info  # noqa: E402
from slp.utils.seed import set_seed  # noqa: E402

WORK = OUTPUTS_DIR / "morae_slp/system_redesign"
SEED = 0
ARMS = (
    ("recon_cfm", "encoder_link_recon", "cfm"),
    ("link_cfm", "encoder_link_codec_link", "cfm"),
    ("recon_gradient", "encoder_link_recon", "soft"),
    ("link_gradient", "encoder_link_codec_link", "soft"),
    ("link_reverse", "encoder_link_codec_link", "reverse"),
    ("link_hard_critic", "encoder_link_codec_link", "hard"),
    ("link_shuffled_teacher", "encoder_link_codec_link", "shuffled"),
)


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="phoenix_seed0")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rate", type=int, choices=(32, 64, 96), default=64)
    p.add_argument("--teacher-updates", type=int, default=700)
    p.add_argument("--encoder-updates", type=int, default=800)
    p.add_argument("--codec-updates", type=int, default=1000)
    p.add_argument("--critic-updates", type=int, default=700)
    p.add_argument("--flow-updates", type=int, default=1600)
    p.add_argument("--smoke", action="store_true", help="Exercise all arms at tiny budgets")
    p.add_argument("--plan", action="store_true")
    a = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", a.name):
        p.error("Use letters, digits, underscores and hyphens in the job name")
    if min(a.threads, a.teacher_updates, a.encoder_updates, a.codec_updates,
           a.critic_updates, a.flow_updates) < 1:
        p.error("Update budgets and thread count must be positive")
    return a


def plan_for(args):
    cfg = config_lib.compose("morae_slp", "phoenix_smplx", [])
    settings = {
        "teacher_updates": args.teacher_updates, "encoder_updates": args.encoder_updates,
        "codec_updates": args.codec_updates, "critic_updates": args.critic_updates,
        "flow_updates": args.flow_updates, "duration_updates": 600, "readout_updates": 350,
        "pair_batch": 8, "flow_batch": 24, "flow_pair_batch": 6, "fk_frames": 4,
        "encoder_weight": .15, "codec_weight": .20, "flow_weight": 1., "flow_lr": 3e-4,
        "codec": {"width": 384, "depth": 8, "dim": args.rate,
                  "decoder_width": 384, "decoder_depth": 4},
        "dit": {"width": 384, "depth": 8, "heads": 8, "ff": 1536, "dropout": .1},
        "eval_steps": [5, 20],
    }
    if args.smoke:
        settings.update({key: 2 for key in settings if key.endswith("_updates")})
        settings.update(pair_batch=2, flow_batch=4, flow_pair_batch=2, fk_frames=2,
                        codec={"width": 64, "depth": 1, "dim": args.rate,
                               "decoder_width": 64, "decoder_depth": 1},
                        dit={"width": 64, "depth": 1, "heads": 4, "ff": 128, "dropout": .1})
    text = {key: cfg["method"]["text"][key] for key in ("backend", "model", "max_tokens",
                                                       "byte_dim")}
    return cfg, {"data": cfg["data"], "text": text, "seed": SEED, "split": "val",
                 "device": args.device, "dev_clips": 64 if args.smoke else None,
                 "train_clips": 480 if args.smoke else None, "threads": args.threads,
                 "precision": "bf16" if args.device == "cuda" else "fp32",
                 "smoke": args.smoke, "settings": settings, "arms": ARMS}


def asset_hashes(plan):
    files = [Path(__file__), *sorted((ROOT / "methods/morae_slp").glob("*.py"))]
    files += [ROOT / "src/slp/data/sign_smplx.py", ROOT / "src/slp/skeleton_fk.py",
              ROOT / "src/slp/evaluation/metrics.py", ROOT / "configs/data/phoenix_smplx.yaml"]
    data = ROOT / plan["data"]["root"]
    stats = ROOT / plan["data"]["stats"]
    text = ROOT / plan["text"]["model"]
    files.extend((data / "phoenix14t.train", data / "phoenix14t.dev", stats / "mean.pt",
                  stats / "std.pt", ROOT / "methods/morae_slp/config.yaml"))
    files.extend(text / item for item in ("config.json", "sentencepiece.bpe.model",
                                          "map_ids.pkl", "pytorch_model.bin"))
    hashes = {}
    for filename in files:
        h = hashlib.sha256()
        with filename.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024**2), b""):
                h.update(block)
        hashes[str(filename.relative_to(ROOT))] = h.hexdigest()
    return hashes


class Job:
    def __init__(self, out, smoke):
        self.out = out
        self.state = {"pid": os.getpid(), "seed": SEED, "status": "running", "smoke": smoke,
                      "started_at": datetime.now().astimezone().isoformat(timespec="seconds")}
        self.result = {"seed": SEED, "split": "val", "smoke": smoke, "codec": {},
                       "critic": {}, "flow": {}, "skipped": {}}

    def progress(self, stage, update=None, total=None, loss=None, seconds=None, **extra):
        current = {"stage": stage, "update": update, "total": total, "loss": loss,
                   "seconds_in_stage": seconds, **extra}
        self.state.update(current, updated_at=datetime.now().astimezone().isoformat(
            timespec="seconds"))
        save_json(self.out / "status.json", self.state)
        with (self.out / "progress.jsonl").open("a") as handle:
            handle.write(json.dumps({**current, "time": self.state["updated_at"]},
                                    allow_nan=False) + "\n")
        if update is None:
            print(f"{self.state['updated_at']} {stage}", flush=True)
        else:
            print(f"{stage} {update}/{total} loss={loss:.5f} elapsed={seconds:.1f}s", flush=True)

    def report(self):
        save_json(self.out / "results.json", self.result)


def precompute(cfg, plan, job, device):
    job.progress("load_phoenix_train_dev")
    encoder = TextEncoder(**plan["text"]).to(device).eval().requires_grad_(False)
    train = load_clips(load_sign_smplx_split(cfg, "train"), encoder, device, plan["train_clips"])
    dev = load_clips(load_sign_smplx_split(cfg, "val"), encoder, device, plan["dev_clips"])
    encoder.cpu()
    del encoder
    return train, dev


def codec_gate(results):
    compare = ("encoder_link_recon", "encoder_link_codec_link")
    baseline, linked = (results[key]["cal"] for key in compare)
    margins = {key: linked[key] / max(1e-8, baseline[key]) - 1
               for key in ("mse", "fk_body", "fk_hand")}
    gains = {key: baseline[key]["logloss"] - linked[key]["logloss"]
             for key in ("decoded", "latent")}
    return {"pass": min(gains.values()) >= .03 and max(margins.values()) <= .02,
            "logloss_gain": gains, "distortion_relative_change": margins}


def evaluate_arm(job, cfg, arm, model, codec, duration, dev, instruments, settings, device,
                 precision):
    here = job.out / arm
    here.mkdir(exist_ok=True)
    atomic_save({
        "version": 1, "codec_args": settings["codec"], "dit_args": settings["dit"],
        "dit": model.state_dict(), "codec": codec.state_dict(), "duration": duration.state_dict(),
        "text": {key: cfg["method"]["text"][key] for key in ("backend", "model", "max_tokens",
                                                             "byte_dim")},
    }, here / "generator.pt")
    results = {}
    target = [x.numpy() for x in dev.poses]
    evaluator = instruments["independent"]
    pairs = instruments["pairs"]["dev"]
    for nfe in settings["eval_steps"]:
        job.progress(f"{arm}_eval_{nfe}nfe")
        poses, q = sample(model, codec, duration, dev, nfe, device, precision, SEED)
        arrays = [x.numpy() for x in poses]
        metrics = evaluate(arrays, target, cfg["eval"]["metrics"])
        scores = soke_protocol_scores(arrays, target)
        logits = read_logits(evaluator, dev, pairs, device, velocity=True, motion=poses)
        readout = torch.load(here.parent / ("encoder_link_recon" if arm.startswith("recon_")
                                             else "encoder_link_codec_link") / "readout.pt",
                             weights_only=True, map_location=device)
        latent_evaluator = ConvMatcher(codec.latent_dim, dev.tokens[0].size(1)).to(device).eval()
        latent_evaluator.load_state_dict(readout["model"])
        latent = read_logits(latent_evaluator, dev, pairs, device, motion=q)
        results[str(nfe)] = {
            "geometry": metrics,
            "decoded_assignment": assignment_scores(logits, instruments["independent_scale"]),
            "latent_assignment": assignment_scores(latent, readout["scale"]),
            "clips": len(arrays), "pairs": len(pairs),
        }
        save_json(here / f"metrics_{nfe}nfe.json", results[str(nfe)])
        np.savez_compressed(here / f"paired_{nfe}nfe.npz", names=dev.names, groups=dev.groups,
                            lengths=[len(x) for x in poses], body_jpe=scores["jpe_body"],
                            hand_jpe=(scores["jpe_lhand"] + scores["jpe_rhand"]) / 2,
                            hand_pa=(scores["pa_lhand"] + scores["pa_rhand"]) / 2,
                            pair_ids=dev.names[pairs], pair_groups=dev.groups[pairs],
                            pair_logit=logits.reshape(-1).numpy() * instruments["independent_scale"])
        np.savez_compressed(here / f"predictions_{nfe}nfe.npz",
                            **dict(zip(dev.names, arrays, strict=True)))
    return results


def contrasts(out, completed, steps):
    rows = {}
    comparisons = (
        ("link_cfm", "recon_cfm"), ("recon_gradient", "recon_cfm"),
        ("link_gradient", "link_cfm"), ("link_gradient", "recon_gradient"),
        ("link_gradient", "link_reverse"), ("link_gradient", "link_hard_critic"),
        ("link_gradient", "link_shuffled_teacher"),
    )

    def load(arm, nfe):
        with np.load(out / arm / f"paired_{nfe}nfe.npz", allow_pickle=False) as f:
            return dict(f)

    def summarize(diff, groups):
        mean, lo, hi, _ = cluster_bootstrap_ci(diff, groups)
        return {"delta": mean, "ci95": [lo, hi]}

    for arm, base in comparisons:
        if arm not in completed or base not in completed:
            continue
        rows[f"{arm} vs {base}"] = {}
        for nfe in steps:
            a, b = load(arm, nfe), load(base, nfe)
            for key in ("names", "groups", "lengths", "pair_ids", "pair_groups"):
                if not np.array_equal(a[key], b[key]):
                    raise ValueError(f"Pairing differs for {arm} and {base}: {key}")
            comparisons_nfe = {
                key: {**summarize(a[key] - b[key], a["groups"]),
                      "percent": float(100 * (a[key].mean() / b[key].mean() - 1))}
                for key in ("body_jpe", "hand_jpe", "hand_pa")
            }
            gain = np.logaddexp(0, -a["pair_logit"]) - np.logaddexp(0, -b["pair_logit"])
            first = np.sort(a["pair_groups"], axis=1)
            intervals = [summarize(gain, first[:, side]) for side in (0, 1)]
            comparisons_nfe["assignment_logloss"] = {
                "delta": intervals[0]["delta"],
                "ci95_envelope": [min(x["ci95"][0] for x in intervals),
                                  max(x["ci95"][1] for x in intervals)],
            }
            rows[f"{arm} vs {base}"][str(nfe)] = comparisons_nfe
    factorial = ("link_gradient", "link_cfm", "recon_gradient", "recon_cfm")
    if all(arm in completed for arm in factorial):
        rows["factorial_interaction"] = {}
        for nfe in steps:
            a, b, c, d = [load(arm, nfe) for arm in factorial]
            rows["factorial_interaction"][str(nfe)] = {
                key: summarize(a[key] - b[key] - c[key] + d[key], a["groups"])
                for key in ("body_jpe", "hand_jpe", "hand_pa")
            }
    return rows


def run(cfg, plan, job):
    settings, precision = plan["settings"], plan["precision"]
    device = torch.device(plan["device"])
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    train, dev = precompute(cfg, plan, job, device)
    instruments = fit_instrument(train, dev, device, precision, SEED,
                                 settings["teacher_updates"], job.out, job.progress)
    job.result["instrument"] = instruments["audit"]
    job.report()
    job.progress("p1_fk_cache")
    fk = PoseFKLoss(cfg["data"]["stats"]).to(device).eval().requires_grad_(False)
    train_geo, dev_geo = [local_landmark_cache(clips, fk.fk, device) for clips in (train, dev)]
    spaces, latents = {}, {}
    for encoder_link in (False, True):
        job.progress("p1_encoder_start", linked=encoder_link)
        encoder = fit_encoder(settings["codec"], encoder_link, train, train_geo, instruments,
                              settings, device, precision, SEED + 200, job.progress)
        for codec_link in (False, True):
            key = ("encoder_link" if encoder_link else "encoder_masked") + (
                "_codec_link" if codec_link else "_recon")
            job.progress("p1_codec_start", arm=key)
            path = job.out / key / "codec.pt"
            codec = fit_codec(settings["codec"], encoder, codec_link, train, train_geo, instruments,
                              settings, fk, device, precision, SEED + 300, job.progress, key)
            report, train_q, dev_q = fit_and_audit_codec(
                codec, train, dev, train_geo, dev_geo, instruments, settings, fk, device, precision,
                SEED + 350, path,
            )
            job.result["codec"][key] = report
            job.report()
            if encoder_link:
                spaces[key] = codec
                latents[key] = (train_q, dev_q)
            else:
                del codec, train_q, dev_q
        del encoder
    del train_geo, dev_geo
    job.result["codec_gate"] = codec_gate(job.result["codec"])
    job.result["full_training_gate"] = bool(job.result["codec_gate"]["pass"]
                                            and instruments["audit"]["pass"])
    job.report()
    text_dim = train.tokens[0].size(1)
    duration = fit_duration(train, instruments["main"], text_dim, settings, device, precision,
                            SEED + 400, job.progress)
    bundles, endpoint, eligible = {}, {}, {}
    for key, (train_q, dev_q) in latents.items():
        job.progress("p2_critic_start", codec=key)
        endpoint[key] = fit_endpoint(train, train_q, instruments["reference"], settings, device,
                                     precision, SEED + 500, job.progress)
        atomic_save(endpoint[key].state_dict(), job.out / key / "endpoint_reference.pt")
        kinds = ("soft", "hard", "shuffled") if key.endswith("_codec_link") else ("soft",)
        for kind in kinds:
            job.progress("p2_critic_fit", codec=key, critic=kind)
            model, scale, cap, bins, score = fit_critic(
                kind, train, train_q, dev, dev_q, instruments, endpoint[key], settings,
                device, precision, SEED + 600, job.out / key / f"critic_{kind}.pt",
                log=lambda *args: job.progress(f"p2_critic_{kind}", *args),
            )
            bundles[key, kind] = (model, scale, cap)
            job.result["critic"][f"{key}/{kind}"] = score
            if kind == "soft":
                eligible[key] = set(bins)
            job.report()
    bins = sorted(set.intersection(*eligible.values()))
    if plan["smoke"]:
        bins = [.5]
        bundles = {name: (m, {**s, .5: 1.}, {**c, .5: 1.}) for name, (m, s, c) in bundles.items()}
    job.result["common_train_calibration_bins"] = bins
    job.report()
    for arm, key, kind in ARMS:
        if not bins and kind != "cfm":
            job.result["skipped"][arm] = "No audited time bin was common to both codecs."
            job.report()
            continue
        train_q, dev_q = latents[key]
        choice = kind if kind in ("hard", "shuffled") else "soft"
        bundle = bundles[key, choice]
        if kind == "shuffled":
            # The shuffled-soft target need not calibrate. Keep the same scale and clipping
            # budget as its intact comparator so the control still applies a direction.
            bundle = bundle[0], *bundles[key, "soft"][1:]
        job.progress("p2_flow_start", arm=arm)
        started = time.monotonic()
        model = fit_flow(kind, train, train_q, instruments, settings["dit"], settings, device,
                         precision, SEED + 700, job.progress, arm, critic_bundle=bundle, bins=bins)
        result = evaluate_arm(job, cfg, arm, model, spaces[key], duration, dev, instruments,
                              settings, device, precision)
        result["directions"] = rollout_directions(
            model, duration, endpoint[key], bundles[key, "soft"], dev,
            instruments["pairs"]["dev_exact"], dev_q, device, SEED,
        )
        result["wall_seconds"] = time.monotonic() - started
        job.result["flow"][arm] = result
        job.result["contrasts"] = contrasts(job.out, job.result["flow"], settings["eval_steps"])
        job.report()
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main(argv=None):
    args = arguments(argv)
    os.chdir(ROOT)
    cfg, plan = plan_for(args)
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    WORK.mkdir(parents=True, exist_ok=True)
    lock_path = OUTPUTS_DIR / "morae_slp/latent_flow_pilots/.runner.lock"
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("A SignRAE pilot already holds the GPU job lock") from error
        out = WORK / args.name
        out.mkdir(exist_ok=True)
        if (out / "plan.json").exists():
            raise SystemExit(f"{out} already contains a pilot. Use a new name.")
        job = Job(out, args.smoke)
        job.progress("validate_inputs")
        try:
            plan["hashes"] = asset_hashes(plan)
            plan["git"] = git_info()
            save_json(out / "plan.json", plan)
            save_json(out / "config.json", cfg)
            set_seed(SEED)
            torch.set_num_threads(args.threads)
            run(cfg, plan, job)
        except BaseException as error:
            job.state.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        else:
            job.state["status"] = "completed"
        finally:
            job.progress(job.state["status"])


if __name__ == "__main__":
    main()
