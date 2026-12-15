"""Short, full-width timings on the native train split."""

import time

import numpy as np
import torch

from ..soke_eval import write_json
from .data import Source, cohort
from .masks import policy
from .optimize import FullDecoder, initialize


def measure(study, steps):
    """Measure full-batch stage costs after warmup; no candidate or test selection."""
    if steps < 8:
        raise ValueError("Use at least eight measured updates per stage")
    study.prepare(study.cfg["seed"])
    t = study.trainer
    t.hp["flow"]["heun_steps"] = study.cfg["full_heun_steps"]
    t.log("Profile uses the full architecture and effective batch, with few optimizer updates.")
    train = study.data["train"]
    train_probe = cohort(train, 256, t.seed, "profile")
    small = Source(train_probe, t.hand_mean, t.hp, paired=True, cache=study.cache)
    report = {}
    started = time.monotonic()

    def run(name, stage, constructor, source, schedule, start_seed, **kwargs):
        directory = study.output / "profile" / name
        model = initialize(t.seed + start_seed, constructor)
        warmup = 4
        t.optimize(stage, model, source, warmup, schedule, directory, study.identity,
                   seed_offset=start_seed, **kwargs)
        t.optimize(stage, model, source, steps + warmup, schedule, directory, study.identity,
                   seed_offset=start_seed, **kwargs)
        import json

        rows = [json.loads(line) for line in (directory / "updates.jsonl").read_text().splitlines()]
        first = next(row for row in rows if row["step"] == warmup)
        last = next(row for row in rows if row["step"] == warmup + steps)
        report[name] = {"seconds_per_update": (last["elapsed_seconds"] - first["elapsed_seconds"]) / steps,
                        "peak_allocated_mib": max(row["peak_cuda_mib"] or 0 for row in rows),
                        "updates": steps, "native_frames_per_clip": last["train"]["native_frames_per_clip"]}
        return model

    stages = t.hp["stages"]
    jepa = run("ssl_J", "SSL", t.learner, study.ssl_source, stages["c1"], 0, weights=policy("J-only"))
    run("ssl_C0_event", "SSL", t.learner, study.ssl_source, stages["c1"], 0, weights=policy("C0"))
    teacher = jepa.teacher
    del jepa
    codec = run("codec", "CODEC", lambda: t.make_codec(teacher), study.clean_source,
                stages["c2"], 300)
    run("full_h", "FULL", lambda: FullDecoder(teacher, t.geometry.distances,
                                             t.hp["codec"]["decoder"]).to(t.device),
        study.clean_source, stages["c2"], 100)
    text_start = time.monotonic()
    for cpu in small.sequential(train_probe, metadata_only=True):
        t.text_for(cpu.items)
    report["text_cache_seconds_per_clip"] = (time.monotonic() - text_start) / len(train_probe)
    t.duration = run("length", "LENGTH", lambda: t.make_duration(train), small,
                     stages["length"], 200)
    t.codec = codec
    latent_start = time.monotonic()
    latents = t.latent_cache(codec, small, train_probe, study.check_dev,
                             study.output / "profile/latent_cache.pt", study.identity)
    report["latent_cache_seconds_per_clip"] = ((time.monotonic() - latent_start) /
                                               (len(train_probe) + len(study.check_dev)))
    t.flow = run("flow", "FLOW", t.make_flow, small, stages["c4"], 400, latents=latents)
    for field, heun in (("cheap", study.cfg["cheap_heun_steps"]), ("full", study.cfg["full_heun_steps"])):
        at = time.monotonic()
        result = study.evaluator().generated(study.check_dev, heun)
        report[field + "_eval_seconds_per_clip"] = (time.monotonic() - at) / len(result["per_clip"])
    report["warm_profile_wall_seconds"] = time.monotonic() - started
    report["device"] = torch.cuda.get_device_name(t.device) if t.device.type == "cuda" else "CPU"
    report["clips_per_update"] = t.hp["clips_per_update"]
    report["microbatch"] = t.hp["microbatch"]
    report["dtype"] = "bf16" if t.bf16 else "fp32"
    # These are throughput ranges, not measured training convergence rates.
    ssl = [report[k]["seconds_per_update"] for k in ("ssl_J", "ssl_C0_event")]
    rates = {"basis": f"Full-width short native-25 profile on {report['device']}; "
                     "SSL late range includes throughput variability (not measured at convergence)",
             "ssl_early_s": [min(ssl) * .92, max(ssl) * 1.30],
             "ssl_late_s": [min(ssl) * .90, max(ssl) * 1.20]}
    for key in ("codec", "full_h", "flow", "length"):
        value = report[key]["seconds_per_update"]
        rates[key + "_s"] = [value * .9, value * 1.30]
    if not np.isfinite([v for k, pair in rates.items() if k != "basis" for v in pair]).all():
        raise FloatingPointError("Nonfinite profile")
    write_json(study.output / "profile.json", report)
    write_json(study.output / "estimate_rates.json", rates)
    return report
