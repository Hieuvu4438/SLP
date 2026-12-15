"""SSL_SLP R1 / R2 transfer runs inside affinity_v3 (protocol 07 §10.3-§10.4).

The SSL_SLP (SignRAE) frame model lives in ``ssl_slp/`` (pinned copy, see ``ssl_slp/SOURCE.md``).

R1 - frame-token legacy integration.  Same frame encoder, predictor, Gaussian codec, DiT flow
and duration head; only the mask geometry changes (``frame_policy``: core families at p = 1,
manual-only, velocity closure in ``SignJEPA.channel_mask``, original frame teacher loss).  Arms:
J-only (reference), R0N_TRAJ (native whole-trajectory bridge), R-only (non-semantic control),
the selected policy, its rung-A best constituent and its measured parents.  The gradient/proxy
audit is repeated on the frame model (``frame_measure``); core affinities are never reused.

R2 - encoder replacement.  The frozen core EMA teacher of each arm (J-only, selected, best
constituent; all from the core study) + a trainable ``JointTimeAdapter`` from ``[K, 40, 192]``
to frame features; codec and generator freshly initialized with one recipe for every arm.
``r2_compatibility`` checks native data, rotation order, normalizer and cadence first.

Every comparison is paired on identical PHOENIX dev IDs against J-only of the same track
(R2 vs R1 conflates architecture and is never used as a causal mask test).  The test split is
never read here.
"""

import copy
import json
import logging
from pathlib import Path

import numpy as np
import torch
import yaml

from slp.skeleton_fk import SkeletonFK

from ..soke_eval import SOKE_ROOT, sha256, write_json
from ..v2_controlled_native25.evaluate import GEO
from ..v2_controlled_native25.select import weighted_log
from ..v2_controlled_native25.study import merge
from . import frame_measure, transfer
from .frame_policy import frame_random_bank
from .signrae_export import selection
from .ssl_slp import stages
from .ssl_slp.autoencoder import LatentSpace
from .ssl_slp.data import load_split, load_stats, neutral_face_normalized, stats_hash
from .ssl_slp.training import RunContext
from .ssl_slp.v2_teacher import ENCODER_KEYS, physical_rot6d

CONFIG = Path(__file__).with_name("ssl_slp") / "config.yaml"
ASSETS = SOKE_ROOT / "deps"
DATASET = "phoenix_smplx"
TRACKS = ("r1", "r2")
LOG = logging.getLogger("affinity_v3.ssl_slp")


def load_config(path=None):
    cfg = yaml.safe_load(CONFIG.read_text())
    return merge(cfg, yaml.safe_load(Path(path).read_text())) if path else cfg


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_json(path, data)


def plan(output, seed, resolve):
    """R1/R2 arms from the dev-only lock (same selection rule as the export)."""
    output = Path(output)
    lock_path = output / "final_lock.json"
    final_lock = read(lock_path) if lock_path.exists() else {}
    winner, best, parents, status = selection(final_lock, read(output / f"seed{seed}" / "rung_A.json"))
    named = [n for n in dict.fromkeys((winner, best, *parents)) if n and n not in ("J-only", "R-only")]
    r1 = {"J-only": {"J": 100.0}, "R0N_TRAJ": None, "R-only": {"R": 100.0}}
    r1 |= {n: resolve(n) for n in named}
    r2 = {"J-only": {"J": 100.0}} | {n: resolve(n) for n in (winner, best)
                                    if n and n != "J-only"}
    return {"status": status, "selected": winner, "best_constituent": best, "parents": parents,
            "r1": r1, "r2": r2,
            "final_lock_sha256": sha256(lock_path) if lock_path.exists() else None}


def arm_hp(base, track, name, weights, *, device, core_encoder=None):
    """SSL_SLP hyper-parameters of one arm; R1 changes only the mask policy."""
    hp = copy.deepcopy(base)
    hp |= {"device": device, "face_policy": "neutral"}
    hp["jepa"]["mask"] |= {"manual_only": True, "policy": name, "affinity_weights": None}
    if track == "r1":
        hp["encoder"]["kind"] = "frame"
        if name != "R0N_TRAJ":
            hp["jepa"]["mask"]["affinity_weights"] = dict(weights)
    elif track == "r2":
        hp["encoder"] |= {"kind": "v2_teacher", "v2": dict(core_encoder)}
    else:
        raise ValueError(f"Unknown track {track}")
    return hp


def r1_bank(root, cfg, stats, *, seed, clips, draws, train=None):
    """Frame-level R severity bank, train-only, shared by every R1 arm."""
    path = Path(root) / "r1" / "frame_r_bank.json"
    if path.exists():
        return read(path)
    hp = cfg["method"]
    if train is None:
        train = load_split(cfg["datasets"][DATASET], "train", stats, face_policy="neutral")
    rng = np.random.default_rng([seed, 7])
    indices = sorted(rng.choice(len(train), size=min(clips, len(train)), replace=False).tolist())
    bank = frame_random_bank(train, indices, crop=(int(hp["jepa"]["crop_min"]),
                                                   int(hp["jepa"]["crop_max"])),
                             draws=draws, seed=seed)
    save(path, bank)
    return bank


def core_teacher(output, seed, name, core_hp, *, path=None):
    """Frozen EMA teacher of ``name`` from the core study plus the core pose normalizer."""
    output = Path(output)
    if path is None:
        lock = read(output / "final_lock.json")
        record = lock["candidates"][name]["seeds"][str(seed)]
        path = output / f"seed{seed}" / name / "ssl" / f"step{int(record['teacher_step']):06d}.pt"
        if sha256(path) != record["teacher_sha256"]:
            raise ValueError(f"{path} is not the locked teacher of {name}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    encoder = {k[len("teacher."):]: v for k, v in state["model"].items() if k.startswith("teacher.")}
    stats = torch.load(output / "shared" / "pose_stats.pt", map_location="cpu", weights_only=True)
    cfg = {"patch": core_hp["patch"], **{k: core_hp["encoder"][k] for k in ENCODER_KEYS
                                         if k != "patch"}}
    return {"encoder": encoder, "pose_stats": stats["model"], "config": cfg,
            "path": str(path), "sha256": sha256(path)}


def hand_mean(stats, smplx_dir=ASSETS / "smpl_models"):
    fk = SkeletonFK(str(smplx_dir), str(stats))
    return fk.hand_mean[:40].float().cpu()


def phoenix_splits(cfg, stats):
    """(train, dev, dev with the official GT face) from the pinned SignRAE loaders."""
    data = cfg["datasets"][DATASET]
    return (load_split(data, "train", stats, face_policy="neutral"),
            load_split(data, "val", stats, face_policy="neutral"),
            load_split(data, "val", stats, face_policy="full"))


def run_arm(track, name, weights, *, root, cfg, seed, device, stats, bank=None, teacher=None,
            snapshot_steps=(), splits=None, smplx_dir=ASSETS / "smpl_models"):
    """JEPA (R1 only) -> codec -> calibration -> flow -> dev predictions -> dev scores."""
    from .ssl_slp.evaluate import SMPLXJoints, evaluate_predictions
    from .ssl_slp.method import Method

    arm = Path(root) / track / name
    report_path = arm / "dev.json"
    if report_path.exists():
        return read(report_path)
    hp = arm_hp(cfg["method"], track, name, weights, device=device,
                core_encoder=teacher["config"] if teacher else None)
    data = cfg["datasets"][DATASET]
    train, dev, reference = splits or phoenix_splits(cfg, stats)
    mean, std = load_stats(stats)
    dev_t = torch.device(device)
    precision = hp["precision"]
    ae_path = arm / "ae.pt"
    extra = {"track": track, "arm": name, "mask_policy": name, "affinity_weights": weights,
             "stats_sha256": stats_hash(stats)}
    if not ae_path.exists():
        ctx = RunContext(arm / "pretrain", seed, LOG)
        if track == "r1":
            jepa_path = arm / "pretrain" / "jepa.pt"
            jepa, arch, _ = stages.train_jepa(
                train, dev, hp, dev_t, precision, ctx, jepa_path, val_limit=hp["val_limit"],
                motion_bank=bank, resume_path=arm / "pretrain" / "jepa_resume.pt",
                snapshot_steps=set(snapshot_steps) or None, stats_sha=stats_hash(stats),
                soke_stats=(mean, std))
            spec = stages.space_spec(hp, arch)
            extra |= {"teacher_sha256": sha256(jepa_path)}
        else:
            spec = stages.space_spec(hp)
            extra |= {"teacher_sha256": teacher["sha256"], "teacher_path": teacher["path"]}
        torch.manual_seed(seed)
        space = LatentSpace(**spec).to(dev_t)
        space.set_neutral_face(torch.from_numpy(neutral_face_normalized(mean, std)))
        if track == "r1":
            space.load_teacher(jepa)
            del jepa
        else:
            space.provider.set_soke_assets(torch.from_numpy(mean), torch.from_numpy(std),
                                           hand_mean(stats, smplx_dir))
            space.provider.load_v2_teacher(teacher["encoder"], teacher["pose_stats"])
            space.to(dev_t)
        trained = arm / "pretrain" / "ae_trained.pt"
        stages.train_autoencoder(space, spec, train, dev, hp, dev_t, precision, ctx, trained,
                                 val_limit=hp["val_limit"], extra_meta=extra)
        space.eval().requires_grad_(False)
        info = stages.calibrate(space, train, hp, dev_t)
        stages.save_space(space, spec, ae_path, {"calibration": info, **extra})

    flow_dir = arm / "flow"
    model_path = flow_dir / "checkpoints" / "model.pt"
    fhp = copy.deepcopy(hp)
    recipe = cfg["runs"]["phoenix"]
    fhp |= {"init_ae": str(ae_path), "init_flow": None}
    fhp["latent"]["recalibrate"] = True
    fhp["flow"] |= {k: recipe[k] for k in ("updates", "lr", "warmup_updates") if k in recipe}
    fhp["sampler"]["temperature"] = recipe.get("temperature", 1.0)
    run_cfg = {"method": fhp, "data": {"name": DATASET, **data}, "seed": seed}
    ctx = RunContext(flow_dir, seed, LOG)
    model = Method(run_cfg, ctx)
    if not model_path.exists():
        model.fit(train, dev)
    else:
        model.load_checkpoint(model_path)
    predictions = model.predict(dev.inputs)
    if [i["name"] for i in reference.inputs] != [i["name"] for i in dev.inputs]:
        raise ValueError("Reference and generation dev cohorts differ")
    keys = [f"{item.get('src', 'phoenix')}/{item['name']}" for item in reference.inputs]
    fk = SMPLXJoints(str(smplx_dir), stats, device)
    report = evaluate_predictions(predictions, [reference.targets[i] for i in range(len(reference))],
                                  fk, keys=keys, expect_neutral_face=True)
    report |= {"track": track, "arm": name, "weights": weights, "split": "val",
               "model_sha256": sha256(model_path), "ae_sha256": sha256(ae_path),
               **({"teacher_sha256": teacher["sha256"]} if teacher else {})}
    save(report_path, report)
    return report


def compare(reports, *, seed, draws, reference="J-only"):
    """Paired dev contrasts against J-only of the same track (07 §7.2 estimand)."""
    ref = reports[reference]
    means = {n: {m: float(np.mean([c[m] for c in r["per_clip"].values()])) for m in GEO}
             for n, r in reports.items()}
    rows = {}
    for name, report in reports.items():
        if name == reference:
            continue
        c = transfer.contrast(report, ref, seed=seed, draws=draws)
        rows[name] = {"e_geo": weighted_log(means[name], means[reference], GEO), **c,
                      "class": transfer.classify(c["delta_q"], c["ci95"])}
    return {"reference": reference, "rows": rows, "means": means, "margin": transfer.MARGIN,
            "split": "val"}


def frame_audit(root, cfg, stats, groups, *, seed, families, eta, direction_only, batches,
                batch_size, device, bank, arm="J-only", train=None):
    """§10.3 gradient/TAG audit on the R1 frame model, at the snapshots of ``arm``."""
    snapshots = sorted((Path(root) / "r1" / arm / "pretrain" / "snapshots").glob("jepa_step_*.pt"),
                       key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    if not snapshots:
        raise FileNotFoundError(f"No R1 {arm} JEPA snapshots to measure")
    if train is None:
        train = load_split(cfg["datasets"][DATASET], "train", stats, face_policy="neutral")
    hp = cfg["method"]
    rng = np.random.default_rng([seed, 11])
    indices = sorted(rng.choice(len(train), size=min(len(train), batches * batch_size * 4),
                                replace=False).tolist())
    data = frame_measure.measurement_batches(
        train, indices, batches=batches, batch_size=batch_size,
        crop=(int(hp["jepa"]["crop_min"]), int(hp["jepa"]["crop_max"])), seed=seed)
    data = [b.to(torch.device(device)) for b in data]
    models = {}
    for path in snapshots:
        model, _, _ = stages.load_jepa(path, torch.device(device))
        models[int(path.stem.rsplit("_", 1)[1])] = model.requires_grad_(True)
    result = frame_measure.audit(models, data, families, groups, bank=bank, seed=seed, eta=eta,
                                 direction_only=direction_only)
    result |= {"arm": arm, "snapshots": {p.name: sha256(p) for p in snapshots}}
    save(Path(root) / "r1" / "frame_affinity.json", result)
    return result


@torch.no_grad()
def r2_compatibility(cfg, stats, source, clips, *, hand, tolerance=1e-4):
    """§10.4 reuse condition: same native frames, rotation order, normalizer and cadence.

    ``source`` is a core ``v2.data.Source`` over the same train clips (``clips``: core clip
    records keyed ``phoenix/<name>``).  Compares the core rotations at the SignRAE frame indices
    with the R2 provider's reconstruction from SOKE-normalized poses.
    """
    train = load_split(cfg["datasets"][DATASET], "train", stats, face_policy="neutral")
    mean, std = (torch.from_numpy(x).float() for x in load_stats(stats))
    by_name = {str(item["name"]): i for i, item in enumerate(train.inputs)}
    rows, worst = [], 0.0
    for clip in clips:
        name = clip.key.split("/", 1)[1]
        if name not in by_name:
            rows.append({"clip": clip.key, "status": "missing in SignRAE split"})
            continue
        _, meta = train.raw_pose(by_name[name])
        if meta.get("is_resampled_by_crop"):
            rows.append({"clip": clip.key, "status": "resampled by the MaDiS crop (skipped)"})
            continue
        poses = torch.from_numpy(np.asarray(train.targets[by_name[name]], dtype=np.float32))
        rot = physical_rot6d(poses[None], mean, std, hand)[0]  # exactly what R2 is served
        core, available, _ = source.raw(clip)
        index = torch.as_tensor(np.asarray(meta["source_indices"], dtype=int))
        ok = available[index]
        diff = float((rot[ok] - core[index][ok]).abs().max()) if ok.any() else float("nan")
        worst = max(worst, diff) if np.isfinite(diff) else worst
        rows.append({"clip": clip.key, "status": "compared", "max_abs": diff,
                     "fps": [float(meta["effective_fps"]), float(clip.nominal_fps)]})
    compared = [r for r in rows if r["status"] == "compared"]
    cadence = all(abs(a - b) < 1e-6 for r in compared for a, b in [r["fps"]])
    return {"compatible": bool(compared) and worst <= tolerance and cadence,
            "max_abs_rot6d": worst, "tolerance": tolerance, "cadence_equal": cadence,
            "compared": len(compared), "rows": rows}


def execute(args, study_cfg, study_factory):
    """CLI entry: ``ssl --stage plan|r1|r1-audit|r2-compat|r2|report``."""
    root = Path(args.output) / "ssl_slp"
    root.mkdir(parents=True, exist_ok=True)
    seed = int(study_cfg["seed"])
    cfg = load_config(args.ssl_config)
    stats = Path(args.stats)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ssl = study_cfg.get("ssl_slp", {})
    if args.stage == "r2-compat":  # data audit only: needs the core study, not its lock
        study = study_factory()
        clips = study.data["train"][:int(ssl.get("compat_clips", 64))]
        result = r2_compatibility(cfg, stats, study.ssl_source, clips,
                                  hand=study.trainer.hand_mean.float())
        save(root / "r2" / "compatibility.json", result)
        return result
    plan_path = root / "plan.json"
    if args.stage == "plan" or not plan_path.exists():
        from .study import resolve

        save(plan_path, plan(args.output, seed, lambda n: resolve(n, study_cfg)))
    arms = read(plan_path)
    if args.stage == "plan":
        return arms
    if args.stage in ("r1", "r1-audit"):
        bank = r1_bank(root, cfg, stats, seed=seed, clips=ssl.get("bank_clips", 1024),
                       draws=ssl.get("bank_draws", 8))
        if args.stage == "r1":
            names = [args.arm] if args.arm else list(arms["r1"])
            updates = int(cfg["method"]["jepa"]["updates"])
            snaps = [max(1, int(f * updates)) for f in ssl.get("audit_fractions", (.05, .25, .5))]
            return {n: run_arm("r1", n, arms["r1"][n], root=root, cfg=cfg, seed=seed,
                               device=device, stats=stats, bank=bank,
                               snapshot_steps=snaps if n == "J-only" else ())["arm"]
                    for n in names}
        families = [*study_cfg["main_primitives"], "R"] if "main_primitives" in study_cfg \
            else ["J", "H", "C_h", "W", "T", "R"]
        groups = {n: w for n, w in arms["r1"].items() if w is not None}
        return frame_audit(root, cfg, stats, groups, seed=seed, families=families,
                           eta=float(study_cfg["affinity"]["virtual_sgd_lr"]),
                           direction_only=bool(study_cfg["affinity"].get("direction_only")),
                           batches=ssl.get("audit_batches", 8),
                           batch_size=ssl.get("audit_batch_size", 32), device=device, bank=bank)
    if args.stage == "report":
        track = args.track or "r1"
        reports = {n: read(root / track / n / "dev.json") for n in arms[track]
                   if (root / track / n / "dev.json").exists()}
        if "J-only" not in reports:
            raise FileNotFoundError(f"{track}: J-only dev report missing")
        result = compare(reports, seed=seed, draws=int(study_cfg["bootstrap_draws"]))
        result |= {"track": track, "status": arms["status"]}
        save(root / track / "report.json", result)
        return result
    core_hp = study_factory().trainer.hp
    compat = root / "r2" / "compatibility.json"
    if not compat.exists() or not read(compat)["compatible"]:
        raise SystemExit("R2 reuses the core EMA only after a passing r2-compat (07 §10.4)")
    names = [args.arm] if args.arm else list(arms["r2"])
    out = {}
    for n in names:
        teacher = core_teacher(args.output, seed, n, core_hp, path=args.teacher)
        out[n] = run_arm("r2", n, arms["r2"][n], root=root, cfg=cfg, seed=seed, device=device,
                         stats=stats, teacher=teacher)["arm"]
    return out
