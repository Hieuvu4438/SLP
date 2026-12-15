"""Unified CLI for Multi-Mask SignRAE (R0, R0N, R1, R2) & Multi-Fidelity Candidate Selection.

Subcommands:
    mask-audit  Phase 0 train-only motion bank calibration & 13-family mask simulator audit
    parity      Verify exact SOKE upstream DTW/Procrustes/FK parity (tol <= 1e-5)
    pretrain    Fit Sign-JEPA / Joint-Time JEPA or compact Gaussian autoencoder
    probe       Frozen teacher ridge physical probe + same-position rank & collapse check
    full-h      Shallow full-H oracle decoder on frozen teacher features
    train       Fit dataset-specific velocity flow matching generator
    predict     Generate text-to-sign poses (predicted/oracle length, true/shuffled caption)
    evaluate    Official-compatible SOKE evaluation (both PA body conventions + dynamics)
    select      Score candidates (E_geo/E_probe), guardrails, paired cluster bootstrap & promotion
    study       End-to-end 6 -> 4 -> 2 multi-fidelity runner (--until audit|A|B|C|D, --estimate)
    locked-test Strictly gated final test evaluation (requires final_lock.json)
    diagnose    Phase -1 forensic diagnostics (oracle codec, shuffle test, duration error)
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from ..architecture.autoencoder import LatentSpace
from ..data_and_masking.data import (
    ConcatSplit,
    load_split,
    load_stats,
    neutral_face_normalized,
    stats_hash,
    stratified_cohort,
)
from ..evaluation_and_selection.evaluate import (
    SMPLXJoints,
    evaluate_predictions,
    is_uniform_native_clip,
    score_back_translation_soke,
    shuffled_captions,
    verify_soke_parity,
)
from ..architecture.jepa import JointTimeJEPA, SignJEPA
from ..data_and_masking.masking import calibrate_motion_and_mask_bank, load_mask_bank, save_mask_bank
from ..architecture.method import Method
from ..evaluation_and_selection.probe import evaluate_ridge_probe, evaluate_ridge_probe_joint_time
from ..evaluation_and_selection.select import (
    GEO_WEIGHTS,
    e_geo,
    generation_guards,
    improvement_pct,
    paired_cluster_bootstrap,
    promote_candidates,
)
from ..architecture.stages import (
    calibrate,
    file_sha256,
    load_jepa,
    load_space,
    save_space,
    space_spec,
    train_autoencoder,
    train_full_h,
    train_jepa,
)
from .study import MultiFidelityStudy, estimate_study_budget
from ..data_and_masking.training import RunContext

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
STUDY_CONFIG = Path(__file__).resolve().parents[1] / "study.yaml"
SOKE_ROOT = Path("third_party/SOKE")
ASSETS = SOKE_ROOT / "deps"


def load_yaml(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_device(requested: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested


def seed_run(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def start_run(out: Path, seed: int, config: dict, *, exist_ok: bool = False) -> RunContext:
    out.mkdir(parents=True, exist_ok=exist_ok)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return RunContext(out, seed, logging.getLogger("multimask_signrae"))


def _resolve_datasets(config: dict, dataset_names: list[str] | None) -> list[str]:
    if dataset_names:
        for n in dataset_names:
            if n not in config["datasets"]:
                raise ValueError(f"Unknown dataset {n!r}; available: {sorted(config['datasets'])}")
        return list(dataset_names)
    return list(config["datasets"])


def cmd_mask_audit(args, config: dict, stats: Path) -> None:
    names = _resolve_datasets(config, args.datasets)
    face_policy = args.face_policy or config["method"].get("face_policy", "neutral")
    splits = [load_split(config["datasets"][n], "train", stats, face_policy=face_policy) for n in names]
    union = splits[0] if len(splits) == 1 else ConcatSplit(splits)
    idxs = stratified_cohort(union, args.clips, args.seed, "train_audit")
    bank, audit = calibrate_motion_and_mask_bank(
        union, idxs, patch=args.patch, seed=args.seed, draws=args.draws
    )
    args.out.mkdir(parents=True, exist_ok=True)
    save_mask_bank(bank, args.out / "mask_bank.json")
    (args.out / "mask_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


def cmd_parity(args, config: dict, stats: Path) -> None:
    smplx_dir = Path(os.environ.get("SLP_SMPLX_DIR", str(ASSETS / "smpl_models"))).expanduser()
    ds_names = list(config["datasets"]) if args.dataset == "all" else [args.dataset]
    reports = {}
    for name in ds_names:
        ds = config["datasets"][name]
        tr = load_split(ds, "train", stats, face_policy="full")
        dv = load_split(ds, "val", stats, face_policy="full")
        reports[name] = verify_soke_parity(
            args.soke_root, stats, smplx_dir, device=resolve_device(args.device),
            real_clips=[tr.targets[0], dv.targets[0]],
        )
    out_obj = reports[ds_names[0]] if len(ds_names) == 1 else reports
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(json.dumps(out_obj, indent=2))


def cmd_pretrain(args, config: dict, stats: Path) -> None:
    hp = copy.deepcopy(config["method"])
    if args.policy:
        hp["jepa"]["mask"]["policy"] = args.policy
    if args.face_policy:
        hp["face_policy"] = args.face_policy
        hp["jepa"]["mask"]["manual_only"] = (args.face_policy == "neutral")
    if args.encoder_kind:
        hp.setdefault("encoder", {})["kind"] = args.encoder_kind
    if args.target_mode:
        hp["jepa"]["mask"]["target_mode"] = args.target_mode
    if args.updates:
        if args.stage == "jepa":
            hp["jepa"]["updates"] = int(args.updates)
        else:
            hp["ae"]["updates"] = int(args.updates)
    if args.microbatch:
        hp[args.stage]["microbatch"] = int(args.microbatch)
    if args.batch_size:
        hp[args.stage]["batch_size"] = int(args.batch_size)
    if hp.get("encoder", {}).get("kind") == "joint_time" and not args.microbatch:
        hp["jepa"]["microbatch"] = min(int(hp["jepa"]["microbatch"]), 8)
        hp["ae"]["microbatch"] = min(int(hp["ae"]["microbatch"]), 8)

    device = torch.device(resolve_device(args.device))
    names = _resolve_datasets(config, args.datasets)
    face_policy = hp.get("face_policy", "neutral")
    train_splits = [load_split(config["datasets"][n], "train", stats, face_policy=face_policy) for n in names]
    val_splits = [load_split(config["datasets"][n], "val", stats, face_policy=face_policy) for n in names]
    train = train_splits[0] if len(train_splits) == 1 else ConcatSplit(train_splits)
    val = val_splits[0] if len(val_splits) == 1 else ConcatSplit(val_splits)
    val_limit = int(hp["val_limit"]) * len(names)
    bank = load_mask_bank(args.mask_bank) if args.mask_bank else None

    ctx = start_run(
        args.out, args.seed,
        {"method": hp, "seed": args.seed, "datasets": names, "stage": args.stage,
         "init_jepa": str(args.jepa) if args.jepa else None},
        exist_ok=bool(args.resume),
    )

    smplx_dir = Path(os.environ.get("SLP_SMPLX_DIR", str(ASSETS / "smpl_models"))).expanduser()
    hand_mean = None
    if hp.get("encoder", {}).get("kind") == "joint_time" or args.stage == "ae":
        if smplx_dir.exists():
            from slp.skeleton_fk import SkeletonFK
            hand_mean = SkeletonFK(smplx_dir, stats).hand_mean[:40].cpu().numpy()

    if args.stage == "jepa":
        mean, std = load_stats(stats)
        train_jepa(
            train, val, hp, device, hp["precision"], ctx, args.out / "jepa.pt",
            val_limit=val_limit, motion_bank=bank,
            resume_path=args.out / "jepa_resume.pt" if args.resume else None,
            stop_step=args.stop_step, planned_total=args.planned_total,
            stats_sha=stats_hash(stats), soke_stats=(mean, std), hand_mean=hand_mean,
        )
        return

    jepa, arch, jmeta = load_jepa(args.jepa, device)
    spec = space_spec(hp, arch, encoder_kind=jmeta.get("encoder_kind", "frame"))
    torch.manual_seed(args.seed)
    space = LatentSpace(**spec).to(device)
    mean, std = load_stats(stats)
    space.set_neutral_face(torch.from_numpy(neutral_face_normalized(mean, std)))
    if space.provider is not None:
        hm_t = torch.from_numpy(hand_mean) if hand_mean is not None else None
        space.provider.set_soke_assets(torch.from_numpy(mean), torch.from_numpy(std), hm_t)
    space.load_teacher(jepa)
    del jepa

    path = args.out / "ae.pt"
    extra = {
        "data": names,
        "init_jepa": str(args.jepa.resolve()),
        "teacher_sha256": file_sha256(args.jepa),
        "mask_policy": jmeta.get("mask_policy"),
        "policy_sha256": jmeta.get("policy_sha256"),
        "stats_sha256": stats_hash(stats),
    }
    train_autoencoder(
        space, spec, train, val, hp, device, hp["precision"], ctx, path,
        val_limit=val_limit, extra_meta=extra,
    )
    space.eval().requires_grad_(False)
    info = calibrate(space, train, hp, device)
    save_space(space, spec, path, {"calibration": info, **extra})


def cmd_probe(args, config: dict, stats: Path) -> None:
    device = torch.device(resolve_device(args.device))
    jepa, arch, jmeta = load_jepa(args.jepa, device)
    face_policy = jmeta.get("face_policy", "neutral")
    ds = config["datasets"][args.dataset]
    train = load_split(ds, "train", stats, face_policy=face_policy)
    dev = load_split(ds, "val", stats, face_policy=face_policy)
    tr_ids = stratified_cohort(train, args.train_clips, args.seed, "train_probe")
    dv_ids = stratified_cohort(dev, args.dev_clips, args.seed, "dev_screen")
    mean, std = load_stats(stats)
    nf = torch.from_numpy(neutral_face_normalized(mean, std)) if face_policy == "neutral" else None
    smplx_dir = Path(os.environ.get("SLP_SMPLX_DIR", str(ASSETS / "smpl_models"))).expanduser()
    if isinstance(jepa, SignJEPA):
        report = evaluate_ridge_probe(
            jepa.teacher, int(arch["feature_layers"]), train, dev, tr_ids, dv_ids,
            stats, smplx_dir, device, ridge_lambda=args.ridge_lambda, neutral_face=nf,
        )
    elif isinstance(jepa, JointTimeJEPA):
        report = evaluate_ridge_probe_joint_time(
            jepa.teacher, jepa.standardizer, train, dev, tr_ids, dv_ids,
            stats, smplx_dir, device, ridge_lambda=args.ridge_lambda,
        )
    else:
        raise ValueError(f"Unsupported JEPA checkpoint type {type(jepa).__name__}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "clips"}, indent=2))


def cmd_full_h(args, config: dict, stats: Path) -> None:
    device = torch.device(resolve_device(args.device))
    hp = copy.deepcopy(config["method"])
    jepa, arch, jmeta = load_jepa(args.jepa, device)
    face_policy = jmeta.get("face_policy", "neutral")
    hp["face_policy"] = face_policy
    ds = config["datasets"][args.dataset]
    train = load_split(ds, "train", stats, face_policy=face_policy)
    dev = load_split(ds, "val", stats, face_policy=face_policy)
    spec = space_spec(hp, arch, encoder_kind=jmeta.get("encoder_kind", "frame"))
    space = LatentSpace(**spec).to(device)
    mean, std = load_stats(stats)
    space.set_neutral_face(torch.from_numpy(neutral_face_normalized(mean, std)))
    if space.provider is not None:
        smplx_dir = Path(os.environ.get("SLP_SMPLX_DIR", str(ASSETS / "smpl_models"))).expanduser()
        hm_t = None
        if smplx_dir.exists():
            from slp.skeleton_fk import SkeletonFK
            hm_t = SkeletonFK(smplx_dir, stats).hand_mean[:40].cpu()
        space.provider.set_soke_assets(torch.from_numpy(mean), torch.from_numpy(std), hm_t)
    space.load_teacher(jepa)
    ctx = start_run(args.out, args.seed, {"stage": "full_h", "jepa": str(args.jepa), "updates": args.updates})
    dv_ids = stratified_cohort(dev, args.dev_clips, args.seed, "dev_screen")
    _, info = train_full_h(
        space, train, dev, hp, device, hp["precision"], ctx, args.out / "full_h.pt",
        updates=args.updates, val_indices=dv_ids,
    )
    print(json.dumps(info, indent=2))


def cmd_train(args, config: dict, stats: Path) -> None:
    recipe = config["runs"][args.recipe]
    dataset = recipe["dataset"]
    hp = copy.deepcopy(config["method"])
    hp["device"] = args.device
    hp["init_ae"] = str(args.ae.resolve())
    hp["init_flow"] = str(args.flow.resolve()) if args.flow else None
    hp["latent"]["recalibrate"] = args.recipe != "csl_stage2"
    hp["flow"].update({k: recipe[k] for k in ("updates", "lr", "warmup_updates") if k in recipe})
    if args.updates:
        hp["flow"]["updates"] = int(args.updates)
    hp["sampler"]["temperature"] = recipe.get("temperature", 1.0)
    if args.face_policy:
        hp["face_policy"] = args.face_policy

    face_policy = hp.get("face_policy", "neutral")
    data = config["datasets"][dataset]
    train_split = load_split(data, "train", stats, face_policy=face_policy)
    dev_split = load_split(data, "val", stats, face_policy=face_policy)
    cfg = {"method": hp, "data": {"name": dataset, **data}, "recipe": args.recipe, "seed": args.seed}
    ctx = start_run(args.out, args.seed, cfg)
    Method(cfg, ctx).fit(train_split, dev_split)


def cmd_predict(args, config: dict, stats: Path) -> None:
    cfg = load_yaml(args.run / "config.yaml")
    cfg["method"]["device"] = args.device
    face_policy = cfg["method"].get("face_policy", "neutral")
    oracle_lengths = None
    noise_names = None

    if args.input:
        with args.input.open(encoding="utf-8") as handle:
            inputs = [json.loads(line) for line in handle if line.strip()]
    else:
        dataset = config["datasets"][cfg["data"]["name"]]
        split = load_split(dataset, args.split, stats, face_policy=face_policy)
        inputs = split.inputs
        if args.oracle_length or args.shuffle_captions:
            oracle_lengths = [len(split.targets[i]) for i in range(len(split))]
        if args.shuffle_captions:
            assert oracle_lengths is not None
            noise_names = [str(it["name"]) for it in inputs]
            inputs, frac = shuffled_captions(inputs, oracle_lengths, seed=int(cfg["seed"]))
            logging.getLogger("multimask_signrae").info("Shuffled caption fraction=%.3f", frac)

    ctx = RunContext(args.out.parent, int(cfg["seed"]), logging.getLogger("multimask_signrae"))
    model = Method(cfg, ctx)
    model.load_checkpoint(args.run / "checkpoints" / "model.pt")
    poses = model.predict(
        inputs,
        oracle_lengths=oracle_lengths if args.oracle_length else None,
        noise_names=noise_names,
        steps=args.steps,
        solver=args.solver,
        cfg_scale=args.cfg_scale,
    )
    keys = [str(item.get("name", i)).replace("/", "__") for i, item in enumerate(inputs)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **dict(zip(keys, poses, strict=True)))


def cmd_evaluate(args, config: dict, stats: Path) -> None:
    # Official reference keeps original GT face; neutral-reference & MaDiS tracks reported alongside.
    ds_cfg = dict(config["datasets"][args.dataset])
    if getattr(args, "no_h2s_duration_filter", False):
        ds_cfg["max_duration"] = None
    elif getattr(args, "soke_strict_h2s", False):
        ds_cfg["max_duration"] = 30.0
    split = load_split(ds_cfg, args.split, stats, face_policy="full")
    corpus = split.name
    keys_plain = [item["name"].replace("/", "__") for item in split.inputs]
    keys_prefixed = [(corpus + "/" + item["name"]).replace("/", "__") for item in split.inputs]
    with np.load(args.predictions, allow_pickle=False) as pack:
        files = set(pack.files)
        if len(keys_plain) == len(set(keys_plain)) and files == set(keys_plain):
            predictions = [pack[key] for key in keys_plain]
        elif len(keys_prefixed) == len(set(keys_prefixed)) and files == set(keys_prefixed):
            predictions = [pack[key] for key in keys_prefixed]
        else:
            raise ValueError("Prediction IDs must exactly match the selected split")
    targets = [split.targets[i] for i in range(len(split))]
    fmetas = [split.frame_metadata(i) for i in range(len(split))]
    fps_list = [float(fm["effective_fps"]) for fm in fmetas]
    uniform_list = [is_uniform_native_clip(fm) for fm in fmetas]
    eval_keys = [f"{item.get('src', corpus)}/{item['name']}" for item in split.inputs]
    smplx_dir = os.environ.get("SLP_SMPLX_DIR", str(ASSETS / "smpl_models"))
    fk = SMPLXJoints(smplx_dir, stats, resolve_device(args.device))

    madis_metrics = None
    if corpus == "how2sign":
        madis_split = load_split(ds_cfg, args.split, stats, face_policy="full", subsample_rule="madis")
        madis_targets = [madis_split.targets[i] for i in range(len(madis_split))]
        madis_metrics = evaluate_predictions(
            predictions, madis_targets, fk, keys=eval_keys,
            fps_list=fps_list, is_uniform_list=uniform_list,
            expect_neutral_face=bool(args.expect_neutral_face),
            include_neutral_reference_track=False, corpus=corpus,
        )["metrics"]

    report = evaluate_predictions(
        predictions, targets, fk, keys=eval_keys,
        fps_list=fps_list, is_uniform_list=uniform_list,
        expect_neutral_face=bool(args.expect_neutral_face),
        include_neutral_reference_track=True, corpus=corpus,
        madis_reference_metrics=madis_metrics,
    )
    report["protocol"] = {
        "dataset": args.dataset,
        "corpus": corpus,
        "split": args.split,
        "clips": len(split),
        "soke_strict_h2s_dur_lt_30": bool(ds_cfg.get("max_duration") == 30.0) if corpus == "how2sign" else None,
        "reference_face_policy": "full_gt",
        "prediction_neutral_face_checked": bool(args.expect_neutral_face),
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_clip"}, indent=2))


def cmd_score_bt(args, config: dict, stats: Path) -> None:
    ds_cfg = dict(config["datasets"][args.dataset])
    split = load_split(ds_cfg, args.split, stats, face_policy="full")
    corpus = split.name
    payload = json.loads(args.hypotheses.read_text(encoding="utf-8"))
    by_id = payload["hypotheses"] if isinstance(payload, dict) and "hypotheses" in payload else payload
    keys_plain = [item["name"].replace("/", "__") for item in split.inputs]
    keys_prefixed = [(corpus + "/" + item["name"]).replace("/", "__") for item in split.inputs]
    if set(by_id) == set(keys_prefixed):
        hyps = [str(by_id[k]) for k in keys_prefixed]
    elif set(by_id) == set(keys_plain):
        hyps = [str(by_id[k]) for k in keys_plain]
    else:
        raise ValueError("Hypothesis IDs must exactly cover every clip in the selected split")
    refs = [str(item["text"]) for item in split.inputs]
    res = score_back_translation_soke(hyps, refs, args.soke_root, corpus=corpus, level=args.level)
    res["split"] = args.split
    res["dataset"] = args.dataset
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


def cmd_select(args, _config: dict, _stats: Path) -> None:
    loaded = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in args.eval_jsons}
    if args.reference not in loaded:
        raise ValueError(f"Reference {args.reference!r} not in {sorted(loaded)}")
    ref = loaded[args.reference]
    rows = {}
    for name, res in loaded.items():
        score = e_geo(res["metrics"], ref["metrics"])
        boot = paired_cluster_bootstrap(res["per_clip"], ref["per_clip"], GEO_WEIGHTS, seed=args.seed)
        issues = generation_guards(res, ref, res.get("shuffle_diag"))
        rows[name] = {
            "score": score,
            "improvement_pct": improvement_pct(score),
            "paired_ci95": boot["ci95"],
            "issues": issues,
        }
    promoted = promote_candidates(rows, keep=args.keep, protected=args.protected, rescue=True)
    out = {"reference": args.reference, "promoted": promoted, "candidates": rows}
    print(json.dumps(out, indent=2))


def cmd_study(args, config: dict, stats: Path) -> None:
    study_cfg = load_yaml(args.study_config or STUDY_CONFIG)
    if args.estimate:
        print(json.dumps(estimate_study_budget(study_cfg), indent=2))
        return
    if args.out is None:
        raise ValueError("study requires --out unless --estimate is specified")
    smplx_dir = Path(os.environ.get("SLP_SMPLX_DIR", str(ASSETS / "smpl_models"))).expanduser()
    runner = MultiFidelityStudy(
        config, study_cfg, args.out, stats_dir=stats, smplx_dir=smplx_dir,
        soke_root=args.soke_root, device=args.device,
    )
    res = runner.execute(until=args.until)
    print(json.dumps(res, indent=2, default=str))


def cmd_locked_test(args, config: dict, stats: Path) -> None:
    if args.study_config is not None:
        study_cfg = load_yaml(args.study_config)
    else:
        lock_cfg = args.study_dir / "shared" / "study_config_lock.json"
        if lock_cfg.is_file():
            study_cfg = json.loads(lock_cfg.read_text(encoding="utf-8"))["study"]
        else:
            study_cfg = load_yaml(STUDY_CONFIG)
    smplx_dir = Path(os.environ.get("SLP_SMPLX_DIR", str(ASSETS / "smpl_models"))).expanduser()
    runner = MultiFidelityStudy(
        config, study_cfg, args.study_dir, stats_dir=stats, smplx_dir=smplx_dir,
        soke_root=args.soke_root, device=args.device,
    )
    res = runner.run_locked_test(args.candidate, args.seed)
    print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=2))


def cmd_diagnose(args, config: dict, stats: Path) -> None:
    """Phase -1 forensic diagnostics on an existing trained run (F1 oracle, F2 shuffle, F3 duration)."""
    device = torch.device(resolve_device(args.device))
    cfg = load_yaml(args.run / "config.yaml")
    cfg["method"]["device"] = str(device)
    face_policy = cfg["method"].get("face_policy", "neutral")
    ds_name = cfg["data"]["name"]
    dev = load_split(config["datasets"][ds_name], "val", stats, face_policy=face_policy)
    dev_official = load_split(config["datasets"][ds_name], "val", stats, face_policy="full")
    dev_ids = stratified_cohort(dev, args.dev_clips, int(cfg["seed"]), "dev_screen")
    items = [dev_official.inputs[i] for i in dev_ids]
    in_poses = [np.asarray(dev.targets[i], dtype=np.float32) for i in dev_ids]
    refs = [np.asarray(dev_official.targets[i], dtype=np.float32) for i in dev_ids]
    fps_list = [float(dev_official.frame_metadata(i)["effective_fps"]) for i in dev_ids]
    keys = [f"{it.get('src', ds_name)}/{it['name']}" for it in items]
    oracle_lens = [len(r) for r in refs]
    smplx_dir = os.environ.get("SLP_SMPLX_DIR", str(ASSETS / "smpl_models"))
    fk = SMPLXJoints(smplx_dir, stats, str(device))

    report: dict = {"run": str(args.run), "clips": len(dev_ids)}
    ae_ckpt = args.run / "checkpoints" / "ae.pt"
    if ae_ckpt.is_file():
        space, _, _ = load_space(ae_ckpt, device)
        o_preds = []
        for r in in_poses:
            t = torch.from_numpy(r).unsqueeze(0).to(device)
            L = torch.tensor([len(r)], device=device, dtype=torch.long)
            with torch.no_grad():
                mean, _ = space.posterior(t, L)
                o_preds.append(space.decode(mean, L)[0].cpu().numpy())
        report["F1_oracle_codec"] = evaluate_predictions(
            o_preds, refs, fk, keys=keys, fps_list=fps_list,
            expect_neutral_face=(face_policy == "neutral"),
        )["metrics"]

    flow_ckpt = args.run / "checkpoints" / "model.pt"
    if flow_ckpt.is_file():
        model = Method(cfg, RunContext(args.run, int(cfg["seed"]), logging.getLogger("multimask_signrae")))
        model.load_checkpoint(flow_ckpt)
        pred_t = model.predict(items)
        oracle_t = model.predict(items, oracle_lengths=oracle_lens)
        shuf_items, changed = shuffled_captions(items, oracle_lens, seed=int(cfg["seed"]))
        shuf_t = model.predict(
            shuf_items, oracle_lengths=oracle_lens, noise_names=[str(it["name"]) for it in items]
        )
        ev_pred = evaluate_predictions(pred_t, refs, fk, keys=keys, fps_list=fps_list)
        ev_ora = evaluate_predictions(oracle_t, refs, fk, keys=keys, fps_list=fps_list)
        ev_shuf = evaluate_predictions(shuf_t, refs, fk, keys=keys, fps_list=fps_list)
        boot = paired_cluster_bootstrap(ev_shuf["per_clip"], ev_ora["per_clip"], GEO_WEIGHTS, seed=int(cfg["seed"]))
        report["F2_true_vs_shuffled"] = {
            "changed_fraction": changed,
            "true_oracle": ev_ora["metrics"],
            "shuffled_oracle": ev_shuf["metrics"],
            "paired_bootstrap_shuf_minus_true": boot,
        }
        report["F3_predicted_vs_oracle_duration"] = {
            "predicted_length": ev_pred["metrics"],
            "oracle_length": ev_ora["metrics"],
        }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main(argv: list[str] | None = None) -> None:
    config = load_yaml(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("mask-audit", help="Phase 0 train-only mask calibration & simulator audit")
    p_audit.add_argument("--datasets", nargs="+", default=None)
    p_audit.add_argument("--clips", type=int, default=1024)
    p_audit.add_argument("--draws", type=int, default=8)
    p_audit.add_argument("--patch", type=int, default=1)
    p_audit.add_argument("--face-policy", choices=("full", "neutral"), default="neutral")
    p_audit.add_argument("--out", type=Path, required=True)
    p_audit.set_defaults(action=cmd_mask_audit)

    p_par = sub.add_parser("parity", help="Verify exact upstream SOKE DTW/Procrustes/FK parity")
    p_par.add_argument("--soke-root", type=Path, default=SOKE_ROOT)
    p_par.add_argument("--dataset", choices=("all", *config["datasets"]), default="all")
    p_par.add_argument("--out", type=Path, default=None)
    p_par.set_defaults(action=cmd_parity)

    p_pre = sub.add_parser("pretrain", help="Pretrain Sign-JEPA / JointTime-JEPA or compact AE")
    p_pre.add_argument("stage", choices=("jepa", "ae"))
    p_pre.add_argument("--jepa", type=Path, default=None)
    p_pre.add_argument("--datasets", nargs="+", default=None)
    p_pre.add_argument("--policy", type=str, default=None)
    p_pre.add_argument("--face-policy", choices=("full", "neutral"), default=None)
    p_pre.add_argument("--encoder-kind", choices=("frame", "joint_time"), default=None)
    p_pre.add_argument("--target-mode", choices=("all_frames", "hidden_frames", "hidden_frames_aux"), default=None)
    p_pre.add_argument("--mask-bank", type=Path, default=None)
    p_pre.add_argument("--updates", type=int, default=None)
    p_pre.add_argument("--batch-size", type=int, default=None)
    p_pre.add_argument("--microbatch", type=int, default=None)
    p_pre.add_argument("--stop-step", type=int, default=None)
    p_pre.add_argument("--planned-total", type=int, default=None)
    p_pre.add_argument("--resume", action="store_true")
    p_pre.add_argument("--out", type=Path, required=True)
    p_pre.set_defaults(action=cmd_pretrain)

    p_prb = sub.add_parser("probe", help="Frozen teacher ridge physical probe & collapse check")
    p_prb.add_argument("--jepa", type=Path, required=True)
    p_prb.add_argument("--dataset", choices=tuple(config["datasets"]), default="phoenix_smplx")
    p_prb.add_argument("--train-clips", type=int, default=1024)
    p_prb.add_argument("--dev-clips", type=int, default=128)
    p_prb.add_argument("--ridge-lambda", type=float, default=1e-3)
    p_prb.add_argument("--out", type=Path, default=None)
    p_prb.set_defaults(action=cmd_probe)

    p_fh = sub.add_parser("full-h", help="Shallow full-H oracle decoder on frozen teacher")
    p_fh.add_argument("--jepa", type=Path, required=True)
    p_fh.add_argument("--dataset", choices=tuple(config["datasets"]), default="phoenix_smplx")
    p_fh.add_argument("--updates", type=int, default=1000)
    p_fh.add_argument("--dev-clips", type=int, default=128)
    p_fh.add_argument("--out", type=Path, required=True)
    p_fh.set_defaults(action=cmd_full_h)

    p_tr = sub.add_parser("train", help="Train dataset-specific velocity flow")
    p_tr.add_argument("recipe", choices=tuple(config["runs"]))
    p_tr.add_argument("--ae", type=Path, required=True)
    p_tr.add_argument("--flow", type=Path, default=None)
    p_tr.add_argument("--updates", type=int, default=None)
    p_tr.add_argument("--face-policy", choices=("full", "neutral"), default=None)
    p_tr.add_argument("--out", type=Path, required=True)
    p_tr.set_defaults(action=cmd_train)

    p_pred = sub.add_parser("predict", help="Generate text-to-sign poses")
    p_pred.add_argument("--run", type=Path, required=True)
    src = p_pred.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path)
    src.add_argument("--split", choices=("val", "test"))
    p_pred.add_argument("--oracle-length", action="store_true")
    p_pred.add_argument("--shuffle-captions", action="store_true")
    p_pred.add_argument("--steps", type=int, default=None)
    p_pred.add_argument("--solver", choices=("euler", "heun"), default=None)
    p_pred.add_argument("--cfg-scale", type=float, default=None)
    p_pred.add_argument("--out", type=Path, required=True)
    p_pred.set_defaults(action=cmd_predict)

    p_ev = sub.add_parser("evaluate", help="Official-compatible SOKE/MaDiS/SignNMFlow/SEEL evaluation")
    p_ev.add_argument("dataset", choices=tuple(config["datasets"]))
    p_ev.add_argument("--predictions", type=Path, required=True)
    p_ev.add_argument("--split", choices=("val", "test"), default="val")
    p_ev.add_argument("--expect-neutral-face", action="store_true")
    p_ev.add_argument("--soke-strict-h2s", action="store_true",
                      help="Enforce upstream SOKE How2Sign DURATION < 30s filter (default via config)")
    p_ev.add_argument("--no-h2s-duration-filter", action="store_true",
                      help="Disable How2Sign <30s filter (legacy 2316-clip compatibility)")
    p_ev.add_argument("--out", type=Path, default=None)
    p_ev.set_defaults(action=cmd_evaluate)

    p_bt = sub.add_parser("score-bt", help="Score pose-to-text hypotheses with SOKE raw_corpus_bleu")
    p_bt.add_argument("dataset", choices=tuple(config["datasets"]))
    p_bt.add_argument("--hypotheses", type=Path, required=True)
    p_bt.add_argument("--split", choices=("val", "test"), default="val")
    p_bt.add_argument("--level", choices=("word", "char"), default=None)
    p_bt.add_argument("--soke-root", type=Path, default=SOKE_ROOT)
    p_bt.add_argument("--out", type=Path, default=None)
    p_bt.set_defaults(action=cmd_score_bt)

    p_sel = sub.add_parser("select", help="Score candidates, guardrails & promotion")
    p_sel.add_argument("eval_jsons", nargs="+", type=Path)
    p_sel.add_argument("--reference", default="J-only")
    p_sel.add_argument("--keep", type=int, default=2)
    p_sel.add_argument("--protected", nargs="*", default=["J-only", "C0"])
    p_sel.set_defaults(action=cmd_select)

    p_st = sub.add_parser("study", help="Run 6 -> 4 -> 2 multi-fidelity candidate search")
    p_st.add_argument("--study-config", type=Path, default=None)
    p_st.add_argument("--until", choices=("audit", "A", "B", "C", "D"), default="A")
    p_st.add_argument("--out", type=Path, default=None)
    p_st.add_argument("--soke-root", type=Path, default=SOKE_ROOT)
    p_st.add_argument("--estimate", action="store_true")
    p_st.set_defaults(action=cmd_study)

    p_lt = sub.add_parser("locked-test", help="Gated final test evaluation (requires final_lock.json)")
    p_lt.add_argument("--study-dir", type=Path, required=True)
    p_lt.add_argument("--candidate", required=True)
    p_lt.add_argument("--seed", type=int, required=True)
    p_lt.add_argument("--study-config", type=Path, default=None)
    p_lt.add_argument("--soke-root", type=Path, default=SOKE_ROOT)
    p_lt.set_defaults(action=cmd_locked_test)

    p_dg = sub.add_parser("diagnose", help="Phase -1 forensic diagnostics (F1/F2/F3)")
    p_dg.add_argument("--run", type=Path, required=True)
    p_dg.add_argument("--dev-clips", type=int, default=128)
    p_dg.add_argument("--out", type=Path, default=None)
    p_dg.set_defaults(action=cmd_diagnose)

    for p in (p_audit, p_par, p_pre, p_prb, p_fh, p_tr, p_pred, p_ev, p_sel, p_st, p_lt, p_dg):
        p.add_argument("--device", default="auto")
    for p in (p_audit, p_pre, p_prb, p_fh, p_tr, p_sel):
        p.add_argument("--seed", type=int, default=17)

    args = parser.parse_args(argv)
    if args.command == "pretrain" and args.stage == "ae" and args.jepa is None:
        parser.error("pretrain ae requires --jepa")
    if args.command == "train" and (args.recipe == "csl_stage2") != bool(args.flow):
        parser.error("--flow is required for csl_stage2 and used only there")
    if args.command == "predict" and args.out.suffix != ".npz":
        parser.error("predict --out must end with .npz")

    if resolve_device(args.device) == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed_run(getattr(args, "seed", 17))
    stats = Path(os.environ.get("SLP_SOKE_STATS", str(ASSETS / "stats"))).expanduser()
    args.action(args, config, stats)
