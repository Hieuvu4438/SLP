"""Representation stages (Sign-JEPA / Joint-Time JEPA, Full-H Oracle, Compact AE) & v2 checkpoints.

Checkpoint v2 contract (04_SSL_SLP_MultiMask_Integration.md §7.4):
- Embeds encoder_kind, encoder_arch, feature_dim, feature_layers, face_policy,
  mask_policy, policy_sha256, stats_sha256, manifest_sha256, step, planned_total, seed.
- Backwards-compatible reader for legacy v1 SignRAE checkpoints (for R0 warm-start/comparison).
- Fail closed on incompatible spec or stats hash; never silently allows strict=False mismatches.
- Exact resumable JEPA training across multi-fidelity rungs (8k -> 20k -> 40k -> 60k/80k)
  without restarting LR or EMA schedules.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from slp import geometry as so3

from .autoencoder import FullHDecoder, LatentSpace, autoencoder_losses, full_h_losses
from ..data_and_masking.data import (
    MANUAL_DIM,
    N_MANUAL_GROUPS,
    Batch,
    PoseDataset,
    canonical_hash,
    neutral_face_normalized,
    subset_indices,
)
from .jepa import (
    ARCH_KEYS,
    JOINT_TIME_ARCH_KEYS,
    LEGACY_ARCH_KEYS,
    JointTimeJEPA,
    SignJEPA,
    default_manual_graph_distances,
    teacher_momentum,
)
from ..data_and_masking.masking import MaskPolicy
from ..data_and_masking.training import (
    RunContext,
    capture_rng_state,
    evaluate_loader,
    make_loader,
    make_optimizer,
    restore_rng_state,
    train_stage,
)

JEPA_VERSION = 2
AE_VERSION = 2


def atomic_save(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(obj, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- Sign-JEPA / R2 JEPA
def jepa_arch(cfg: dict, *, encoder_kind: str = "frame", face_policy: str = "neutral") -> dict:
    if encoder_kind == "joint_time":
        jt = cfg.get("joint_time", {})
        return {
            "patch": int(jt.get("patch", 2)),
            "width": int(jt.get("width", 192)),
            "heads": int(jt.get("heads", 6)),
            "local_blocks": int(jt.get("local_blocks", 2)),
            "global_blocks": int(jt.get("global_blocks", 4)),
            "local_window": int(jt.get("local_window", 8)),
            "relative_limit": int(jt.get("relative_limit", 64)),
            "mlp_ratio": float(jt.get("mlp_ratio", 4.0)),
            "dropout": float(jt.get("dropout", 0.0)),
            "pred_width": int(jt.get("pred_width", 192)),
            "pred_depth": int(jt.get("pred_depth", 4)),
            "pred_heads": int(jt.get("pred_heads", 6)),
        }
    mask_cfg = cfg.get("mask", {})
    manual_only = bool(mask_cfg.get("manual_only", face_policy == "neutral"))
    if face_policy == "full":
        manual_only = False
    return {
        "width": int(cfg["width"]),
        "depth": int(cfg["depth"]),
        "heads": int(cfg["heads"]),
        "pred_width": int(cfg["pred_width"]),
        "pred_depth": int(cfg["pred_depth"]),
        "pred_heads": int(cfg["pred_heads"]),
        "mlp_ratio": float(cfg["mlp_ratio"]),
        "input_velocity": bool(cfg["input_velocity"]),
        "feature_layers": int(cfg["feature_layers"]),
        "manual_only": manual_only,
        "target_mode": str(mask_cfg.get("target_mode", "all_frames")),
        "visible_aux_weight": float(mask_cfg.get("visible_aux_weight", 0.1)),
    }


def build_mask_policy(hp: dict, *, bank: dict | None = None,
                      encoder_kind: str = "frame") -> MaskPolicy:
    jepa_cfg = hp["jepa"]
    mask_cfg = jepa_cfg["mask"]
    face_policy = hp.get("face_policy", "neutral")
    policy_name = str(mask_cfg.get("policy", "legacy"))
    manual_only = bool(mask_cfg.get("manual_only", face_policy == "neutral"))
    if face_policy == "full" or policy_name == "R0_TRAJ":
        manual_only = False
    patch = int(jepa_cfg.get("joint_time", {}).get("patch", 2)) if encoder_kind == "joint_time" else 1
    return MaskPolicy(
        policy_name=policy_name,
        custom_weights=mask_cfg.get("custom_weights"),
        manual_only=manual_only,
        patch=patch,
        part_matched_random=bool(mask_cfg.get("part_matched_random", False)),
        legacy_ratio=float(mask_cfg.get("ratio", 0.3)),
        legacy_unit_probs=mask_cfg.get("unit_probs"),
        bank=bank,
    )


def save_jepa(model: SignJEPA | JointTimeJEPA, arch: dict, path: Path, *,
              encoder_kind: str = "frame", meta: dict[str, Any] | None = None) -> None:
    payload = {
        "version": JEPA_VERSION,
        "encoder_kind": encoder_kind,
        "arch": arch,
        "model": model.state_dict(),
        "meta": meta or {},
    }
    atomic_save(payload, path)


def load_jepa(path: str | Path, device: torch.device
              ) -> tuple[SignJEPA | JointTimeJEPA, dict, dict[str, Any]]:
    """Load JEPA v2 or legacy SignRAE v1 checkpoint strictly."""
    ckpt = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    version = ckpt.get("version")
    if version == 1:
        # Backwards compatibility with original SignRAE v1 checkpoint.
        arch = {k: ckpt["arch"][k] for k in LEGACY_ARCH_KEYS}
        arch.update({"manual_only": False, "target_mode": "all_frames", "visible_aux_weight": 0.1})
        model = SignJEPA(**arch)
        model.load_state_dict(ckpt["model"], strict=True)
        meta = {"encoder_kind": "frame", "face_policy": "full", "version": 1}
        return model.to(device).eval(), arch, meta
    if version != JEPA_VERSION:
        raise ValueError(f"{path}: unsupported JEPA checkpoint version {version!r}")

    kind = ckpt.get("encoder_kind", "frame")
    arch = dict(ckpt["arch"])
    if kind == "frame":
        model: SignJEPA | JointTimeJEPA = SignJEPA(**arch)
    elif kind == "joint_time":
        model = JointTimeJEPA(distances=default_manual_graph_distances(), **arch)
    else:
        raise ValueError(f"{path}: unsupported encoder_kind {kind!r}")
    model.load_state_dict(ckpt["model"], strict=True)
    meta = dict(ckpt.get("meta", {}))
    meta["encoder_kind"] = kind
    meta["version"] = version
    return model.to(device).eval(), arch, meta


def _poses_to_rot6d_norm(poses: Tensor, soke_mean: Tensor, soke_std: Tensor,
                         hand_mean: Tensor, standardizer) -> Tensor:
    with torch.autocast(poses.device.type, enabled=False):
        raw = poses.float() * soke_std + soke_mean
        aa = raw[..., :MANUAL_DIM].reshape(raw.shape[0], raw.shape[1], N_MANUAL_GROUPS, 3)
        aa = aa + hand_mean.view(1, 1, N_MANUAL_GROUPS, 3)
        rot6d = so3.matrix_to_6d(so3.aa_to_matrix(aa))
        return standardizer(rot6d)


def train_jepa(
    train,
    val,
    hp: dict,
    device: torch.device,
    precision: str,
    ctx: RunContext,
    out_path: Path,
    *,
    train_limit: int | None = None,
    val_limit: int | None = None,
    train_indices: list[int] | None = None,
    val_indices: list[int] | None = None,
    motion_bank: dict | None = None,
    resume_path: Path | None = None,
    stop_step: int | None = None,
    planned_total: int | None = None,
    snapshot_steps: set[int] | None = None,
    snapshot_dir: Path | None = None,
    stats_sha: str | None = None,
    manifest_sha: str | None = None,
    soke_stats: tuple[np.ndarray, np.ndarray] | None = None,
    hand_mean: np.ndarray | None = None,
    dev_policy: MaskPolicy | None = None,
) -> tuple[SignJEPA | JointTimeJEPA, dict, dict[str, Any]]:
    """Train or resume Sign-JEPA (R0/R0N/R1) or JointTimeJEPA (R2) on full planned horizon."""
    cfg = hp["jepa"]
    encoder_kind = str(hp.get("encoder", {}).get("kind", "frame"))
    face_policy = str(hp.get("face_policy", "neutral"))
    arch = jepa_arch(cfg, encoder_kind=encoder_kind, face_policy=face_policy)
    policy = build_mask_policy(hp, bank=motion_bank, encoder_kind=encoder_kind)
    val_policy = dev_policy or policy

    if encoder_kind == "frame":
        model: SignJEPA | JointTimeJEPA = SignJEPA(**arch).to(device)
        params = [*model.online.parameters(), *model.predictor.parameters(), model.mask_value]
    elif encoder_kind == "joint_time":
        model = JointTimeJEPA(distances=default_manual_graph_distances(), **arch).to(device)
        params = [*model.online.parameters(), *model.predictor.parameters()]
    else:
        raise ValueError(f"Unsupported encoder kind {encoder_kind!r}")

    optimizer = make_optimizer(params, cfg)
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    planned = int(planned_total if planned_total is not None else cfg["updates"])
    target_stop = int(stop_step if stop_step is not None else planned)

    start_step = 0
    elapsed_s = 0.0
    valid_frames_acc = 0
    target_slots_acc = 0

    if resume_path is not None and Path(resume_path).is_file():
        rstate = torch.load(resume_path, map_location="cpu", weights_only=False)
        if rstate.get("policy_sha256") != policy.sha256 or rstate.get("arch") != arch:
            raise ValueError(f"Resume checkpoint {resume_path} mismatches arch or mask policy")
        model.load_state_dict(rstate["model"], strict=True)
        optimizer.load_state_dict(rstate["optimizer"])
        start_step = int(rstate["step"])
        elapsed_s = float(rstate.get("elapsed_s", 0.0))
        valid_frames_acc = int(rstate.get("valid_frames", 0))
        target_slots_acc = int(rstate.get("target_slots", 0))
        restore_rng_state(rstate.get("rng"), device)
        ctx.logger.info("Resumed JEPA from %s at step %d -> %d (horizon %d)",
                        resume_path, start_step, target_stop, planned)

    # Fit R2 rot6d standardizer on train clips if starting fresh.
    soke_m_t = soke_s_t = hand_m_t = None
    if encoder_kind == "joint_time":
        if soke_stats is None:
            raise ValueError("JointTimeJEPA requires soke_stats=(mean, std)")
        soke_m_t = torch.as_tensor(soke_stats[0], dtype=torch.float32, device=device)
        soke_s_t = torch.as_tensor(soke_stats[1], dtype=torch.float32, device=device)
        hm = np.zeros((N_MANUAL_GROUPS, 3), dtype=np.float32) if hand_mean is None else hand_mean[:N_MANUAL_GROUPS]
        hand_m_t = torch.as_tensor(hm, dtype=torch.float32, device=device)
        if start_step == 0:
            fit_ds = PoseDataset(train, limit=min(512, len(train)), indices=train_indices[:512] if train_indices else None)
            obs = []
            for i in range(len(fit_ds)):
                p_t = fit_ds[i][0].to(device).unsqueeze(0)
                with torch.no_grad():
                    raw = p_t * soke_s_t + soke_m_t
                    aa = raw[..., :MANUAL_DIM].reshape(1, p_t.shape[1], N_MANUAL_GROUPS, 3) + hand_m_t
                    rot6 = so3.matrix_to_6d(so3.aa_to_matrix(aa))
                    avail = torch.ones((1, p_t.shape[1], N_MANUAL_GROUPS), dtype=torch.bool, device=device)
                    obs.append((rot6.cpu(), avail.cpu()))
            assert isinstance(model, JointTimeJEPA)
            model.standardizer.fit(obs, floor=1e-3)

    crop = (int(cfg["crop_min"]), int(cfg["crop_max"]))
    corpus_sampling = str(hp.get("corpus_sampling", "concat"))
    loader = make_loader(
        PoseDataset(train, train_limit, crop, indices=train_indices, motion_bank=motion_bank, seed=ctx.seed),
        cfg, hp["workers"], device, ctx.seed, shuffle=True,
        corpus_sampling=corpus_sampling, start_batch=start_step,
    )
    val_loader = make_loader(
        PoseDataset(val, val_limit, crop=None, indices=val_indices, motion_bank=motion_bank, seed=ctx.seed),
        cfg, hp["workers"], device, ctx.seed, shuffle=False,
    )

    import time

    legacy_rng = torch.Generator().manual_seed(ctx.seed + start_step)
    draw_counter = {"step": start_step, "mb": 0}
    progress = {
        "t0": time.perf_counter(),
        "elapsed_s": elapsed_s,
        "valid_frames": valid_frames_acc,
        "target_slots": target_slots_acc,
    }

    def _step_hook(s: int) -> None:
        draw_counter["step"] = s
        draw_counter["mb"] = 0

    def make_criterion(active_policy: MaskPolicy, *, fixed_seed: int | None = None,
                       compute_shuffle: bool = False) -> Callable[[Batch], dict]:
        eval_gen = torch.Generator().manual_seed(fixed_seed) if fixed_seed is not None else None
        eval_batch_idx = {"i": 0}

        def fn(batch: Batch) -> dict:
            if fixed_seed is not None:
                d_idx = eval_batch_idx["i"]
                eval_batch_idx["i"] += 1
                gm, records = active_policy.sample_batch(
                    batch.lengths.cpu(), seed=fixed_seed, draw_index=d_idx,
                    meta=batch.meta, legacy_generator=eval_gen, max_len=batch.values.shape[1],
                )
            else:
                d_idx = draw_counter["step"] * 1000 + draw_counter["mb"]
                draw_counter["mb"] += 1
                gm, records = active_policy.sample_batch(
                    batch.lengths.cpu(), seed=ctx.seed, draw_index=d_idx,
                    meta=batch.meta, legacy_generator=legacy_rng, max_len=batch.values.shape[1],
                )
            gm = gm.to(device)
            if encoder_kind == "frame":
                assert isinstance(model, SignJEPA)
                out = model.loss(batch.values, batch.lengths, gm, compute_shuffle_gap=compute_shuffle)
            else:
                assert isinstance(model, JointTimeJEPA) and soke_m_t is not None and soke_s_t is not None and hand_m_t is not None
                rot6_norm = _poses_to_rot6d_norm(batch.values, soke_m_t, soke_s_t, hand_m_t, model.standardizer)
                out = model.loss(rot6_norm, batch.lengths, gm, compute_shuffle_gap=compute_shuffle)
            fb = float(np.mean([float(r.get("fallback", False)) for r in records])) if records else 0.0
            out["mask_fallback"] = torch.tensor(fb, device=device, dtype=torch.float32)
            if fixed_seed is None:
                progress["valid_frames"] += int(out.get("valid_frames", torch.tensor(0.0)).item())
                progress["target_slots"] += int(out.get("target_slots", torch.tensor(0.0)).item())
            return out

        return fn

    def validate() -> dict[str, float]:
        return evaluate_loader(
            val_loader,
            make_criterion(val_policy, fixed_seed=ctx.seed + 1, compute_shuffle=True),
            device,
            precision,
        )

    def _meta(step_num: int, stats_out: dict | None = None) -> dict[str, Any]:
        cur_elapsed = progress["elapsed_s"] + (time.perf_counter() - progress["t0"])
        return {
            "encoder_kind": encoder_kind,
            "face_policy": face_policy,
            "mask_policy": policy.policy_name,
            "policy_sha256": policy.sha256,
            "stats_sha256": stats_sha,
            "manifest_sha256": manifest_sha,
            "step": int(step_num),
            "planned_total": planned,
            "seed": int(ctx.seed),
            "elapsed_s": float((stats_out or {}).get("elapsed_s", cur_elapsed)),
            "valid_frames": int((stats_out or {}).get("valid_frames", progress["valid_frames"])),
            "target_slots": int((stats_out or {}).get("target_slots", progress["target_slots"])),
        }

    def _save_final(step_num: int) -> None:
        cur_elapsed = progress["elapsed_s"] + (time.perf_counter() - progress["t0"])
        save_jepa(model, arch, out_path, encoder_kind=encoder_kind, meta=_meta(step_num))
        if resume_path is not None:
            atomic_save(
                {
                    "version": JEPA_VERSION,
                    "encoder_kind": encoder_kind,
                    "arch": arch,
                    "policy_sha256": policy.sha256,
                    "step": int(step_num),
                    "planned_total": planned,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": capture_rng_state(device),
                    "elapsed_s": float(cur_elapsed),
                    "valid_frames": int(progress["valid_frames"]),
                    "target_slots": int(progress["target_slots"]),
                },
                resume_path,
            )

    def _save_snapshot(step_num: int) -> None:
        sdir = snapshot_dir or (out_path.parent / "snapshots")
        sdir.mkdir(parents=True, exist_ok=True)
        save_jepa(
            model,
            arch,
            sdir / f"jepa_step_{step_num}.pt",
            encoder_kind=encoder_kind,
            meta=_meta(step_num),
        )

    ctx.logger.info(
        "JEPA (%s, policy=%s, face=%s): %d clips, steps %d -> %d / %d",
        encoder_kind, policy.policy_name, face_policy, len(loader.dataset),
        start_step, target_stop, planned,
    )
    info = train_stage(
        "jepa",
        loader,
        cfg,
        optimizer,
        (model,),
        make_criterion(policy),
        device,
        precision,
        ctx,
        validate=validate,
        select=None,
        save=_save_final,
        after_step=lambda s: model.update_teacher(teacher_momentum(s, planned, float(cfg["momentum"]))),
        snapshot_steps=snapshot_steps,
        on_snapshot=_save_snapshot,
        start_step=start_step,
        stop_step=target_stop,
        planned_total=planned,
        base_lrs=base_lrs,
        initial_elapsed_s=elapsed_s,
        initial_valid_frames=valid_frames_acc,
        initial_target_slots=target_slots_acc,
        step_criterion_hook=_step_hook,
    )
    # Persist final metadata & resume checkpoint with exact post-run accounting.
    meta = _meta(info["step"], info)
    save_jepa(model, arch, out_path, encoder_kind=encoder_kind, meta=meta)
    if resume_path is not None:
        atomic_save(
            {
                "version": JEPA_VERSION,
                "encoder_kind": encoder_kind,
                "arch": arch,
                "policy_sha256": policy.sha256,
                "step": int(info["step"]),
                "planned_total": planned,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": capture_rng_state(device),
                "elapsed_s": info["elapsed_s"],
                "valid_frames": info["valid_frames"],
                "target_slots": info["target_slots"],
            },
            resume_path,
        )
    return model.eval(), arch, info


# --------------------------------------------------------------------------- Full-H Oracle (05 §7.3)
def train_full_h(
    space: LatentSpace,
    train,
    val,
    hp: dict,
    device: torch.device,
    precision: str,
    ctx: RunContext,
    out_path: Path,
    *,
    updates: int = 1000,
    train_indices: list[int] | None = None,
    val_indices: list[int] | None = None,
) -> tuple[FullHDecoder, dict[str, Any]]:
    """Train a shallow Full-H decoder directly on frozen teacher features (no 64-D bottleneck)."""
    cfg = dict(hp["ae"])
    cfg["updates"] = int(updates)
    cfg["warmup_updates"] = min(200, max(1, int(updates // 5)))
    cfg["eval_every"] = max(1, min(int(cfg.get("eval_every", 500)), int(updates)))

    dec_cfg = cfg["decoder"]
    decoder = FullHDecoder(
        in_dim=space.feature_dim,
        width=int(dec_cfg["width"]),
        depth=min(2, int(dec_cfg["depth"])),
        heads=int(dec_cfg["heads"]),
        manual_only=space.manual_only,
    ).to(device)
    decoder.set_neutral_face(space.neutral_face)

    params = list(decoder.parameters())
    if space.provider is not None:
        params.extend(space.provider.adapter.parameters())
    optimizer = make_optimizer(params, cfg)

    crop = (int(cfg["crop_min"]), int(cfg["crop_max"]))
    loader = make_loader(
        PoseDataset(train, crop=crop, indices=train_indices, seed=ctx.seed),
        cfg, hp["workers"], device, ctx.seed, shuffle=True,
    )
    val_loader = make_loader(
        PoseDataset(val, crop=None, indices=val_indices, seed=ctx.seed),
        cfg, hp["workers"], device, ctx.seed, shuffle=False,
    )

    def criterion(batch: Batch) -> dict:
        feats = space.features(batch.values, batch.lengths)
        return full_h_losses(decoder, feats, batch.values, batch.lengths)

    def validate() -> dict[str, float]:
        return evaluate_loader(val_loader, criterion, device, precision)

    def _save(_step: int) -> None:
        payload = {
            "version": AE_VERSION,
            "in_dim": space.feature_dim,
            "manual_only": space.manual_only,
            "decoder": decoder.state_dict(),
        }
        if space.provider is not None:
            payload["adapter"] = space.provider.adapter.state_dict()
        atomic_save(payload, out_path)

    trained_models = (decoder, space.provider.adapter) if space.provider is not None else (decoder,)
    info = train_stage(
        "full_h",
        loader,
        cfg,
        optimizer,
        trained_models,
        criterion,
        device,
        precision,
        ctx,
        validate=validate,
        select="mse",
        save=_save,
    )
    if out_path.is_file():
        best = torch.load(out_path, map_location="cpu", weights_only=True)
        decoder.load_state_dict(best["decoder"])
        if space.provider is not None and "adapter" in best:
            space.provider.adapter.load_state_dict(best["adapter"])
    return decoder.eval(), info


# --------------------------------------------------------------------------- Compact AE
def space_spec(hp: dict, encoder_arch: dict | None = None, *,
               encoder_kind: str | None = None) -> dict:
    latent = hp["latent"]
    face_policy = str(hp.get("face_policy", "neutral"))
    kind_raw = encoder_kind or str(hp.get("encoder", {}).get("kind", "frame"))
    space_kind = "joint_time" if kind_raw == "joint_time" else "jepa"

    if space_kind == "jepa":
        enc = encoder_arch or jepa_arch(hp["jepa"], encoder_kind="frame", face_policy=face_policy)
        enc_spec = {
            k: enc[k]
            for k in ("width", "depth", "heads", "mlp_ratio", "input_velocity", "feature_layers")
        }
        adapter_spec = None
    else:
        enc = encoder_arch or jepa_arch(hp["jepa"], encoder_kind="joint_time", face_policy=face_policy)
        enc_spec = {
            k: enc[k]
            for k in (
                "patch", "width", "heads", "local_blocks", "global_blocks",
                "local_window", "relative_limit", "mlp_ratio", "dropout",
            )
        }
        adapter_spec = dict(hp.get("encoder", {}).get("adapter", {"mode": "part_attn", "out_dim": 768}))

    return {
        "kind": space_kind,
        "latent_dim": int(latent["dim"]),
        "face_policy": face_policy,
        "encoder": enc_spec,
        "compressor": dict(hp["ae"]["compressor"]),
        "decoder": dict(hp["ae"]["decoder"]),
        "adapter": adapter_spec,
    }


def save_space(space: LatentSpace, spec: dict, path: Path,
               extra: dict[str, Any] | None = None) -> None:
    atomic_save(
        {
            "version": AE_VERSION,
            "spec": spec,
            "model": space.state_dict(),
            **(extra or {}),
        },
        path,
    )


def load_space(path: str | Path, device: torch.device, need_calibration: bool = False
               ) -> tuple[LatentSpace, dict, dict[str, Any]]:
    """Load AE v2 or legacy SignRAE v1 checkpoint strictly."""
    ckpt = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    version = ckpt.get("version")
    if version == 1:
        spec = dict(ckpt["spec"])
        spec.setdefault("face_policy", "full")
        spec.setdefault("adapter", None)
        if need_calibration and "calibration" not in ckpt:
            raise ValueError(f"{path} has no latent calibration")
        space = LatentSpace(**spec)
        # v1 checkpoint did not have neutral_face buffer on LatentSpace/MotionDecoder.
        missing, unexpected = space.load_state_dict(ckpt["model"], strict=False)
        allowed_missing = {"neutral_face", "decoder.neutral_face"}
        if unexpected or set(missing) - allowed_missing:
            raise ValueError(f"Incompatible v1 AE checkpoint: missing={missing}, unexpected={unexpected}")
        extra = {k: v for k, v in ckpt.items() if k not in ("version", "spec", "model")}
        extra["version"] = 1
        return space.to(device).eval().requires_grad_(False), spec, extra

    if version != AE_VERSION:
        raise ValueError(f"{path}: unsupported latent checkpoint version {version!r}")
    if need_calibration and "calibration" not in ckpt:
        raise ValueError(f"{path} has no latent calibration; set method.latent.recalibrate=true")
    spec = dict(ckpt["spec"])
    space = LatentSpace(**spec)
    space.load_state_dict(ckpt["model"], strict=True)
    extra = {k: v for k, v in ckpt.items() if k not in ("version", "spec", "model")}
    extra["version"] = version
    return space.to(device).eval().requires_grad_(False), spec, extra


def train_autoencoder(
    space: LatentSpace,
    spec: dict,
    train,
    val,
    hp: dict,
    device: torch.device,
    precision: str,
    ctx: RunContext,
    out_path: Path,
    *,
    train_limit: int | None = None,
    val_limit: int | None = None,
    train_indices: list[int] | None = None,
    val_indices: list[int] | None = None,
    updates: int | None = None,
    patience: int | None = None,
    min_early_stop: int = 0,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit compressor + decoder (+ R2 adapter) with dev MSE selection and early stopping."""
    cfg = dict(hp["ae"])
    if updates is not None:
        cfg["updates"] = int(updates)
        cfg["warmup_updates"] = min(int(cfg["warmup_updates"]), max(1, int(updates // 5)))
        cfg["eval_every"] = min(int(cfg["eval_every"]), max(1, int(updates)))
    optimizer = make_optimizer(space.trainable_parameters(), cfg)
    crop = (int(cfg["crop_min"]), int(cfg["crop_max"]))
    corpus_sampling = str(hp.get("corpus_sampling", "concat"))
    loader = make_loader(
        PoseDataset(train, train_limit, crop, indices=train_indices, seed=ctx.seed),
        cfg, hp["workers"], device, ctx.seed, shuffle=True, corpus_sampling=corpus_sampling,
    )
    val_loader = make_loader(
        PoseDataset(val, val_limit, crop=None, indices=val_indices, seed=ctx.seed),
        cfg, hp["workers"], device, ctx.seed, shuffle=False,
    )

    def criterion(batch: Batch) -> dict:
        return autoencoder_losses(space, batch.values, batch.lengths, cfg)

    def validate() -> dict[str, float]:
        state = torch.random.get_rng_state()
        try:
            return evaluate_loader(val_loader, criterion, device, precision)
        finally:
            torch.random.set_rng_state(state)

    ctx.logger.info(
        "Compact latent (%s, face=%s, d=%d): %d clips, %d updates",
        space.kind, space.face_policy, space.latent_dim, len(loader.dataset), cfg["updates"],
    )
    info = train_stage(
        "ae",
        loader,
        cfg,
        optimizer,
        (space,),
        criterion,
        device,
        precision,
        ctx,
        validate=validate,
        select="mse",
        save=lambda step: save_space(
            space, spec, out_path, extra={**(extra_meta or {}), "best_step": step}
        ),
        patience=patience,
        min_early_stop=min_early_stop,
    )
    if out_path.is_file():
        best, _, _ = load_space(out_path, device)
        space.load_state_dict(best.state_dict())
    else:
        save_space(space, spec, out_path, extra=extra_meta)
    return info


# --------------------------------------------------------------------------- Calibration
def _ordered_collate(items):
    poses, indices = zip(*items)
    return (
        pad_sequence(poses, batch_first=True),
        torch.tensor([len(p) for p in poses], dtype=torch.long),
        list(indices),
    )


class _Indexed(torch.utils.data.Dataset):
    def __init__(self, split, indices: list[int]):
        self.data = PoseDataset(split)
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        return self.data[self.indices[i]][0], self.indices[i]


@torch.no_grad()
def encode_split(space: LatentSpace, split, indices: list[int], device: torch.device,
                 workers: int, batch_size: int = 32) -> dict[int, Tensor]:
    """Posterior means of whole clips in FP32 -> CPU."""
    space.eval()
    loader = DataLoader(
        _Indexed(split, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=_ordered_collate,
    )
    out: dict[int, Tensor] = {}
    for poses, lengths, idx in loader:
        poses, lengths = poses.to(device), lengths.to(device)
        mean, _ = space.posterior(poses, lengths)
        mean = mean.float().cpu()
        for row, (i, n) in enumerate(zip(idx, lengths.tolist())):
            out[i] = mean[row, :n].clone()
    return out


def latent_stats(raw: dict[int, Tensor], indices: list[int], min_std: float
                 ) -> tuple[Tensor, Tensor]:
    """Per-channel mean / floored std of un-standardized train latents (FP64)."""
    values = torch.cat([raw[i] for i in indices]).double()
    return values.mean(0).float(), values.std(0).clamp_min(min_std).float()


@torch.no_grad()
def calibrate(space: LatentSpace, split, hp: dict, device: torch.device,
              limit: int | None = None, indices: list[int] | None = None) -> dict[str, Any]:
    """Estimate per-channel train latent stats (flow coordinates) and duration prior."""
    idx = list(indices) if indices is not None else subset_indices(len(split), limit)
    latents = encode_split(space, split, idx, device, hp["workers"])
    values = torch.cat([latents[i] for i in idx]).double()
    mean = values.mean(0)
    std = values.std(0).clamp_min(float(hp["latent"]["min_std"]))
    space.latent_mean.copy_(mean.float())
    space.latent_std.copy_(std.float())
    log_lengths = np.log([len(latents[i]) for i in idx])
    return {
        "mean_log_length": float(log_lengths.mean()),
        "clips": len(idx),
        "frames": int(len(values)),
        "std_min": float(std.min()),
        "std_max": float(std.max()),
        "std_floor_count": int((values.std(0) < float(hp["latent"]["min_std"])).sum().item()),
    }
