"""Stage trainers: Codec (Stage 1), Duration (Stage 2), Latent Stats, Flow F0/F1/F2, and Decoder FT."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from ..core.codec.codec import (
    PartedMotionCodec,
    SSLMaskedPredictor,
    make_ema_codec_copy,
    sample_ssl_pose_mask,
    update_ema_weights,
)
from ..core.codec.duration import DurationPredictor
from ..core.codec.layers import zero_pad
from ..core.data.datasets import MotionBatch, MotionClipDataset, UnionBucketBatchSampler, collate_motion_clips
from ..core.data.text import FrozenTextEncoder, masked_text_mean
from ..core.geometry.losses import CodecReconstructionLoss
from ..core.optim import (
    ModelEMA,
    _collect_norm_param_ids,
    atomic_torch_save,
    autocast_context,
    build_adamw,
    build_adamw_from_named_params,
    cosine_warmup_lr_factor,
    model_weights_sha256,
    set_optimizer_lr_scale,
)
from ..core.teachers.adapters import TeacherBundle, TeacherFeatureStats, build_derangement, resample_sequence
from ..core.teachers.guidance import (
    AdaptiveGuideWeight,
    PartGuidanceLoss,
    SigntokTextAlignmentLoss,
    guide_lambda_schedule,
)
from .flow import (
    LatentFlowDiT,
    LatentStandardizer,
    MaskAwareLatentBatchNorm,
    REPAHeads,
    compute_flow_step,
    compute_repa_e_flow_losses,
    repa_lambda_schedule,
    sample_flow_pair,
)


def _infinite_batches(
    dataset: MotionClipDataset,
    microbatch: int,
    *,
    sampler_exponent: float = 0.5,
    bucket_ends: Sequence[int] = (64, 96, 128, 192, 256, 320, 400),
    multiple: int = 4,
    seed: int = 0,
    num_workers: int = 0,
):
    sampler = UnionBucketBatchSampler(
        dataset,
        batch_size=microbatch,
        sampler_exponent=sampler_exponent,
        bucket_ends=bucket_ends,
        seed=seed,
    )
    def collate_fn(items):
        return collate_motion_clips(items, multiple=multiple)
    while True:
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )
        for batch in loader:
            yield batch, sampler


def _val_loader(
    dataset: MotionClipDataset,
    microbatch: int,
    *,
    multiple: int = 4,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=microbatch,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda items: collate_motion_clips(items, multiple=multiple),
    )


def _apply_shuffle_control_in_batch(
    batch: MotionBatch,
    teacher_feats: dict[str, Tensor],
    token_mask: Tensor,
    rng: np.random.Generator,
) -> dict[str, Tensor]:
    """Derangement shuffle within same (source, lang) for A7_shuffle online fallback."""
    bsz = token_mask.shape[0]
    if bsz < 2:
        return teacher_feats
    groups: dict[tuple[str, int], list[int]] = {}
    for b in range(bsz):
        key = (batch.sources[b], int(batch.lang_ids[b].item()))
        groups.setdefault(key, []).append(b)
    perm = np.arange(bsz)
    for idxs in groups.values():
        if len(idxs) >= 2:
            d = build_derangement(len(idxs), rng)
            for src_i, dst_i in zip(idxs, d, strict=True):
                perm[src_i] = idxs[int(dst_i)]
    if np.all(perm == np.arange(bsz)):
        perm = build_derangement(bsz, rng)

    out: dict[str, Tensor] = {}
    for g, feat in teacher_feats.items():
        buf = torch.zeros_like(feat)
        for b in range(bsz):
            src_b = int(perm[b])
            s_dst = int(token_mask[b].sum().item())
            s_src = int(token_mask[src_b].sum().item())
            if s_dst > 0 and s_src > 0:
                buf[b, :s_dst] = resample_sequence(feat[src_b, :s_src], s_dst)
        out[g] = buf
    return out


@torch.no_grad()
def _resolve_teacher_feats(
    batch: MotionBatch,
    teacher_bundle: TeacherBundle | None,
    device: torch.device,
    *,
    shuffle_rng: np.random.Generator | None = None,
    token_mask: Tensor | None = None,
) -> tuple[dict[str, Tensor] | None, Tensor | None]:
    if batch.teacher_features:
        feats = {k: v.to(device) for k, v in batch.teacher_features.items()}
        valid = batch.teacher_valid.to(device) if batch.teacher_valid is not None else None
    elif teacher_bundle is not None:
        bsz = batch.poses.shape[0]
        per_clip: list[dict[str, Tensor]] = []
        valid_flags: list[bool] = []
        for b in range(bsz):
            ln = int(batch.lengths[b].item())
            f_b, ok = teacher_bundle.extract_clip(batch.poses[b, :ln].to(device))
            per_clip.append(f_b)
            valid_flags.append(ok)
        feats = {}
        for g in per_clip[0].keys():
            max_s = max(int(d[g].shape[0]) for d in per_clip)
            dim = int(per_clip[0][g].shape[-1])
            buf = torch.zeros((bsz, max_s, dim), device=device, dtype=torch.float32)
            for b, d in enumerate(per_clip):
                buf[b, : d[g].shape[0]] = d[g]
            feats[g] = buf
        valid = torch.tensor(valid_flags, dtype=torch.bool, device=device)
    else:
        return None, None

    if shuffle_rng is not None and token_mask is not None:
        feats = _apply_shuffle_control_in_batch(batch, feats, token_mask, shuffle_rng)
    return feats, valid


def _beta_kl_schedule(step: int, target_beta: float, warmup: int) -> float:
    if target_beta <= 0.0:
        return 0.0
    if warmup <= 0 or step >= warmup:
        return float(target_beta)
    return float(target_beta) * (float(step + 1) / float(warmup))


# ---------------------------------------------------------------------------
# Stage 1: Codec training (04_codec.md, 06_experiments.md §2)
# ---------------------------------------------------------------------------


def train_codec(
    codec: nn.Module,
    rec_loss_fn: CodecReconstructionLoss,
    train_ds: MotionClipDataset,
    val_ds: MotionClipDataset,
    hp: dict[str, Any],
    *,
    device: torch.device,
    seed: int = 0,
    ckpt_dir: Path | None = None,
    teacher_bundle: TeacherBundle | None = None,
    teacher_stats: TeacherFeatureStats | None = None,
    guidance_loss: PartGuidanceLoss | None = None,
    text_encoder: FrozenTextEncoder | None = None,
    text_align_loss: SigntokTextAlignmentLoss | None = None,
    ssl_predictor: SSLMaskedPredictor | None = None,
    log_fn: Callable[[dict[str, float], int], None] | None = None,
) -> dict[str, Any]:
    """Train motion codec with optional teacher guidance, SIGNTOK text alignment, VAE KL, and SSL."""
    codec_cfg = hp["codec"]
    tr_cfg = codec_cfg["train"]
    opt_cfg = hp["optim"]
    guide_cfg = codec_cfg["guide"]
    ssl_cfg = codec_cfg["ssl_extra_view"]
    post_cfg = codec_cfg["posterior_variant"]
    union_cfg = hp["union"]
    precision = str(hp.get("precision", "bf16"))

    updates = int(tr_cfg["updates"])
    warmup = int(tr_cfg["warmup"])
    total_batch = int(tr_cfg["batch"])
    microbatch = int(tr_cfg["microbatch"])
    accum_steps = max(1, (total_batch + microbatch - 1) // microbatch)
    lr = float(tr_cfg["lr"])
    eval_every = int(tr_cfg.get("eval_every", 2000))
    snapshot_every = int(tr_cfg.get("snapshot_every", 0))

    codec = codec.to(device)
    rec_loss_fn = rec_loss_fn.to(device)
    trainable_modules: list[nn.Module] = [codec]
    if guidance_loss is not None and guidance_loss.enabled:
        guidance_loss = guidance_loss.to(device)
        trainable_modules.append(guidance_loss)
    if text_align_loss is not None:
        text_align_loss = text_align_loss.to(device)
        trainable_modules.append(text_align_loss)
    if ssl_predictor is not None:
        ssl_predictor = ssl_predictor.to(device)
        trainable_modules.append(ssl_predictor)

    ema_codec = (
        make_ema_codec_copy(codec).to(device)
        if (ssl_predictor is not None and ssl_predictor.target_mode == "ema_jepa")
        else None
    )

    optimizer = build_adamw(
        [(trainable_modules, lr)],
        betas=tuple(opt_cfg["betas"]),
        eps=float(opt_cfg["eps"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        decay_bias_and_norm=bool(opt_cfg["decay_bias_and_norm"]),
    )
    all_params = [p for g in optimizer.param_groups for p in g["params"]]

    gr_cfg = guide_cfg["grad_ratio"]
    adaptive_w = AdaptiveGuideWeight(
        enabled=bool(guide_cfg.get("adaptive", True)),
        interval=int(gr_cfg["interval"]),
        clip_min=float(gr_cfg["clip"][0]),
        clip_max=float(gr_cfg["clip"][1]),
        ema=float(gr_cfg["ema"]),
    )

    use_shuffle = str(hp["teachers"].get("control", "none")) == "shuffle"
    shuffle_rng = np.random.default_rng(int(hp["teachers"].get("control_seed", 17)) + seed) if use_shuffle else None

    stream = _infinite_batches(
        train_ds,
        microbatch,
        sampler_exponent=float(union_cfg["sampler_exponent"]),
        bucket_ends=union_cfg["bucket_ends"],
        multiple=int(union_cfg["multiple"]),
        seed=seed,
        num_workers=0,
    )
    v_loader = _val_loader(val_ds, microbatch, multiple=int(union_cfg["multiple"]))

    best_val = math.inf
    best_step = 0
    best_state: dict[str, Any] = copy.deepcopy(codec.state_dict())
    best_guide = None
    history: list[dict[str, float]] = []
    rng_ssl = torch.Generator(device=device).manual_seed(seed + 101)
    last_sampler = None

    for step in range(updates):
        for mod in trainable_modules:
            mod.train()
        factor = cosine_warmup_lr_factor(step, warmup, updates, float(opt_cfg["min_lr_fraction"]))
        set_optimizer_lr_scale(optimizer, factor)
        optimizer.zero_grad(set_to_none=True)

        lam_guide = (
            guide_lambda_schedule(
                step,
                start=int(guide_cfg["start"]),
                ramp_end=int(guide_cfg["ramp_end"]),
                target_weight=float(guide_cfg["weight"]),
            )
            if (guidance_loss is not None and guidance_loss.enabled)
            else 0.0
        )
        beta_kl = (
            _beta_kl_schedule(
                step,
                float(codec_cfg.get("beta_kl", 0.0)) or float(post_cfg["beta"]),
                int(post_cfg["warmup"]),
            )
            if getattr(codec, "kind", "ae") == "vae"
            else 0.0
        )
        dec_noise_std = (
            float(codec_cfg.get("latent_noise_std", 0.0))
            if step >= int(codec_cfg.get("latent_noise_start", 10000))
            else 0.0
        )
        dec_noise_prob = float(codec_cfg.get("latent_noise_prob", 0.25))

        step_metrics: dict[str, float] = {}
        measured_w_this_step = False
        for _micro in range(accum_steps):
            batch, last_sampler = next(stream)
            batch_d = batch.to(device)
            with autocast_context(device, precision):
                out = codec(
                    batch_d.poses,
                    batch_d.mask,
                    decode_noise_std=dec_noise_std,
                    decode_noise_prob=dec_noise_prob,
                )
                rec_dict = rec_loss_fn(out.recon, batch_d.poses, batch_d.mask)
                total_loss = rec_dict["loss"]

                if beta_kl > 0.0 and out.enc.kl_loss is not None:
                    total_loss = total_loss + beta_kl * out.enc.kl_loss
                    step_metrics["kl"] = step_metrics.get("kl", 0.0) + float(out.enc.kl_loss.detach().item()) / accum_steps

                # Teacher guidance on clean latent mu
                t_feats: dict[str, Tensor] | None = None
                t_valid: Tensor | None = None
                if lam_guide > 0.0 and guidance_loss is not None and guidance_loss.enabled:
                    t_feats, t_valid = _resolve_teacher_feats(
                        batch_d,
                        teacher_bundle,
                        device,
                        shuffle_rng=shuffle_rng,
                        token_mask=out.enc.token_mask,
                    )
                    if t_feats is not None:
                        g_dict = guidance_loss(
                            out.enc.z_parts,
                            t_feats,
                            out.enc.token_mask,
                            teacher_stats=teacher_stats,
                            teacher_valid=t_valid,
                        )
                        if not measured_w_this_step and adaptive_w.should_measure(step):
                            adaptive_w.measure_and_update(
                                rec_dict["loss"],
                                g_dict["loss"],
                                out.enc.mu,
                                z_slices=getattr(codec, "z_slices", None),
                            )
                            measured_w_this_step = True
                        w_val = adaptive_w.value if adaptive_w.enabled else 1.0
                        total_loss = total_loss + (lam_guide * w_val) * g_dict["loss"]
                        step_metrics["guide"] = step_metrics.get("guide", 0.0) + float(g_dict["loss"].detach().item()) / accum_steps
                        step_metrics["guide_w"] = float(w_val)

                # SIGNTOK text alignment control T
                if text_align_loss is not None and text_encoder is not None:
                    txt_out = text_encoder(batch_d.texts, batch_d.lang_ids, device=device)
                    ta_dict = text_align_loss(
                        out.enc.mu,
                        out.enc.token_mask,
                        txt_out["tokens"],
                        txt_out["input_embeddings"],
                        txt_out["mask"],
                        txt_out["content_mask"],
                        batch_d.texts,
                        batch_d.lang_ids,
                    )
                    total_loss = total_loss + ta_dict["loss"]
                    step_metrics["text_align"] = step_metrics.get("text_align", 0.0) + float(ta_dict["loss"].detach().item()) / accum_steps

                # SSL extra masked view (group J)
                if (
                    ssl_predictor is not None
                    and isinstance(codec, PartedMotionCodec)
                    and step >= int(ssl_cfg.get("start", 6000))
                    and float(torch.rand((), device=device, generator=rng_ssl).item())
                    < float(ssl_cfg.get("prob", 0.25))
                ):
                    drops, m_parts, aff_tok = sample_ssl_pose_mask(
                        batch_d.mask, stride=codec.stride, generator=rng_ssl
                    )
                    enc_m = codec.encode(batch_d.poses, batch_d.mask, part_drop_masks=drops)
                    assert enc_m.fusion_tokens is not None
                    if ssl_predictor.target_mode == "teacher":
                        if t_feats is None:
                            t_feats, _ = _resolve_teacher_feats(
                                batch_d, teacher_bundle, device, shuffle_rng=shuffle_rng, token_mask=enc_m.token_mask
                            )
                        if t_feats is not None:
                            l_ssl = ssl_predictor.forward_teacher(
                                enc_m.fusion_tokens,
                                enc_m.token_mask,
                                aff_tok,
                                m_parts,
                                t_feats,
                                teacher_stats=teacher_stats,
                            )
                            total_loss = total_loss + float(ssl_cfg.get("weight", 0.05)) * l_ssl
                            step_metrics["ssl"] = step_metrics.get("ssl", 0.0) + float(l_ssl.detach().item()) / accum_steps
                    elif ema_codec is not None:
                        with torch.no_grad():
                            enc_ema = ema_codec.encode(batch_d.poses, batch_d.mask)
                        assert enc_ema.fusion_tokens is not None
                        l_ssl = ssl_predictor.forward_ema_jepa(
                            enc_m.fusion_tokens,
                            enc_ema.fusion_tokens,
                            enc_m.token_mask,
                            aff_tok,
                            m_parts,
                        )
                        total_loss = total_loss + float(ssl_cfg.get("weight", 0.05)) * l_ssl
                        step_metrics["ssl"] = step_metrics.get("ssl", 0.0) + float(l_ssl.detach().item()) / accum_steps

            (total_loss / float(accum_steps)).backward()
            step_metrics["loss"] = step_metrics.get("loss", 0.0) + float(total_loss.detach().item()) / accum_steps
            step_metrics["l_rec"] = step_metrics.get("l_rec", 0.0) + float(rec_dict["loss"].detach().item()) / accum_steps

        clip_grad_norm_(all_params, float(opt_cfg["clip_global_norm"]))
        optimizer.step()

        if ema_codec is not None:
            m0 = float(ssl_cfg.get("ema_momentum", 0.996))
            mom = m0 + (1.0 - m0) * (float(step + 1) / float(max(1, updates)))
            update_ema_weights(ema_codec, codec, momentum=mom)

        cur_step = step + 1
        if snapshot_every > 0 and ckpt_dir is not None and (cur_step % snapshot_every == 0):
            atomic_torch_save({"step": cur_step, "codec": codec.state_dict()}, ckpt_dir / f"codec_step{cur_step}.pt")

        if (cur_step % eval_every == 0) or (cur_step == updates):
            val_scores = evaluate_codec_clean(codec, rec_loss_fn, v_loader, device=device)
            macro_val = val_scores["macro_l_rec"]
            # Strict < so ties prefer earlier checkpoints (06_experiments.md §2)
            if macro_val < best_val:
                best_val = macro_val
                best_step = cur_step
                best_state = copy.deepcopy(codec.state_dict())
                if guidance_loss is not None:
                    best_guide = copy.deepcopy(guidance_loss.state_dict())
                if ckpt_dir is not None:
                    atomic_torch_save({"step": cur_step, "val": val_scores, "codec": best_state, "guide": best_guide}, ckpt_dir / "codec_best.pt")
            rec_row = {
                "step": float(cur_step),
                **{f"train_{k}": v for k, v in step_metrics.items()},
                **{f"val_{k}": v for k, v in val_scores.items()},
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(rec_row)
            if log_fn is not None:
                log_fn(rec_row, cur_step)

    codec.load_state_dict(best_state, strict=True)
    if best_guide is not None:
        guidance_loss.load_state_dict(best_guide, strict=True)
    if ckpt_dir is not None:
        atomic_torch_save({"step": best_step, "val_macro_l_rec": best_val, "codec": best_state, "guide": best_guide}, ckpt_dir / "codec_selected.pt")
    return {
        "best_step": best_step,
        "best_val_macro_l_rec": best_val,
        "frames_seen_per_source": dict(last_sampler.frames_seen_per_source) if last_sampler is not None else {},
        "history": history,
    }


@torch.no_grad()
def evaluate_codec_clean(
    codec: nn.Module,
    rec_loss_fn: CodecReconstructionLoss,
    loader: DataLoader,
    *,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate clean codec reconstruction L_rec macro-averaged across validation sources (batched FK)."""
    codec.eval()
    per_src_sum: dict[str, float] = {}
    per_src_cnt: dict[str, int] = {}
    total_sum = 0.0
    total_cnt = 0
    for batch in loader:
        b = batch.to(device)
        out = codec(b.poses, b.mask, decode_noise_std=0.0, sample_posterior=False)
        # Group indices by source within the batch (at most 3 groups) so FK runs batched
        by_src: dict[str, list[int]] = {}
        for i, src in enumerate(b.sources):
            by_src.setdefault(src, []).append(i)
        for src, idxs in by_src.items():
            idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
            res = rec_loss_fn(
                out.recon[idx_t],
                b.poses[idx_t],
                b.mask[idx_t],
                all_fk_frames=True,
            )
            n = len(idxs)
            val = float(res["l_rec"].item())
            per_src_sum[src] = per_src_sum.get(src, 0.0) + val * n
            per_src_cnt[src] = per_src_cnt.get(src, 0) + n
            total_sum += val * n
            total_cnt += n
    src_means = {
        f"l_rec_{s}": per_src_sum[s] / max(1, per_src_cnt[s]) for s in sorted(per_src_sum.keys())
    }
    macro = float(np.mean(list(src_means.values()))) if src_means else float("inf")
    return {"macro_l_rec": macro, "micro_l_rec": total_sum / max(1, total_cnt), **src_means}


# ---------------------------------------------------------------------------
# Stage 2: Duration Predictor training (05_flow.md §2, 06_experiments.md §2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _precompute_duration_tensors(
    dataset: MotionClipDataset,
    text_encoder: FrozenTextEncoder,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Pre-encode frozen text features once for fast GPU duration training/eval."""
    text_encoder.eval()
    mean_rows: list[Tensor] = []
    tlen_rows: list[Tensor] = []
    lang_rows: list[int] = []
    flen_rows: list[int] = []
    sources: list[str] = []

    n = len(dataset.records)
    for start in range(0, n, batch_size):
        recs = dataset.records[start : start + batch_size]
        texts = [r.text for r in recs]
        lids = [r.lang_id for r in recs]
        t_out = text_encoder(texts, lids, device=device)
        mean_txt = masked_text_mean(t_out["tokens"], t_out["mask"]).detach().cpu()
        mean_rows.append(mean_txt)
        tlen_rows.append(t_out["lengths"].detach().cpu())
        lang_rows.extend(lids)
        flen_rows.extend([r.length if r.length > 0 else int(dataset[start + j]["length"]) for j, r in enumerate(recs)])
        sources.extend([r.source for r in recs])

    return {
        "mean_text": torch.cat(mean_rows, dim=0),
        "text_lengths": torch.cat(tlen_rows, dim=0),
        "lang_ids": torch.tensor(lang_rows, dtype=torch.long),
        "frame_lengths": torch.tensor(flen_rows, dtype=torch.long),
        "sources": sources,
    }


def train_duration(
    duration_head: DurationPredictor,
    text_encoder: FrozenTextEncoder,
    train_ds: MotionClipDataset,
    val_ds: MotionClipDataset,
    hp: dict[str, Any],
    *,
    device: torch.device,
    seed: int = 0,
    ckpt_dir: Path | None = None,
    log_fn: Callable[[dict[str, float], int], None] | None = None,
) -> dict[str, Any]:
    """Train duration predictor on pre-encoded frozen text features; select lowest macro val MAE."""
    dur_cfg = hp["duration"]
    tr_cfg = dur_cfg["train"]
    opt_cfg = hp["optim"]
    union_cfg = hp["union"]

    updates = int(tr_cfg["updates"])
    warmup = int(tr_cfg["warmup"])
    total_batch = int(tr_cfg["batch"])
    lr = float(tr_cfg["lr"])
    eval_every = int(tr_cfg.get("eval_every", 1000))

    duration_head = duration_head.to(device)
    text_encoder = text_encoder.to(device).eval()

    tr_cache = _precompute_duration_tensors(train_ds, text_encoder, device=device)
    va_cache = _precompute_duration_tensors(val_ds, text_encoder, device=device)

    tr_mean = tr_cache["mean_text"].to(device)
    tr_tlen = tr_cache["text_lengths"].to(device)
    tr_lang = tr_cache["lang_ids"].to(device)
    tr_flen = tr_cache["frame_lengths"].to(device)

    va_mean = va_cache["mean_text"].to(device)
    va_tlen = va_cache["text_lengths"].to(device)
    va_lang = va_cache["lang_ids"].to(device)
    va_flen = va_cache["frame_lengths"]
    va_sources = va_cache["sources"]

    # Source-balanced sampling probabilities matching union sampler exponent
    sources = sorted(train_ds.indices_by_source.keys())
    src_pools = [np.asarray(train_ds.indices_by_source[s], dtype=np.int64) for s in sources]
    counts = np.array([len(p) for p in src_pools], dtype=np.float64)
    probs = np.power(counts, float(union_cfg["sampler_exponent"]))
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed + 17)

    optimizer = build_adamw(
        [([duration_head], lr)],
        betas=tuple(opt_cfg["betas"]),
        eps=float(opt_cfg["eps"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        decay_bias_and_norm=bool(opt_cfg["decay_bias_and_norm"]),
    )
    all_params = [p for g in optimizer.param_groups for p in g["params"]]

    best_mae = math.inf
    best_step = 0
    best_state = copy.deepcopy(duration_head.state_dict())

    for step in range(updates):
        duration_head.train()
        factor = cosine_warmup_lr_factor(step, warmup, updates, float(opt_cfg["min_lr_fraction"]))
        set_optimizer_lr_scale(optimizer, factor)
        optimizer.zero_grad(set_to_none=True)

        if len(src_pools) == 1:
            pick = rng.integers(0, len(src_pools[0]), size=total_batch)
            idxs = src_pools[0][pick]
        else:
            src_c = rng.choice(len(src_pools), size=total_batch, p=probs)
            idxs = np.array([src_pools[s][int(rng.integers(0, len(src_pools[s])))] for s in src_c], dtype=np.int64)
        idx_t = torch.from_numpy(idxs).to(device=device, dtype=torch.long)

        loss, _ = duration_head.compute_loss(tr_mean[idx_t], tr_lang[idx_t], tr_tlen[idx_t], tr_flen[idx_t])
        loss.backward()
        clip_grad_norm_(all_params, float(opt_cfg["clip_global_norm"]))
        optimizer.step()
        tr_loss = float(loss.detach().item())

        cur_step = step + 1
        if (cur_step % eval_every == 0) or (cur_step == updates):
            duration_head.eval()
            with torch.no_grad():
                pf = duration_head.predict_frames(va_mean, va_lang, va_tlen).cpu()
            preds_by_src: dict[str, list[Tensor]] = {}
            targs_by_src: dict[str, list[Tensor]] = {}
            for i, src in enumerate(va_sources):
                preds_by_src.setdefault(src, []).append(pf[i : i + 1])
                targs_by_src.setdefault(src, []).append(va_flen[i : i + 1])
            val_diag: dict[str, float] = {}
            maes: list[float] = []
            for src in sorted(preds_by_src.keys()):
                d = DurationPredictor.diagnostics(
                    torch.cat(preds_by_src[src]),
                    torch.cat(targs_by_src[src]),
                    min_units=duration_head.min_units,
                    max_units=duration_head.max_units,
                )
                maes.append(d["mae_frames"])
                for k, v in d.items():
                    val_diag[f"{src}_{k}"] = v
            macro_mae = float(np.mean(maes)) if maes else float("inf")
            val_diag["macro_mae_frames"] = macro_mae
            if macro_mae < best_mae:
                best_mae = macro_mae
                best_step = cur_step
                best_state = copy.deepcopy(duration_head.state_dict())
                if ckpt_dir is not None:
                    atomic_torch_save({"step": cur_step, "val": val_diag, "duration": best_state}, ckpt_dir / "duration_best.pt")
            if log_fn is not None:
                log_fn({"train_dur_loss": tr_loss, **{f"val_{k}": v for k, v in val_diag.items()}}, cur_step)

    duration_head.load_state_dict(best_state, strict=True)
    duration_head.eval()
    duration_head.requires_grad_(False)
    return {"best_step": best_step, "best_val_macro_mae": best_mae}


@torch.no_grad()
def evaluate_duration(
    duration_head: DurationPredictor,
    text_encoder: FrozenTextEncoder,
    loader: DataLoader,
    *,
    device: torch.device,
) -> dict[str, float]:
    duration_head.eval()
    preds_by_src: dict[str, list[Tensor]] = {}
    targs_by_src: dict[str, list[Tensor]] = {}
    for batch in loader:
        b = batch.to(device)
        t_out = text_encoder(b.texts, b.lang_ids, device=device)
        mean_txt = masked_text_mean(t_out["tokens"], t_out["mask"])
        pf = duration_head.predict_frames(mean_txt, b.lang_ids, t_out["lengths"]).cpu()
        tf = b.lengths.cpu()
        for i, src in enumerate(b.sources):
            preds_by_src.setdefault(src, []).append(pf[i : i + 1])
            targs_by_src.setdefault(src, []).append(tf[i : i + 1])

    out: dict[str, float] = {}
    maes: list[float] = []
    for src in sorted(preds_by_src.keys()):
        p = torch.cat(preds_by_src[src])
        t = torch.cat(targs_by_src[src])
        d = DurationPredictor.diagnostics(p, t, min_units=duration_head.min_units, max_units=duration_head.max_units)
        maes.append(d["mae_frames"])
        for k, v in d.items():
            out[f"{src}_{k}"] = v
    out["macro_mae_frames"] = float(np.mean(maes)) if maes else float("inf")
    return out


# ---------------------------------------------------------------------------
# Stage 2.5: Fit Latent Standardizer on Clean Train Split (05_flow.md §1)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_latent_standardizer(
    codec: nn.Module,
    train_ds: MotionClipDataset,
    *,
    device: torch.device,
    microbatch: int = 16,
    multiple: int = 4,
    std_floor: float = 0.01,
    use_group_whitening: bool = False,
    whitening_shrinkage: float = 0.1,
) -> LatentStandardizer:
    """Encode clean train split once (mean posterior for VAE) and fit FP64 standardizer."""
    codec.eval()
    loader = _val_loader(train_ds, microbatch=microbatch, multiple=multiple)
    latents: list[Tensor] = []
    for batch in loader:
        b = batch.to(device)
        enc = codec.encode(b.poses, b.mask, sample_posterior=False)
        for i in range(b.poses.shape[0]):
            s_len = int(enc.token_mask[i].sum().item())
            if s_len > 0:
                latents.append(enc.mu[i, :s_len].detach().cpu())

    stdz = LatentStandardizer(
        dim=int(codec.latent_dim),  # type: ignore[arg-type]
        std_floor=std_floor,
        use_group_whitening=use_group_whitening,
        whitening_shrinkage=whitening_shrinkage,
        z_slices=getattr(codec, "z_slices", None),
    )
    stdz.fit_from_latents(latents, encoder_sha256=model_weights_sha256(codec))
    return stdz


# ---------------------------------------------------------------------------
# Stage 3A: Flow Matching F0 & REPA F1 (05_flow.md §3–4)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _precompute_flow_split(
    dataset: MotionClipDataset,
    codec: nn.Module,
    standardizer: LatentStandardizer,
    text_encoder: FrozenTextEncoder,
    device: torch.device,
    *,
    batch_size: int = 32,
    multiple: int = 4,
) -> dict[str, Any]:
    """Pre-encode frozen standardized latents + frozen text tokens into compact FP16 host RAM."""
    codec.eval()
    text_encoder.eval()
    y_list: list[Tensor] = []
    txt_list: list[Tensor] = []
    lang_list: list[int] = []

    n = len(dataset)
    for start in range(0, n, batch_size):
        items = [dataset[i] for i in range(start, min(n, start + batch_size))]
        b = collate_motion_clips(items, multiple=multiple).to(device)
        enc = codec.encode(b.poses, b.mask, sample_posterior=False)
        y = standardizer.transform(enc.mu, enc.token_mask)
        t_out = text_encoder(b.texts, b.lang_ids, device=device)
        for i in range(len(items)):
            s_i = int(enc.token_mask[i].sum().item())
            l_i = int(t_out["lengths"][i].item())
            y_list.append(y[i, :s_i].detach().cpu().half())
            txt_list.append(t_out["tokens"][i, :l_i].detach().cpu().half())
            lang_list.append(int(b.lang_ids[i].item()))

    return {"y": y_list, "text": txt_list, "lang_ids": lang_list}


def _collate_cached_flow_indices(
    indices: Sequence[int],
    cache: dict[str, Any],
    dataset: MotionClipDataset,
    device: torch.device,
    *,
    need_teachers: bool = False,
    teacher_bundle: TeacherBundle | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, dict[str, Tensor] | None, Tensor | None]:
    bsz = len(indices)
    ys = [cache["y"][i] for i in indices]
    txts = [cache["text"][i] for i in indices]
    lids = [cache["lang_ids"][i] for i in indices]

    max_s = max(int(t.shape[0]) for t in ys)
    d_lat = int(ys[0].shape[-1])
    max_l = max(int(t.shape[0]) for t in txts)
    d_txt = int(txts[0].shape[-1])

    y_buf = torch.zeros((bsz, max_s, d_lat), dtype=torch.float32)
    m_buf = torch.zeros((bsz, max_s), dtype=torch.bool)
    t_buf = torch.zeros((bsz, max_l, d_txt), dtype=torch.float32)
    tm_buf = torch.zeros((bsz, max_l), dtype=torch.bool)

    for b_i, (yb, tb) in enumerate(zip(ys, txts, strict=True)):
        s_i = yb.shape[0]
        l_i = tb.shape[0]
        y_buf[b_i, :s_i] = yb.float()
        m_buf[b_i, :s_i] = True
        t_buf[b_i, :l_i] = tb.float()
        tm_buf[b_i, :l_i] = True

    lang_t = torch.tensor(lids, dtype=torch.long)

    t_feats: dict[str, Tensor] | None = None
    t_valid: Tensor | None = None
    if need_teachers:
        items = [dataset[i] for i in indices]
        mb = collate_motion_clips(items, multiple=4)
        t_feats, t_valid = _resolve_teacher_feats(mb.to(device), teacher_bundle, device)

    return (
        y_buf.to(device, non_blocking=True),
        m_buf.to(device, non_blocking=True),
        t_buf.to(device, non_blocking=True),
        tm_buf.to(device, non_blocking=True),
        lang_t.to(device, non_blocking=True),
        t_feats,
        t_valid,
    )


def train_flow(
    flow: LatentFlowDiT,
    codec: nn.Module,
    standardizer: LatentStandardizer,
    text_encoder: FrozenTextEncoder,
    train_ds: MotionClipDataset,
    val_ds: MotionClipDataset,
    hp: dict[str, Any],
    *,
    device: torch.device,
    seed: int = 0,
    ckpt_dir: Path | None = None,
    repa_heads: REPAHeads | None = None,
    teacher_bundle: TeacherBundle | None = None,
    teacher_stats: TeacherFeatureStats | None = None,
    log_fn: Callable[[dict[str, float], int], None] | None = None,
) -> dict[str, Any]:
    """Train LatentFlowDiT with frozen pre-encoded latents & text (F0 pure FM, or F1 with REPA)."""
    flow_cfg = hp["flow"]
    tr_cfg = flow_cfg["train"]
    repa_cfg = flow_cfg["repa"]
    opt_cfg = hp["optim"]
    union_cfg = hp["union"]
    precision = str(hp.get("precision", "bf16"))

    updates = int(tr_cfg["updates"])
    warmup = int(tr_cfg["warmup"])
    total_batch = int(tr_cfg["batch"])
    microbatch = int(tr_cfg["microbatch"])
    accum_steps = max(1, (total_batch + microbatch - 1) // microbatch)
    lr = float(tr_cfg["lr"])
    eval_every = int(tr_cfg.get("eval_every", 2000))
    prediction = str(flow_cfg.get("prediction", "velocity"))
    source_std = float(flow_cfg.get("source_std", 1.0))
    text_drop = float(flow_cfg.get("text_drop", 0.1))

    codec = codec.to(device).eval()
    codec.requires_grad_(False)
    standardizer = standardizer.to(device)
    text_encoder = text_encoder.to(device).eval()
    flow = flow.to(device)

    # Pre-encode frozen latents + frozen mBART tokens once for ~3-5x faster Flow training
    tr_cache = _precompute_flow_split(
        train_ds, codec, standardizer, text_encoder, device,
        batch_size=max(32, microbatch), multiple=int(union_cfg["multiple"]),
    )
    va_cache = _precompute_flow_split(
        val_ds, codec, standardizer, text_encoder, device,
        batch_size=max(32, microbatch), multiple=int(union_cfg["multiple"]),
    )

    trainable: list[nn.Module] = [flow]
    use_repa = bool(repa_cfg.get("enabled", False)) and repa_heads is not None and repa_heads.enabled
    if use_repa and repa_heads is not None:
        repa_heads = repa_heads.to(device)
        trainable.append(repa_heads)

    ema = ModelEMA(flow, decay=float(flow_cfg.get("ema_decay", 0.9999)))
    optimizer = build_adamw(
        [(trainable, lr)],
        betas=tuple(opt_cfg["betas"]),
        eps=float(opt_cfg["eps"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        decay_bias_and_norm=bool(opt_cfg["decay_bias_and_norm"]),
    )
    all_params = [p for g in optimizer.param_groups for p in g["params"]]

    sampler = UnionBucketBatchSampler(
        train_ds,
        batch_size=microbatch,
        sampler_exponent=float(union_cfg["sampler_exponent"]),
        bucket_ends=union_cfg["bucket_ends"],
        seed=seed + 29,
    )

    def _idx_stream():
        while True:
            for idxs in sampler:
                yield idxs

    idx_iter = _idx_stream()

    best_val = math.inf
    best_step = 0
    best_ema_state = copy.deepcopy(ema.state_dict())
    best_flow = best_heads = None
    patience = int(tr_cfg.get("patience", 0))
    stale = 0
    trajectory_weight = float(flow_cfg.get("trajectory_weight", 0.0))

    for step in range(updates):
        for mod in trainable:
            mod.train()
        factor = cosine_warmup_lr_factor(step, warmup, updates, float(opt_cfg["min_lr_fraction"]))
        set_optimizer_lr_scale(optimizer, factor)
        optimizer.zero_grad(set_to_none=True)

        repa_w = (
            repa_lambda_schedule(
                step,
                updates,
                weight=float(repa_cfg["weight"]),
                decay_from=float(repa_cfg["decay_from"]),
                end=float(repa_cfg["end"]),
            )
            if use_repa
            else 0.0
        )

        m_loss = 0.0
        m_fm = 0.0
        m_repa = 0.0
        m_trajectory = 0.0
        for _ in range(accum_steps):
            idxs = next(idx_iter)
            y, tok_mask, txt_tok, txt_mask, lang_ids, t_feats, t_valid = _collate_cached_flow_indices(
                idxs, tr_cache, train_ds, device,
                need_teachers=(repa_w > 0.0), teacher_bundle=teacher_bundle,
            )

            with autocast_context(device, precision):
                res = compute_flow_step(
                    flow,
                    y,
                    tok_mask,
                    txt_tok,
                    txt_mask,
                    lang_ids,
                    prediction=prediction,
                    source_std=source_std,
                    text_drop_prob=text_drop,
                    repa_heads=repa_heads if repa_w > 0.0 else None,
                    repa_layer=int(repa_cfg.get("layer", 3)),
                    repa_weight=repa_w,
                    trajectory_weight=trajectory_weight,
                    teacher_feats=t_feats,
                    teacher_stats=teacher_stats,
                    teacher_valid=t_valid,
                )
            (res["loss"] / float(accum_steps)).backward()
            m_loss += float(res["loss"].detach().item()) / accum_steps
            m_fm += float(res["l_fm"].detach().item()) / accum_steps
            if "l_trajectory" in res:
                m_trajectory += float(res["l_trajectory"].detach()) / accum_steps
            if "l_repa" in res:
                m_repa += float(res["l_repa"].detach().item()) / accum_steps

        clip_grad_norm_(all_params, float(opt_cfg["clip_global_norm"]))
        optimizer.step()
        ema.update(flow)

        cur_step = step + 1
        if (cur_step % eval_every == 0) or (cur_step == updates):
            ema.module.eval()
            gen = torch.Generator(device=device).manual_seed(seed + 999)
            va_sum = 0.0
            with torch.no_grad():
                n_val = len(val_ds)
                for st in range(0, n_val, microbatch):
                    v_idxs = list(range(st, min(n_val, st + microbatch)))
                    vy, vm, vt, vtm, vl, _, _ = _collate_cached_flow_indices(
                        v_idxs, va_cache, val_ds, device, need_teachers=False
                    )
                    vres = compute_flow_step(
                        ema.module, vy, vm, vt, vtm, vl,
                        prediction=prediction, source_std=source_std, text_drop_prob=0.0, generator=gen,
                    )
                    va_sum += float(vres["l_fm"].item()) * len(v_idxs)
            val_fm = va_sum / n_val if n_val else math.inf
            if val_fm < best_val:
                best_val = val_fm
                best_step = cur_step
                best_ema_state = copy.deepcopy(ema.state_dict())
                best_flow = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
                best_heads = copy.deepcopy(repa_heads.state_dict()) if use_repa else None
                stale = 0
                if ckpt_dir is not None:
                    atomic_torch_save(
                        {"step": cur_step, "val_fm": val_fm, "flow": best_flow, "ema": best_ema_state, "repa_heads": best_heads},
                        ckpt_dir / "flow_best.pt",
                    )
            else:
                stale += 1
            if log_fn is not None:
                log_fn(
                    {
                        "train_loss": m_loss,
                        "train_fm": m_fm,
                        "train_repa": m_repa,
                        "train_trajectory": m_trajectory,
                        "val_fm": val_fm,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                    },
                    cur_step,
                )

            if patience > 0 and stale >= patience:
                break

    if best_flow is None:
        raise RuntimeError("No finite validation loss for flow selection")
    # REPA-E must resume the same raw model and projection as the selected EMA.
    flow.load_state_dict(best_flow)
    if best_heads is not None:
        repa_heads.load_state_dict(best_heads)
    ema.load_state_dict(best_ema_state)
    return {"best_step": best_step, "best_val_fm": best_val, "ema": ema}


@torch.no_grad()
def evaluate_flow_fm(
    flow: LatentFlowDiT,
    codec: nn.Module,
    standardizer: LatentStandardizer,
    text_encoder: FrozenTextEncoder,
    loader: DataLoader,
    *,
    device: torch.device,
    prediction: str = "velocity",
    source_std: float = 1.0,
    seed: int = 0,
) -> float:
    flow.eval()
    codec.eval()
    gen = torch.Generator(device=device).manual_seed(seed + 999)
    vals: list[float] = []
    for batch in loader:
        b = batch.to(device)
        enc = codec.encode(b.poses, b.mask, sample_posterior=False)
        y = standardizer.transform(enc.mu, enc.token_mask)
        t_out = text_encoder(b.texts, b.lang_ids, device=device)
        res = compute_flow_step(
            flow,
            y,
            enc.token_mask,
            t_out["tokens"],
            t_out["mask"],
            b.lang_ids,
            prediction=prediction,
            source_std=source_std,
            text_drop_prob=0.0,
            generator=gen,
        )
        vals.extend([float(res["l_fm"].item())] * len(b.texts))
    return float(np.mean(vals)) if vals else float("inf")


# ---------------------------------------------------------------------------
# Stage 3B: REPA-E Joint Adaptation with Drift Monitor & Rollback (05_flow.md §4)
# ---------------------------------------------------------------------------


def _split_codec_encoder_decoder_params(
    codec: nn.Module,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    """Partition ALL codec parameters (including top-level nn.Parameters) into encoder vs decoder."""
    enc_params: list[tuple[str, nn.Parameter]] = []
    dec_params: list[tuple[str, nn.Parameter]] = []
    for name, param in codec.named_parameters():
        if name.startswith(("dec_", "readout")):
            dec_params.append((name, param))
        else:
            enc_params.append((name, param))
    return enc_params, dec_params


@torch.no_grad()
def _measure_latent_drift(
    codec: nn.Module,
    ref_stdz: LatentStandardizer,
    val_loader: DataLoader,
    device: torch.device,
    *,
    mean_thresh: float = 0.25,
    std_bounds: tuple[float, float] = (0.8, 1.25),
) -> dict[str, float]:
    codec.eval()
    chunks: list[Tensor] = []
    for batch in val_loader:
        b = batch.to(device)
        enc = codec.encode(b.poses, b.mask, sample_posterior=False)
        valid = enc.mu[enc.token_mask.to(torch.bool)].detach().float().cpu()
        if valid.numel() > 0:
            chunks.append(valid)
    if not chunks:
        return {"max_mean_shift": 0.0, "violating_frac": 0.0}
    mat = torch.cat(chunks, dim=0)
    cur_mean = mat.mean(dim=0)
    cur_std = mat.std(dim=0, unbiased=False)
    ref_mean = ref_stdz.mean.detach().cpu().float()
    ref_scale = ref_stdz.scale.detach().cpu().float().clamp_min(1e-6)
    mean_shift = (cur_mean - ref_mean).abs() / ref_scale
    std_ratio = cur_std / ref_scale
    bad = (mean_shift > mean_thresh) | (std_ratio < std_bounds[0]) | (std_ratio > std_bounds[1])
    return {
        "max_mean_shift": float(mean_shift.max().item()),
        "min_std_ratio": float(std_ratio.min().item()),
        "max_std_ratio": float(std_ratio.max().item()),
        "violating_frac": float(bad.float().mean().item()),
    }


def train_repa_e_joint(
    codec: nn.Module,
    flow: LatentFlowDiT,
    repa_heads: REPAHeads,
    standardizer: LatentStandardizer,
    rec_loss_fn: CodecReconstructionLoss,
    text_encoder: FrozenTextEncoder,
    train_ds: MotionClipDataset,
    val_ds: MotionClipDataset,
    hp: dict[str, Any],
    *,
    device: torch.device,
    seed: int = 0,
    ema: ModelEMA | None = None,
    guidance_loss: PartGuidanceLoss | None = None,
    teacher_bundle: TeacherBundle | None = None,
    teacher_stats: TeacherFeatureStats | None = None,
    log_fn: Callable[[dict[str, float], int], None] | None = None,
) -> dict[str, Any]:
    """Phase F2 REPA-E joint adaptation with fixed F0 stats (or mask-aware BN) and drift rollback."""
    flow_cfg = hp["flow"]
    j_cfg = flow_cfg["joint"]
    repa_cfg = flow_cfg["repa"]
    opt_cfg = hp["optim"]
    union_cfg = hp["union"]
    codec_cfg = hp["codec"]
    precision = str(hp.get("precision", "bf16"))

    updates = int(j_cfg["updates"])
    warmup = int(j_cfg["warmup"])
    total_batch = int(flow_cfg["train"]["batch"])
    microbatch = int(flow_cfg["train"]["microbatch"])
    accum_steps = max(1, (total_batch + microbatch - 1) // microbatch)
    repa_weight = float(repa_cfg.get("weight", 0.05))
    repa_layer = int(repa_cfg.get("layer", 3))
    stop_fm = bool(j_cfg.get("stop_fm_at_encoder", True))
    use_bn = bool(j_cfg.get("use_mask_bn", False))

    codec = codec.to(device)
    codec.requires_grad_(True)
    flow = flow.to(device)
    repa_heads = repa_heads.to(device)
    standardizer = standardizer.to(device)
    rec_loss_fn = rec_loss_fn.to(device)
    text_encoder = text_encoder.to(device).eval()

    mask_bn: MaskAwareLatentBatchNorm | None = None
    if use_bn:
        mask_bn = MaskAwareLatentBatchNorm(int(codec.latent_dim)).to(device)  # type: ignore[arg-type]
        mask_bn.init_from_standardizer(standardizer)

    if ema is None:
        ema = ModelEMA(flow, decay=float(flow_cfg.get("ema_decay", 0.9999)))

    enc_nparams, dec_nparams = _split_codec_encoder_decoder_params(codec)
    flow_mods: list[nn.Module] = [flow, repa_heads]
    norm_sources: list[nn.Module] = [codec, flow, repa_heads]
    if guidance_loss is not None and guidance_loss.enabled:
        guidance_loss = guidance_loss.to(device)
        enc_nparams = enc_nparams + list(guidance_loss.named_parameters())
        norm_sources.append(guidance_loss)
    flow_nparams = [(n, p) for m in flow_mods for n, p in m.named_parameters()]
    norm_ids = _collect_norm_param_ids(norm_sources)

    enc_lr = float(j_cfg["encoder_lr"])
    dec_lr = float(j_cfg["decoder_lr"])
    flow_lr = float(j_cfg["flow_lr"])

    def _make_opt(e_lr: float) -> torch.optim.AdamW:
        return build_adamw_from_named_params(
            [(enc_nparams, e_lr), (dec_nparams, dec_lr), (flow_nparams, flow_lr)],
            norm_param_ids=norm_ids,
            betas=tuple(opt_cfg["betas"]),
            eps=float(opt_cfg["eps"]),
            weight_decay=float(opt_cfg["weight_decay"]),
            decay_bias_and_norm=bool(opt_cfg["decay_bias_and_norm"]),
        )

    optimizer = _make_opt(enc_lr)
    all_params = [p for g in optimizer.param_groups for p in g["params"]]

    stream = _infinite_batches(
        train_ds,
        microbatch,
        sampler_exponent=float(union_cfg["sampler_exponent"]),
        bucket_ends=union_cfg["bucket_ends"],
        multiple=int(union_cfg["multiple"]),
        seed=seed + 53,
    )
    v_loader = _val_loader(val_ds, microbatch, multiple=int(union_cfg["multiple"]))

    drift_interval = int(j_cfg.get("drift_check_interval", 500))
    drift_mean_th = float(j_cfg.get("drift_mean_thresh", 0.25))
    drift_std_b = tuple(float(v) for v in j_cfg.get("drift_std_bounds", (0.8, 1.25)))
    drift_frac_th = float(j_cfg.get("drift_channel_frac", 0.10))
    drift_patience = int(j_cfg.get("drift_patience", 2))
    bn_freeze_step = int(float(j_cfg.get("bn_freeze_fraction", 0.80)) * updates)

    tracked = {"codec": codec, "flow": flow, "ema": ema, "repa": repa_heads}
    if mask_bn is not None:
        tracked["normalization"] = mask_bn
    if guidance_loss is not None:
        tracked["guide"] = guidance_loss

    def snapshot():
        return {name: copy.deepcopy(module.state_dict()) for name, module in tracked.items()}

    stable_snap = snapshot()
    consecutive_drift = 0
    rollbacks = 0
    beta_kl = float(codec_cfg.get("beta_kl", 0.0))
    guide_lam = float(codec_cfg["guide"]["weight"]) if (guidance_loss is not None and guidance_loss.enabled) else 0.0

    for step in range(updates):
        codec.train()
        flow.train()
        repa_heads.train()
        if mask_bn is not None:
            mask_bn.update_stats = step < bn_freeze_step

        factor = cosine_warmup_lr_factor(step, warmup, updates, float(opt_cfg["min_lr_fraction"]))
        set_optimizer_lr_scale(optimizer, factor)
        optimizer.zero_grad(set_to_none=True)

        m_fm = m_rep = m_rec = 0.0
        for _ in range(accum_steps):
            batch, _ = next(stream)
            b = batch.to(device)
            with torch.no_grad():
                t_out = text_encoder(b.texts, b.lang_ids, device=device)
                t_feats, t_valid = _resolve_teacher_feats(b, teacher_bundle, device)
            if t_feats is None:
                raise RuntimeError("REPA-E joint stage requires teacher features")

            with autocast_context(device, precision):
                c_out = codec(b.poses, b.mask)
                rec_dict = rec_loss_fn(c_out.recon, b.poses, b.mask)
                if mask_bn is not None:
                    y_live = mask_bn(c_out.enc.mu, c_out.enc.token_mask)
                else:
                    y_live = standardizer.transform(c_out.enc.mu, c_out.enc.token_mask)

                f_out = compute_repa_e_flow_losses(
                    flow,
                    repa_heads,
                    y_live,
                    c_out.enc.token_mask,
                    t_out["tokens"],
                    t_out["mask"],
                    b.lang_ids,
                    t_feats,
                    prediction=str(flow_cfg.get("prediction", "velocity")),
                    source_std=float(flow_cfg.get("source_std", 1.0)),
                    text_drop_prob=float(flow_cfg.get("text_drop", 0.1)),
                    repa_layer=repa_layer,
                    stop_fm_at_encoder=stop_fm,
                    teacher_stats=teacher_stats,
                    teacher_valid=t_valid,
                )
                total = f_out["l_fm"] + repa_weight * f_out["l_repa"] + rec_dict["loss"]
                if beta_kl > 0.0 and c_out.enc.kl_loss is not None:
                    total = total + beta_kl * c_out.enc.kl_loss
                if guide_lam > 0.0 and guidance_loss is not None and guidance_loss.enabled:
                    g_out = guidance_loss(
                        c_out.enc.z_parts,
                        t_feats,
                        c_out.enc.token_mask,
                        teacher_stats=teacher_stats,
                        teacher_valid=t_valid,
                    )
                    total = total + guide_lam * g_out["loss"]

            (total / float(accum_steps)).backward()
            m_fm += float(f_out["l_fm"].detach().item()) / accum_steps
            m_rep += float(f_out["l_repa"].detach().item()) / accum_steps
            m_rec += float(rec_dict["loss"].detach().item()) / accum_steps

        clip_grad_norm_(all_params, float(opt_cfg["clip_global_norm"]))
        optimizer.step()
        ema.update(flow)

        cur_step = step + 1
        if drift_interval > 0 and (cur_step % drift_interval == 0):
            drift = _measure_latent_drift(
                codec, standardizer, v_loader, device, mean_thresh=drift_mean_th, std_bounds=drift_std_b
            )
            if drift["violating_frac"] > drift_frac_th:
                consecutive_drift += 1
                if consecutive_drift >= drift_patience:
                    # Rollback to stable snapshot & halve encoder LR (05_flow.md §4)
                    for name, module in tracked.items():
                        module.load_state_dict(stable_snap[name])
                    enc_lr *= 0.5
                    optimizer = _make_opt(enc_lr)
                    all_params = [p for g in optimizer.param_groups for p in g["params"]]
                    consecutive_drift = 0
                    rollbacks += 1
            else:
                consecutive_drift = 0
                stable_snap = snapshot()
            if log_fn is not None:
                log_fn({"train_fm": m_fm, "train_repa": m_rep, "train_rec": m_rec, **drift, "rollbacks": float(rollbacks)}, cur_step)

    return {"rollbacks": rollbacks, "final_encoder_lr": enc_lr, "ema": ema, "mask_bn": mask_bn}


# ---------------------------------------------------------------------------
# Stage 3C: Decoder Flow-Error Fine-Tuning (05_flow.md §4 auxiliary experiment)
# ---------------------------------------------------------------------------


def finetune_decoder_flow_error(
    codec: nn.Module,
    ema_flow: LatentFlowDiT,
    standardizer: LatentStandardizer,
    rec_loss_fn: CodecReconstructionLoss,
    text_encoder: FrozenTextEncoder,
    train_ds: MotionClipDataset,
    hp: dict[str, Any],
    *,
    device: torch.device,
    seed: int = 0,
    log_fn: Callable[[dict[str, float], int], None] | None = None,
) -> dict[str, float]:
    """Fine-tune ONLY the decoder on 0.8*L_rec(D(z), x) + 0.2*L_rec(D(a*y_hat + m), x), t in [0.60, 0.95]."""
    ft_cfg = hp["flow"]["decoder_ft"]
    opt_cfg = hp["optim"]
    union_cfg = hp["union"]
    flow_cfg = hp["flow"]
    precision = str(hp.get("precision", "bf16"))

    updates = int(ft_cfg.get("updates", 3000))
    lr = float(ft_cfg.get("lr", 5e-5))
    t_min = float(ft_cfg.get("t_min", 0.60))
    t_max = float(ft_cfg.get("t_max", 0.95))
    w_clean = float(ft_cfg.get("clean_weight", 0.8))
    w_flow = float(ft_cfg.get("flow_weight", 0.2))
    prediction = str(flow_cfg.get("prediction", "velocity"))
    source_std = float(flow_cfg.get("source_std", 1.0))

    codec = codec.to(device)
    enc_nparams, dec_nparams = _split_codec_encoder_decoder_params(codec)
    for _, p in enc_nparams:
        p.requires_grad_(False)
    for _, p in dec_nparams:
        p.requires_grad_(True)

    ema_flow = ema_flow.to(device).eval()
    ema_flow.requires_grad_(False)
    standardizer = standardizer.to(device)
    text_encoder = text_encoder.to(device).eval()
    rec_loss_fn = rec_loss_fn.to(device)

    optimizer = build_adamw_from_named_params(
        [(dec_nparams, lr)],
        norm_param_ids=_collect_norm_param_ids([codec]),
        betas=tuple(opt_cfg["betas"]),
        eps=float(opt_cfg["eps"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        decay_bias_and_norm=bool(opt_cfg["decay_bias_and_norm"]),
    )
    dec_params = [p for g in optimizer.param_groups for p in g["params"]]
    microbatch = int(hp["codec"]["train"]["microbatch"])
    stream = _infinite_batches(
        train_ds,
        microbatch,
        sampler_exponent=float(union_cfg["sampler_exponent"]),
        bucket_ends=union_cfg["bucket_ends"],
        multiple=int(union_cfg["multiple"]),
        seed=seed + 71,
    )

    last_loss = 0.0
    for step in range(updates):
        codec.eval()
        for name, child in codec.named_children():
            if name.startswith(("dec_", "readout")):
                child.train()
        batch, _ = next(stream)
        b = batch.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            enc = codec.encode(b.poses, b.mask, sample_posterior=False)
            y = standardizer.transform(enc.mu, enc.token_mask)
            bsz = y.shape[0]
            t = torch.empty(bsz, device=device, dtype=torch.float32).uniform_(t_min, t_max)
            x_t, _, _ = sample_flow_pair(y, enc.token_mask, source_std=source_std, t=t)
            t_out = text_encoder(b.texts, b.lang_ids, device=device)
            pred_f = ema_flow(
                x_t.to(dtype=ema_flow.in_proj.weight.dtype),
                t,
                t_out["tokens"],
                t_out["mask"],
                b.lang_ids,
                enc.token_mask,
            ).float()
            y_hat = (x_t + (1.0 - t.view(bsz, 1, 1)) * pred_f) if prediction == "velocity" else pred_f
            z_hat = standardizer.inverse(zero_pad(y_hat, enc.token_mask), enc.token_mask)

        with autocast_context(device, precision):
            rec_clean = rec_loss_fn(codec.decode(enc.mu.detach(), enc.token_mask), b.poses, b.mask)["loss"]
            rec_flow = rec_loss_fn(codec.decode(z_hat.detach(), enc.token_mask), b.poses, b.mask)["loss"]
            loss = w_clean * rec_clean + w_flow * rec_flow

        loss.backward()
        clip_grad_norm_(dec_params, float(opt_cfg["clip_global_norm"]))
        optimizer.step()
        last_loss = float(loss.detach().item())
        if log_fn is not None and ((step + 1) % 200 == 0 or step + 1 == updates):
            log_fn({"dec_ft_loss": last_loss, "dec_ft_clean": float(rec_clean.item()), "dec_ft_flow": float(rec_flow.item())}, step + 1)

    return {"final_dec_ft_loss": last_loss}
