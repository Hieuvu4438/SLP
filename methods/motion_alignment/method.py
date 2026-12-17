"""Repository BaseMethod entrypoint for Motion Alignment (methods/motion_alignment).

Contract (slp.method.BaseMethod & docs/proposal11_motion_alignment/05_flow.md):
  - fit(train, val): trains codec (Stage 1), duration head (Stage 2), latent stats (Stage 2.5),
    and latent flow DiT (Stage 3A F0/F1, optional 3B F2 REPA-E, optional 3C decoder FT).
    Never accesses the test split and never computes reported benchmark metrics.
  - predict(inputs): uses ONLY frozen text encoder, duration head, EMA flow, inverse latent
    standardizer, and codec decoder. Requires no teacher checkpoints, no teacher cache,
    and no target poses.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from slp.data.base import Split
from slp.method import BaseMethod
from slp.tracking.run import RunContext

from .a4_latent_flow import (
    LatentFlowDiT,
    LatentStandardizer,
    MaskAwareLatentBatchNorm,
    REPAHeads,
    finetune_decoder_flow_error,
    fit_latent_standardizer,
    sample_flow_latents,
    train_codec,
    train_duration,
    train_flow,
    train_repa_e_joint,
)
from .a4_phase_planner import PhasePlanner, combine_trajectories
from .core.codec import (
    DirectIdentityCodec,
    DurationPredictor,
    PartedMotionCodec,
    SSLMaskedPredictor,
    build_codec,
)
from .core.data import (
    FrozenTextEncoder,
    MotionClipDataset,
    lang_to_id,
    load_soke_stats_tensors,
    load_union_splits,
    masked_text_mean,
)
from .core.geometry import CodecReconstructionLoss, DifferentiableSMPLXFK
from .core.optim import ModelEMA, atomic_torch_save
from .core.teachers import (
    MaDiSTeacher,
    MotionBERTTeacher,
    PartGuidanceLoss,
    ShardedTeacherCache,
    SigntokTextAlignmentLoss,
    TeacherBundle,
    TeacherFeatureStats,
    UniSignTeacher,
)
from .core.teachers.thmr import THMRTeacher

CHECKPOINT_VERSION = 1


class Method(BaseMethod):
    """Multi-part teacher-aligned motion codec + latent flow matching (BaseMethod)."""

    def __init__(self, cfg: dict, ctx: RunContext):
        super().__init__(cfg, ctx)
        hp = self.hparams
        req_dev = str(hp.get("device", "auto"))
        if req_dev == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(req_dev)
        self.precision = str(hp.get("precision", "bf16"))
        self.stats_dir = cfg.get("data", {}).get("stats") or hp["union"].get("stats")
        self._validate()

        # Inference components (populated by fit() or load())
        self.text_encoder: FrozenTextEncoder | None = None
        self.codec: nn.Module | None = None
        self.duration_head: DurationPredictor | None = None
        self.standardizer: LatentStandardizer | None = None
        self.mask_bn: MaskAwareLatentBatchNorm | None = None
        self.ema_flow: LatentFlowDiT | None = None
        self.planner: PhasePlanner | None = None
        self.ready: bool = False

    def _validate(self) -> None:
        hp = self.hparams
        if self.precision not in ("fp32", "bf16"):
            raise ValueError(f"method.precision must be 'fp32' or 'bf16', got {self.precision!r}")
        c = hp["codec"]
        if c["arch"] not in ("parted", "flat", "direct"):
            raise ValueError(f"Invalid codec.arch {c['arch']!r}")
        if c["kind"] not in ("ae", "vae"):
            raise ValueError(f"Invalid codec.kind {c['kind']!r}")
        if int(c["stride"]) not in (1, 2, 4):
            raise ValueError(f"Invalid codec.stride {c['stride']}")
        f = hp["flow"]
        if f["prediction"] not in ("velocity", "endpoint"):
            raise ValueError(f"Invalid flow.prediction {f['prediction']!r}")
        s = hp["sample"]
        if s["solver"] not in ("euler", "heun", "rk4") or int(s["steps"]) < 1:
            raise ValueError(f"Invalid sample solver/steps: {s}")
        if f["prediction"] == "endpoint" and s["solver"] != "euler":
            raise ValueError("Endpoint flow prediction requires sample.solver='euler'")

    def _build_text_encoder(self) -> FrozenTextEncoder:
        t_cfg = self.hparams["text"]
        return FrozenTextEncoder(
            backend=str(t_cfg.get("backend", "mbart")),
            pretrained=str(t_cfg.get("pretrained", "facebook/mbart-large-cc25")),
            revision=t_cfg.get("revision"),
            local_path=t_cfg.get("local_path"),
            max_tokens=int(t_cfg.get("max_tokens", 288)),
            byte_dim=int(t_cfg.get("byte_dim", 128)),
            languages=tuple(t_cfg.get("languages", ("de_DE", "zh_CN", "en_XX"))),
        )

    def _build_duration_head(self, text_dim: int) -> DurationPredictor:
        d_cfg = self.hparams["duration"]
        return DurationPredictor(
            text_dim=text_dim,
            lang_dim=int(d_cfg.get("lang_dim", 32)),
            num_langs=len(self.hparams["text"].get("languages", ("de_DE", "zh_CN", "en_XX"))),
            hidden=int(d_cfg.get("hidden", 256)),
            dropout=float(d_cfg.get("dropout", 0.1)),
            huber_beta=float(d_cfg.get("huber_beta", 0.2)),
            min_units=int(d_cfg.get("min_units", 10)),
            max_units=int(d_cfg.get("max_units", 100)),
        )

    def _build_flow(self, latent_dim: int, text_dim: int) -> LatentFlowDiT:
        f_cfg = self.hparams["flow"]
        return LatentFlowDiT(
            latent_dim=latent_dim,
            text_dim=text_dim,
            width=int(f_cfg.get("width", 512)),
            heads=int(f_cfg.get("heads", 8)),
            blocks=int(f_cfg.get("blocks", 10)),
            ffn_ratio=int(f_cfg.get("ffn_ratio", 4)),
            dropout=float(f_cfg.get("dropout", 0.0)),
            num_langs=len(self.hparams["text"].get("languages", ("de_DE", "zh_CN", "en_XX"))),
            shared_modulation=bool(f_cfg.get("shared_modulation", False)),
            phase_conditioning=bool(f_cfg.get("phase_conditioning", False)),
        )

    def _build_teachers_if_needed(
        self, fk: DifferentiableSMPLXFK | None
    ) -> tuple[TeacherBundle | None, ShardedTeacherCache | None, TeacherFeatureStats | None]:
        hp = self.hparams
        t_cfg = hp["teachers"]
        need_teachers = (
            bool(t_cfg.get("enabled", False))
            or bool(hp["codec"]["guide"].get("enabled", False))
            or bool(hp["flow"]["repa"].get("enabled", False))
            or bool(hp["flow"]["joint"].get("enabled", False))
        )
        if not need_teachers:
            return None, None, None

        cache_dir = hp.get("teacher_cache_dir")
        if cache_dir is not None:
            cache = ShardedTeacherCache(cache_dir, max_cached_shards=int(hp.get("cache_shards", 32)))
            cache.load()
            cache.validate_training_config(t_cfg)
            return None, cache, cache.stats

        control = str(t_cfg.get("control", "none"))
        is_rand = control == "random"
        r_seed = int(t_cfg.get("control_seed", 17))
        verify_sha = bool(t_cfg.get("verify_sha256", False))

        body_t = t_cfg.get("body_target")
        hand_t = t_cfg.get("hand_target")
        coord_t = t_cfg.get("coordination_target")

        madis = None
        if control == "swapped" or "madis" in (body_t, hand_t, coord_t):
            madis = MaDiSTeacher(
                None if is_rand else t_cfg.get("madis_file"),
                tap=str(t_cfg.get("madis_tap", "s2")),
                random_init=is_rand,
                random_seed=r_seed,
                verify_sha256=verify_sha,
            ).to(self.device)

        unisign = None
        if control == "swapped" or "unisign" in (body_t, hand_t, coord_t):
            unisign = UniSignTeacher(
                None if is_rand else t_cfg.get("unisign_file"),
                pool=int(t_cfg.get("unisign_pool", 2)),
                random_init=is_rand,
                random_seed=r_seed + 1,
                verify_sha256=verify_sha,
            ).to(self.device)

        motionbert = None
        if body_t == "motionbert":
            motionbert = MotionBERTTeacher(
                None if is_rand else t_cfg.get("motionbert_file"),
                pool=int(t_cfg.get("unisign_pool", 2)),
                random_init=is_rand,
                random_seed=r_seed + 2,
                verify_sha256=verify_sha,
            ).to(self.device)

        thmr = None
        if coord_t == "thmr":
            thmr = THMRTeacher(t_cfg["thmr_dir"], random_init=is_rand, random_seed=r_seed).to(self.device)
        bundle = TeacherBundle(
            thmr=thmr,
            madis=madis,
            unisign=unisign,
            motionbert=motionbert,
            fk=fk,
            body_target=body_t,
            hand_target=hand_t,
            coordination_target=coord_t,
            control=control,
        ).to(self.device)
        return bundle, None, None

    def _load_pose_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.stats_dir is not None and (Path(self.stats_dir) / "mean.pt").is_file():
            return load_soke_stats_tensors(self.stats_dir, device=self.device)
        return torch.zeros(133, device=self.device), torch.ones(133, device=self.device)

    def fit(self, train: Split, val: Split) -> None:
        hp = self.hparams
        init_model = hp.get("init_model")
        if init_model is not None:
            self.load(init_model)
            if hp.get("init_planner"):
                self.attach_planner(hp["init_planner"], **hp.get("planner", {}))
            return
        if hp.get("init_planner"):
            raise ValueError("init_planner applies to a frozen init_model only")
        seed = int(self.ctx.seed)
        debug_limit = hp.get("debug_limit")
        val_limit = hp.get("val_limit")

        # 1. Build datasets (single corpus or multilingual union)
        if bool(hp["union"].get("enabled", False)):
            names = tuple(hp["union"]["names"])
            train_splits = load_union_splits(names, "train")
            val_splits = load_union_splits(names, "val")
        else:
            train_splits = [train]
            val_splits = [val]

        # 2. Differentiable FK (if enabled in codec loss or required by teachers)
        loss_cfg = hp["codec"]["loss"]
        fk_enabled = bool(loss_cfg.get("fk_enabled", True))
        fk: DifferentiableSMPLXFK | None = None
        teacher_cfg = hp["teachers"]
        online = not hp.get("teacher_cache_dir") and (
            teacher_cfg.get("enabled") or hp["codec"]["guide"].get("enabled")
            or hp["flow"]["repa"].get("enabled") or hp["flow"]["joint"].get("enabled")
        )
        requires_fk = teacher_cfg.get("control") == "swapped" or any(
            teacher_cfg.get(key) in ("unisign", "thmr", "motionbert")
            for key in ("body_target", "hand_target", "coordination_target")
        )
        if fk_enabled or (online and requires_fk):
            fk = DifferentiableSMPLXFK(stats=self.stats_dir).to(self.device)

        teacher_bundle, teacher_cache, teacher_stats = self._build_teachers_if_needed(fk)
        total_train_clips = sum(len(sp.inputs) for sp in train_splits)
        preload = (total_train_clips <= 20000) and (debug_limit is None or int(debug_limit) <= 20000)
        train_ds = MotionClipDataset(
            train_splits,
            limit_per_split=debug_limit,
            teacher_cache=teacher_cache,
            preload_poses=bool(hp.get("preload_poses", preload)),
        )
        if teacher_cache is not None:
            missing = [r.key for r in train_ds.records if r.key not in teacher_cache.index]
            if missing:
                raise ValueError(f"Teacher cache misses {len(missing)} training clips, first: {missing[0]}")
        val_ds = MotionClipDataset(
            val_splits,
            limit_per_split=val_limit if val_limit is not None else debug_limit,
            teacher_cache=None,
            preload_poses=True,
        )

        # Compute online teacher stats on train if online teacher bundle is active without precomputed stats
        if teacher_bundle is not None and teacher_stats is None:
            teacher_stats = TeacherFeatureStats(std_floor=float(hp["teachers"].get("feature_std_floor", 1e-4)))
            n_stat = min(len(train_ds), 512)
            # Union records are concatenated by corpus. A prefix excludes entire languages.
            for idx in np.random.default_rng(seed).choice(len(train_ds), n_stat, replace=False):
                item = train_ds[idx]
                feats, ok = teacher_bundle.extract_clip(item["pose"].to(self.device))
                if ok:
                    for g, v in feats.items():
                        teacher_stats.update(g, v)
            teacher_stats.finalize()

        # 3. Text encoder
        self.text_encoder = self._build_text_encoder().to(self.device)
        text_dim = self.text_encoder.output_dim

        # 4. Stage 1: Codec
        self.codec = build_codec(hp["codec"]).to(self.device)
        mean_pose, std_pose = self._load_pose_stats()
        rec_loss_fn = CodecReconstructionLoss(
            mean_pose,
            std_pose,
            fk=fk if fk_enabled else None,
            regions=tuple(loss_cfg["regions"]),
            smooth_l1_beta=float(loss_cfg["smooth_l1_beta"]),
            delta_weight=float(loss_cfg["delta"]),
            accel_weight=float(loss_cfg["acceleration"]),
            chordal_weight=float(loss_cfg["chordal"]),
            body_fk_weight=float(loss_cfg["body_fk"]),
            hand_fk_weight=float(loss_cfg["hand_fk"]),
            wrist_rel_weight=float(loss_cfg["wrist_relations"]),
            palm_normal_weight=float(loss_cfg["palm_normal"]),
            fk_frames_per_clip=int(loss_cfg["fk_frames_per_clip"]),
            fk_chunk=int(loss_cfg["fk_chunk"]),
        ).to(self.device)

        teacher_dims: dict[str, int] = {}
        if teacher_bundle is not None:
            teacher_dims = teacher_bundle.target_dims
        elif teacher_stats is not None:
            teacher_dims = {k: int(v.numel()) for k, v in teacher_stats.mean.items()}

        guide_cfg = hp["codec"]["guide"]
        guidance_loss: PartGuidanceLoss | None = None
        if bool(guide_cfg.get("enabled", False)) and teacher_dims and isinstance(self.codec, PartedMotionCodec):
            guidance_loss = PartGuidanceLoss(
                z_dims=self.codec.z_dims_dict,
                teacher_dims=teacher_dims,
                group_weights=tuple(guide_cfg["groups"]),
                active_groups=tuple(guide_cfg["active_groups"]),
                margin_align=float(guide_cfg["margins"][0]),
                margin_rel=float(guide_cfg["margins"][1]),
                pairs_per_clip=int(guide_cfg["pairs_per_clip"]),
                coord_align_weight=float(guide_cfg.get("coord_align_weight", 0.0)),
            )

        ta_cfg = hp["codec"]["text_align"]
        text_align_loss: SigntokTextAlignmentLoss | None = None
        if bool(ta_cfg.get("enabled", False)):
            text_align_loss = SigntokTextAlignmentLoss(
                latent_dim=int(self.codec.latent_dim),  # type: ignore[arg-type]
                text_dim=text_dim,
                codec_stride=int(self.codec.stride),  # type: ignore[arg-type]
                sentence_weight=float(ta_cfg["sentence_weight"]),
                word_weight=float(ta_cfg["word_weight"]),
                temperature=float(ta_cfg["temperature"]),
                window_frames=int(ta_cfg["window_frames"]),
                window_stride=int(ta_cfg["window_stride"]),
                contrastive_words=bool(ta_cfg.get("contrastive_words", False)),
            )

        ssl_cfg = hp["codec"]["ssl_extra_view"]
        ssl_pred: SSLMaskedPredictor | None = None
        if bool(ssl_cfg.get("enabled", False)) and isinstance(self.codec, PartedMotionCodec):
            ssl_pred = SSLMaskedPredictor(
                width=self.codec.enc_width,
                heads=int(hp["codec"]["encoder"]["heads"]),
                target_mode=str(ssl_cfg.get("target_mode", "teacher")),
                teacher_dims=teacher_dims or None,
                ffn_ratio=int(hp["codec"]["ffn_ratio"]),
                dropout=float(hp["codec"]["dropout"]),
            )

        init_codec = hp.get("init_codec")
        if init_codec is not None:
            ck = torch.load(init_codec, map_location="cpu", weights_only=True)
            sd = ck["codec"] if isinstance(ck, dict) and "codec" in ck else ck
            self.codec.load_state_dict(sd, strict=True)
            if guidance_loss is not None and ck.get("guide") is not None:
                guidance_loss.load_state_dict(ck["guide"], strict=True)
        elif not isinstance(self.codec, DirectIdentityCodec):
            train_codec(
                self.codec,
                rec_loss_fn,
                train_ds,
                val_ds,
                hp,
                device=self.device,
                seed=seed,
                ckpt_dir=self.ctx.ckpt_dir,
                teacher_bundle=teacher_bundle,
                teacher_stats=teacher_stats,
                guidance_loss=guidance_loss,
                text_encoder=self.text_encoder,
                text_align_loss=text_align_loss,
                ssl_predictor=ssl_pred,
                log_fn=lambda m, st: self.ctx.log_metrics({f"codec/{k}": v for k, v in m.items()}, step=st),
            )

        # The cached geometry targets are only needed for codec/REPA losses.
        # Avoid loading entire teacher shards during duration and F0 preprocessing.
        if not (hp["flow"]["repa"]["enabled"] or hp["flow"]["joint"]["enabled"]):
            train_ds.teacher_cache = None
            teacher_cache = None

        # 5. Stage 2: Duration predictor (independent & frozen)
        self.duration_head = self._build_duration_head(text_dim).to(self.device)
        init_dur = hp.get("init_duration")
        if init_dur is not None:
            ck = torch.load(init_dur, map_location="cpu", weights_only=True)
            sd = ck["duration"] if isinstance(ck, dict) and "duration" in ck else ck
            self.duration_head.load_state_dict(sd, strict=True)
            self.duration_head.eval()
            self.duration_head.requires_grad_(False)
        else:
            train_duration(
                self.duration_head,
                self.text_encoder,
                train_ds,
                val_ds,
                hp,
                device=self.device,
                seed=seed,
                ckpt_dir=self.ctx.ckpt_dir,
                log_fn=lambda m, st: self.ctx.log_metrics({f"duration/{k}": v for k, v in m.items()}, step=st),
            )

        # 6. Stage 2.5: Latent standardization (clean train split, FP64)
        flow_cfg = hp["flow"]
        use_whiten = str(flow_cfg.get("normalization", "train_union_channel")) == "group_whitening"
        self.standardizer = fit_latent_standardizer(
            self.codec,
            train_ds,
            device=self.device,
            microbatch=int(flow_cfg["train"]["microbatch"]),
            multiple=int(hp["union"]["multiple"]),
            std_floor=float(flow_cfg.get("latent_std_floor", 0.01)),
            use_group_whitening=use_whiten,
            whitening_shrinkage=float(flow_cfg.get("whitening_shrinkage", 0.1)),
        ).to(self.device)

        # 7. Stage 3A: Flow Matching (F0 / F1 REPA)
        flow = self._build_flow(int(self.codec.latent_dim), text_dim).to(self.device)  # type: ignore[arg-type]
        repa_cfg = flow_cfg["repa"]
        repa_heads: REPAHeads | None = None
        if (bool(repa_cfg.get("enabled", False)) or bool(flow_cfg["joint"].get("enabled", False))) and teacher_dims:
            repa_heads = REPAHeads(
                flow_width=flow.width,
                teacher_dims=teacher_dims,
                group_weights=tuple(guide_cfg["groups"]),
                active_groups=tuple(guide_cfg["active_groups"]),
                time_ramp=float(repa_cfg.get("time_ramp", 0.25)),
                temporal=bool(repa_cfg.get("temporal", False)),
            ).to(self.device)

        init_flow = hp.get("init_flow")
        ema: ModelEMA
        if init_flow is not None:
            ck = torch.load(init_flow, map_location="cpu", weights_only=True)
            flow.load_state_dict(ck["flow"], strict=True)
            ema = ModelEMA(flow, decay=float(flow_cfg.get("ema_decay", 0.9999)))
            if "ema" in ck:
                ema.load_state_dict(ck["ema"])
            if repa_heads is not None and ck.get("repa_heads") is not None:
                repa_heads.load_state_dict(ck["repa_heads"], strict=True)
        else:
            f_res = train_flow(
                flow,
                self.codec,
                self.standardizer,
                self.text_encoder,
                train_ds,
                val_ds,
                hp,
                device=self.device,
                seed=seed,
                ckpt_dir=self.ctx.ckpt_dir,
                repa_heads=repa_heads,
                teacher_bundle=teacher_bundle,
                teacher_stats=teacher_stats,
                log_fn=lambda m, st: self.ctx.log_metrics({f"flow/{k}": v for k, v in m.items()}, step=st),
            )
            ema = f_res["ema"]

        # 8. Stage 3B: Optional REPA-E joint adaptation (F2)
        if bool(flow_cfg["joint"].get("enabled", False)):
            if repa_heads is None:
                raise RuntimeError("flow.joint.enabled=True requires active teachers for REPA-E heads")
            j_res = train_repa_e_joint(
                self.codec,
                flow,
                repa_heads,
                self.standardizer,
                rec_loss_fn,
                self.text_encoder,
                train_ds,
                val_ds,
                hp,
                device=self.device,
                seed=seed,
                ema=ema,
                guidance_loss=guidance_loss,
                teacher_bundle=teacher_bundle,
                teacher_stats=teacher_stats,
                log_fn=lambda m, st: self.ctx.log_metrics({f"repa_e/{k}": v for k, v in m.items()}, step=st),
            )
            ema = j_res["ema"]
            self.mask_bn = j_res["mask_bn"]

        # 9. Stage 3C: Optional decoder flow-error fine-tuning
        if bool(flow_cfg["decoder_ft"].get("enabled", False)) and not isinstance(self.codec, DirectIdentityCodec):
            finetune_decoder_flow_error(
                self.codec,
                ema.module,
                self.standardizer,
                rec_loss_fn,
                self.text_encoder,
                train_ds,
                hp,
                device=self.device,
                seed=seed,
                log_fn=lambda m, st: self.ctx.log_metrics({f"dec_ft/{k}": v for k, v in m.items()}, step=st),
            )

        # Finalize inference-only state (teachers, projectors, and pose caches discarded!)
        self.ema_flow = ema.module.to(self.device).eval()
        self.codec = self.codec.to(self.device).eval()
        self.codec.requires_grad_(False)
        self.duration_head = self.duration_head.to(self.device).eval()
        self.ready = True

    def attach_planner(self, path: str | Path, *, strength: float = 0.7, radius: int = 10) -> None:
        if not self.ready or self.standardizer is None or self.mask_bn is not None:
            raise ValueError("Planner requires a loaded model with fixed latent statistics")
        if not 0 <= strength <= 1 or radius < 0 or int(radius) != radius:
            raise ValueError("Invalid planner strength or radius")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["stats"] != self.standardizer.metadata:
            raise ValueError("Planner and flow were trained on different codec/statistics")
        self._load_planner(ckpt["planner"])
        self.hparams["planner"] = {"strength": strength, "radius": int(radius)}

    def _load_planner(self, weights: dict[str, torch.Tensor]) -> None:
        assert self.text_encoder is not None and self.codec is not None
        self.planner = PhasePlanner(self.text_encoder.output_dim, self.codec.latent_dim)
        self.planner.load_state_dict(weights, strict=True)
        self.planner.to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def _generate_batch(
        self,
        batch_inputs: Sequence[dict[str, Any]],
        *,
        sample_idx: int = 0,
        steps: int | None = None,
        solver: str | None = None,
        cfg_scale: float | None = None,
    ) -> list[np.ndarray]:
        assert self.text_encoder is not None
        assert self.duration_head is not None
        assert self.ema_flow is not None
        assert self.codec is not None
        assert self.standardizer is not None

        s_cfg = self.hparams["sample"]
        f_cfg = self.hparams["flow"]
        use_steps = int(s_cfg["steps"]) if steps is None else int(steps)
        use_solver = str(s_cfg["solver"]) if solver is None else str(solver)
        use_cfg = float(s_cfg["cfg"]) if cfg_scale is None else float(cfg_scale)
        prediction = str(f_cfg["prediction"])
        source_std = float(f_cfg["source_std"])
        stride = int(self.codec.stride)  # type: ignore[arg-type]

        texts = [str(item.get("text", "")) for item in batch_inputs]
        lang_ids = torch.tensor(
            [lang_to_id(item.get("lang"), item.get("src")) for item in batch_inputs],
            dtype=torch.long,
            device=self.device,
        )
        clip_ids = [
            f"{item.get('src', 'unknown')}:{item.get('name', i)}"
            for i, item in enumerate(batch_inputs)
        ]

        t_out = self.text_encoder(texts, lang_ids, device=self.device)
        mean_txt = masked_text_mean(t_out["tokens"], t_out["mask"])
        pred_frames = self.duration_head.predict_frames(mean_txt, lang_ids, t_out["lengths"])
        token_lengths = (pred_frames // stride).clamp_min(1)

        y_hat, token_mask, _stats = sample_flow_latents(
            self.ema_flow,
            t_out["tokens"],
            t_out["mask"],
            lang_ids,
            token_lengths,
            clip_ids=clip_ids,
            train_seed=int(self.ctx.seed),
            sample_idx=sample_idx,
            steps=use_steps,
            solver=use_solver,
            prediction=prediction,
            cfg=use_cfg,
            source_std=source_std,
        )
        if self.planner is not None:
            plan = self.planner(t_out["tokens"], t_out["mask"], lang_ids, token_mask)
            y_hat = combine_trajectories(y_hat, plan, token_mask, **self.hparams["planner"])
        if self.mask_bn is not None:
            z_hat = self.mask_bn.inverse(y_hat, token_mask)
        else:
            z_hat = self.standardizer.inverse(y_hat, token_mask)
        poses_norm = self.codec.decode(z_hat, token_mask).float().cpu().numpy()

        out: list[np.ndarray] = []
        for i in range(len(batch_inputs)):
            t_i = int(token_lengths[i].item()) * stride
            out.append(np.ascontiguousarray(poses_norm[i, :t_i], dtype=np.float32))
        return out

    @torch.no_grad()
    def predict(self, inputs: Sequence[dict[str, Any]]) -> list[np.ndarray]:
        """Generate normalized [T_hat, 133] sequences from text/lang/id inputs only."""
        if not self.ready:
            raise RuntimeError("Method must be fit() or load()ed before predict()")
        if not inputs:
            return []
        batch_size = max(1, int(self.hparams["flow"]["train"].get("microbatch", 8)))
        preds: list[np.ndarray] = []
        for start in range(0, len(inputs), batch_size):
            preds.extend(self._generate_batch(inputs[start : start + batch_size], sample_idx=0))
        return preds

    @torch.no_grad()
    def predict_multi(
        self,
        inputs: Sequence[dict[str, Any]],
        *,
        num_samples: int = 5,
    ) -> list[list[np.ndarray]]:
        """Generate ``num_samples`` independent seeded draws per input for diversity analysis."""
        if not self.ready:
            raise RuntimeError("Method must be fit() or load()ed before predict_multi()")
        per_draw = [
            self._generate_all_for_draw(inputs, sample_idx=k) for k in range(int(num_samples))
        ]
        return [[per_draw[k][i] for k in range(len(per_draw))] for i in range(len(inputs))]

    def _generate_all_for_draw(
        self, inputs: Sequence[dict[str, Any]], sample_idx: int
    ) -> list[np.ndarray]:
        batch_size = max(1, int(self.hparams["flow"]["train"].get("microbatch", 8)))
        preds: list[np.ndarray] = []
        for start in range(0, len(inputs), batch_size):
            preds.extend(self._generate_batch(inputs[start : start + batch_size], sample_idx=sample_idx))
        return preds

    def save(self) -> None:
        if not self.ready:
            return
        assert self.codec is not None
        assert self.duration_head is not None
        assert self.ema_flow is not None
        assert self.standardizer is not None
        assert self.text_encoder is not None
        payload: dict[str, Any] = {
            "version": CHECKPOINT_VERSION,
            "planner": None if self.planner is None else self.planner.state_dict(),
            "hparams": copy.deepcopy(self.hparams),
            "seed": int(self.ctx.seed),
            "text_dim": int(self.text_encoder.output_dim),
            "codec": self.codec.state_dict(),
            "duration": self.duration_head.state_dict(),
            "ema_flow": self.ema_flow.state_dict(),
            "standardizer": self.standardizer.state_dict(),
            "standardizer_meta": self.standardizer.metadata,
            "mask_bn": None if self.mask_bn is None else self.mask_bn.state_dict(),
        }
        if self.text_encoder.backend == "bytes":
            payload["text_bytes_state"] = self.text_encoder.state_dict()
        atomic_torch_save(payload, self.ctx.ckpt_dir / "model.pt")

    def load(self, ckpt_dir: str | Path) -> None:
        path = Path(ckpt_dir)
        ckpt_file = path if path.is_file() else (path / "model.pt")
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        if int(payload.get("version", 0)) != CHECKPOINT_VERSION:
            raise ValueError(f"Unsupported checkpoint version: {payload.get('version')}")

        self.hparams = copy.deepcopy(payload["hparams"])
        self.text_encoder = self._build_text_encoder().to(self.device)
        if "text_bytes_state" in payload and self.text_encoder.backend == "bytes":
            self.text_encoder.load_state_dict(payload["text_bytes_state"], strict=True)
        text_dim = int(payload["text_dim"])

        self.codec = build_codec(self.hparams["codec"]).to(self.device)
        self.codec.load_state_dict(payload["codec"], strict=True)
        self.codec.eval()
        self.codec.requires_grad_(False)

        self.duration_head = self._build_duration_head(text_dim).to(self.device)
        self.duration_head.load_state_dict(payload["duration"], strict=True)
        self.duration_head.eval()
        self.duration_head.requires_grad_(False)

        f_cfg = self.hparams["flow"]
        use_whiten = str(f_cfg.get("normalization", "train_union_channel")) == "group_whitening"
        self.standardizer = LatentStandardizer(
            dim=int(self.codec.latent_dim),  # type: ignore[arg-type]
            std_floor=float(f_cfg.get("latent_std_floor", 0.01)),
            use_group_whitening=use_whiten,
            whitening_shrinkage=float(f_cfg.get("whitening_shrinkage", 0.1)),
            z_slices=getattr(self.codec, "z_slices", None),
        ).to(self.device)
        self.standardizer.load_state_dict(payload["standardizer"], strict=True)
        self.standardizer.metadata = payload.get("standardizer_meta", {})

        if payload.get("mask_bn") is not None:
            self.mask_bn = MaskAwareLatentBatchNorm(int(self.codec.latent_dim)).to(self.device)  # type: ignore[arg-type]
            self.mask_bn.load_state_dict(payload["mask_bn"], strict=True)
            self.mask_bn.eval()
        else:
            self.mask_bn = None

        self.ema_flow = self._build_flow(int(self.codec.latent_dim), text_dim).to(self.device)  # type: ignore[arg-type]
        self.ema_flow.load_state_dict(payload["ema_flow"], strict=True)
        self.planner = None
        if payload.get("planner") is not None:
            self._load_planner(payload["planner"])
        self.ema_flow.eval()
        self.ema_flow.requires_grad_(False)
        self.ready = True
