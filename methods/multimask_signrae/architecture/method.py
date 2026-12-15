"""Multi-Mask SignRAE Method (BaseMethod): dataset-specific velocity CFM + Euler/Heun + CFG.

Key protocol guarantees (04_SSL_SLP_MultiMask_Integration.md §4, §7; 05 §7.4):
- Inherits from slp.method.BaseMethod for full repository conformance.
- Per-utterance latent noise is keyed by (seed, lang, name) — strictly independent of
  caption text so true vs shuffled caption tests share identical initial noise.
- CFG convention: v_uncond + s * (v_cond - v_uncond); s=1.0 is pure conditional (single pass).
- Supports Euler (SignRAE default, 5 steps) and Heun (10/25 steps for optional calibration).
- Strict v2 checkpoint provenance: records codec_sha256, teacher_sha256, stats_sha256,
  face_policy, mask_policy; refuses latent/stats mismatch on continuation or load.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from slp.method import BaseMethod

from .autoencoder import LatentSpace
from ..data_and_masking.data import (
    LatentDataset,
    Split,
    neutral_face_normalized,
    subset_indices,
    text_input,
    valid_frames,
)
from .dit import DurationHead, LatentDiT
from ..data_and_masking.layers import masked_mean
from .stages import (
    atomic_save,
    calibrate,
    encode_split,
    file_sha256,
    latent_stats,
    load_space,
    save_space,
    space_spec,
    train_autoencoder,
    train_jepa,
)
from ..data_and_masking.text import build_text_encoder
from ..data_and_masking.training import (
    RunContext,
    evaluate_loader,
    make_loader,
    make_optimizer,
    precision_context,
    train_stage,
)

CHECKPOINT_VERSION = 2
DIT_KEYS = ("width", "depth", "heads", "ff", "dropout", "text_mode", "max_frames")
TEXT_KEYS = ("backend", "model", "max_tokens", "byte_dim")


def training_pair(q: Tensor, noise: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """z_t = (1 - t) eps + t z and velocity target z - eps."""
    tt = t.view(-1, *([1] * (q.dim() - 1))).to(q.dtype)
    return (1.0 - tt) * noise + tt * q, q - noise


def euler_integrate(field: Callable[[Tensor, Tensor], Tensor], x: Tensor, steps: int,
                    valid: Tensor) -> Tensor:
    """Forward Euler integration on uniform [0, 1] grid (SignRAE default)."""
    keep = valid.unsqueeze(-1).to(x.dtype)
    grid = torch.linspace(0.0, 1.0, int(steps) + 1).tolist()
    for t0, t1 in zip(grid[:-1], grid[1:]):
        t = torch.full((len(x),), t0, device=x.device)
        x = x + (t1 - t0) * (field(x, t) * keep)
    return x * keep


def heun_integrate(field: Callable[[Tensor, Tensor], Tensor], x: Tensor, steps: int,
                   valid: Tensor) -> Tensor:
    """2nd-order Heun predictor-corrector integration on uniform [0, 1] grid."""
    keep = valid.unsqueeze(-1).to(x.dtype)
    grid = torch.linspace(0.0, 1.0, int(steps) + 1).tolist()
    for i, (t0, t1) in enumerate(zip(grid[:-1], grid[1:])):
        dt = t1 - t0
        t_cur = torch.full((len(x),), t0, device=x.device)
        v0 = field(x, t_cur) * keep
        x_pred = (x + dt * v0) * keep
        if i == len(grid) - 2:
            x = x_pred
        else:
            t_nxt = torch.full((len(x),), t1, device=x.device)
            v1 = field(x_pred, t_nxt) * keep
            x = (x + 0.5 * dt * (v0 + v1)) * keep
    return x * keep


class Generator(nn.Module):
    """Text encoder + velocity LatentDiT + DurationHead (EMA averages this module)."""

    def __init__(self, text: nn.Module, dit: LatentDiT, duration: DurationHead):
        super().__init__()
        self.text = text
        self.dit = dit
        self.duration = duration


class Method(BaseMethod):
    def __init__(self, cfg: dict, ctx: RunContext):
        super().__init__(cfg, ctx)
        hp = self.hparams
        requested = hp.get("device", "auto")
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu")
            if requested == "auto"
            else requested
        )
        self.precision = str(hp.get("precision", "bf16"))
        self.flow_cfg = hp["flow"]
        self.sampler = hp["sampler"]
        self.dit_args = {k: self.flow_cfg[k] for k in DIT_KEYS}
        self.text_args = {k: hp["text"][k] for k in TEXT_KEYS}
        self.text_finetune = bool(hp["text"].get("finetune", True))
        if self.dit_args["text_mode"] != "xattn":
            raise ValueError("Multi-Mask SignRAE requires DiT cross-attention (text_mode='xattn')")
        self.ready = False
        self.space: LatentSpace | None = None
        self.spec: dict | None = None
        self.gen: Generator | None = None
        self.provenance: dict[str, Any] = {}

    def _cache_latents(self, train: Split, val: Split, train_limit, val_limit,
                       *, train_indices=None, val_indices=None) -> dict:
        assert self.space is not None and self.spec is not None
        hp = self.hparams
        workers = int(hp.get("workers", 0))
        recalibrate = bool(hp["latent"]["recalibrate"])
        train_idx = list(train_indices) if train_indices is not None else subset_indices(len(train), train_limit)
        val_idx = list(val_indices) if val_indices is not None else subset_indices(len(val), val_limit)

        raw = encode_split(self.space, train, train_idx, self.device, workers)
        if recalibrate:
            mean, std = latent_stats(raw, train_idx, float(hp["latent"]["min_std"]))
            self.space.latent_mean.copy_(mean)
            self.space.latent_std.copy_(std)
        mean = self.space.latent_mean.cpu()
        std = self.space.latent_std.cpu()
        train_q = [((raw[i] - mean) / std) for i in train_idx]
        val_raw = encode_split(self.space, val, val_idx, self.device, workers)
        val_q = [((val_raw[i] - mean) / std) for i in val_idx]
        log_len = float(np.mean([math.log(len(q)) for q in train_q]))
        info = {
            "clips": len(train_q),
            "frames": int(sum(len(q) for q in train_q)),
            "std_min": float(std.min()),
            "std_max": float(std.max()),
            "mean_log_length": log_len,
            "recalibrated": bool(recalibrate),
        }
        ae_out = self.ctx.ckpt_dir / "ae.pt"
        save_space(
            self.space,
            self.spec,
            ae_out,
            extra={
                "calibration": info,
                "data": self.cfg.get("data", {}).get("name", "unknown"),
                **self.provenance,
            },
        )
        self.provenance["codec_sha256"] = file_sha256(ae_out)
        self.ctx.logger.info("Latent cache: %s", info)
        return {
            "train_q": train_q,
            "train_items": [train.inputs[i] for i in train_idx],
            "val_q": val_q,
            "val_items": [val.inputs[i] for i in val_idx],
            "log_len": log_len,
            "raw_train": raw,
            "raw_val": val_raw,
        }

    def _build_generator(self) -> Generator:
        assert self.space is not None
        text = build_text_encoder(self.text_args, finetune=self.text_finetune)
        args = {k: v for k, v in self.dit_args.items() if k != "text_mode"}
        dit = LatentDiT(self.space.latent_dim, text.output_dim, **args)
        return Generator(text, dit, DurationHead(text.output_dim)).to(self.device)

    def _drop_tokens(self, mask: Tensor) -> Tensor:
        p = float(self.flow_cfg["token_drop"])
        if p <= 0:
            return mask
        kept = mask & (torch.rand(mask.shape, device=mask.device) >= p)
        return torch.where(~kept.any(1, keepdim=True), mask, kept)

    def _flow_losses(self, batch, gen: Generator, rng: torch.Generator | None = None) -> dict:
        f = self.flow_cfg
        q, lengths = batch.values.float(), batch.lengths
        valid = valid_frames(lengths, q.shape[1])
        tokens, mask = gen.text(batch.texts, batch.languages)
        if rng is None:
            drop = torch.rand(len(q), device=q.device) < float(f["cond_drop"])
            mask = self._drop_tokens(mask)
        else:
            drop = torch.zeros(len(q), dtype=torch.bool, device=q.device)
        condition = gen.dit.condition(tokens, mask, batch.languages, drop)
        t = torch.rand(len(q), device=q.device, generator=rng)
        noise = torch.randn(q.shape, device=q.device, generator=rng)
        x_t, target = training_pair(q, noise, t)
        out = gen.dit(x_t, t, valid, condition).float()
        flow = masked_mean((out - target).square(), valid)
        log_t = gen.duration(tokens, mask, batch.languages)
        duration = F.l1_loss(log_t, lengths.float().log())
        return {
            "flow": flow,
            "log_duration": duration,
            "loss": flow + float(f["duration_weight"]) * duration,
            "valid_frames": valid.float().sum().detach(),
        }

    def _read_state(self, path: str | Path) -> dict:
        state = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
        ver = state.get("version")
        if ver not in (1, CHECKPOINT_VERSION):
            raise ValueError(f"Unsupported SignRAE flow checkpoint version {ver!r}")
        if state["dit_args"] != self.dit_args or state["text_args"] != self.text_args:
            raise ValueError("Checkpoint DiT or text encoder configuration differs from this run")
        if state.get("flow_prediction", "velocity") != "velocity":
            raise ValueError("Checkpoint is not a velocity flow model")
        return state

    def _load_flow_init(self, path: str | Path, gen: Generator) -> None:
        """Continue training in the exact same latent space & latent statistics (e.g. CSL stage2)."""
        assert self.space is not None and self.spec is not None
        state = self._read_state(path)
        if state["space_spec"] != self.spec:
            raise ValueError("Flow continuation requires identical latent space_spec")
        for key in ("latent_mean", "latent_std"):
            if not torch.allclose(state["space"][key].float(), getattr(self.space, key).cpu(), atol=1e-6):
                raise ValueError(f"Flow continuation requires identical latent statistics ({key})")
        gen.load_state_dict(state["generator"], strict=True)

    def _state(self, gen: Generator) -> dict:
        assert self.space is not None and self.spec is not None
        decoder_only = {
            k: v
            for k, v in self.space.state_dict().items()
            if not k.startswith(("encoder.", "compressor.", "provider."))
        }
        return {
            "version": CHECKPOINT_VERSION,
            "space_spec": self.spec,
            "space": decoder_only,
            "text_args": self.text_args,
            "dit_args": self.dit_args,
            "text_finetune": self.text_finetune,
            "flow_prediction": "velocity",
            "duration_args": {"token_count": False},
            "duration_bias": 0.0,
            "provenance": dict(self.provenance),
            "generator": gen.state_dict(),
        }

    def load_checkpoint(self, path: str | Path) -> None:
        self.ready = False
        state = self._read_state(path)
        spec = dict(state["space_spec"])
        spec.setdefault("face_policy", "full" if state.get("version") == 1 else "neutral")
        spec.setdefault("adapter", None)
        self.spec = spec
        self.space = LatentSpace(**spec)
        missing, unexpected = self.space.load_state_dict(state["space"], strict=False)
        allowed_prefixes = ("encoder.", "compressor.", "provider.")
        allowed_v1 = {"neutral_face", "decoder.neutral_face"} if state.get("version") == 1 else set()
        bad_missing = [
            k for k in missing if not k.startswith(allowed_prefixes) and k not in allowed_v1
        ]
        if unexpected or bad_missing:
            raise ValueError(f"Latent decoder state mismatch: missing={bad_missing}, unexpected={unexpected}")
        self.space.to(self.device).eval().requires_grad_(False)
        self.text_finetune = bool(state.get("text_finetune", True))
        self.gen = self._build_generator()
        self.gen.load_state_dict(state["generator"], strict=True)
        self.gen.eval().requires_grad_(False)
        self.provenance = dict(state.get("provenance", {}))
        self.ready = True

    def save(self) -> None:
        if self.gen is not None and self.space is not None:
            atomic_save(self._state(self.gen), self.ctx.ckpt_dir / "model.pt")

    def load(self, ckpt_dir) -> None:
        self.load_checkpoint(Path(ckpt_dir) / "model.pt")

    def fit(self, train: Split, val: Split, *, train_indices: list[int] | None = None,
            val_indices: list[int] | None = None, updates: int | None = None,
            patience: int | None = None, min_early_stop: int = 0) -> dict[str, Any]:
        """Fit dataset-specific velocity flow on frozen pretrained latent space.

        If ``init_ae`` is not configured (e.g. direct ``scripts/run.py`` invocation),
        automatically trains JEPA -> AE -> calibration first inside ``ctx.ckpt_dir``.
        """
        hp = self.hparams
        cfg = dict(self.flow_cfg)
        if updates is not None:
            cfg["updates"] = int(updates)
            cfg["warmup_updates"] = min(int(cfg["warmup_updates"]), max(1, int(updates // 5)))
            cfg["eval_every"] = min(int(cfg["eval_every"]), max(1, int(updates)))
        self.ready = False

        if hp.get("init_flow") and hp["latent"]["recalibrate"]:
            raise ValueError("Flow continuation must keep the stage-one latent statistics (recalibrate=false)")

        if hp.get("init_ae"):
            ae_path = Path(hp["init_ae"])
            self.space, self.spec, ae_extra = load_space(
                ae_path, self.device, need_calibration=not hp["latent"]["recalibrate"]
            )
            self.provenance = {
                "init_ae": str(ae_path.resolve()),
                "init_ae_sha256": file_sha256(ae_path),
                "teacher_sha256": ae_extra.get("teacher_sha256"),
                "mask_policy": ae_extra.get("mask_policy"),
                "policy_sha256": ae_extra.get("policy_sha256"),
                "face_policy": self.spec.get("face_policy", "neutral"),
                "stats_sha256": ae_extra.get("stats_sha256"),
            }
        else:
            # Self-contained end-to-end training path (for scripts/run.py).
            jepa_path = self.ctx.ckpt_dir / "jepa.pt"
            jepa, arch, _ = train_jepa(
                train, val, hp, self.device, self.precision, self.ctx, jepa_path,
                train_limit=hp.get("debug_limit"), val_limit=hp.get("val_limit"),
            )
            self.spec = space_spec(hp, arch)
            torch.manual_seed(self.ctx.seed)
            self.space = LatentSpace(**self.spec).to(self.device)
            if hasattr(train.targets, "mean") and hasattr(train.targets, "std"):
                nf = neutral_face_normalized(train.targets.mean, train.targets.std)
                self.space.set_neutral_face(torch.from_numpy(nf))
            self.space.load_teacher(jepa)
            del jepa
            ae_path = self.ctx.ckpt_dir / "ae.pt"
            train_autoencoder(
                self.space, self.spec, train, val, hp, self.device, self.precision,
                self.ctx, ae_path, train_limit=hp.get("debug_limit"), val_limit=hp.get("val_limit"),
            )
            self.space.eval().requires_grad_(False)
            calibrate(self.space, train, hp, self.device, limit=hp.get("debug_limit"))
            self.provenance = {
                "teacher_sha256": file_sha256(jepa_path),
                "face_policy": self.spec.get("face_policy", "neutral"),
                "mask_policy": hp["jepa"]["mask"].get("policy", "legacy"),
            }

        assert self.space is not None and self.spec is not None
        if self.spec["latent_dim"] != int(hp["latent"]["dim"]):
            raise ValueError("Autoencoder checkpoint has a different latent dimension")

        cache = self._cache_latents(
            train, val, hp.get("debug_limit"), hp.get("val_limit"),
            train_indices=train_indices, val_indices=val_indices,
        )

        torch.manual_seed(self.ctx.seed)
        gen = self._build_generator()
        gen.duration.init_prior(cache["log_len"])
        if hp.get("init_flow"):
            self._load_flow_init(hp["init_flow"], gen)

        text_ids = {id(p) for p in gen.text.encoder.parameters()}
        rest = [p for p in gen.parameters() if id(p) not in text_ids]
        extra_opt = (
            (list(gen.text.encoder.parameters()), float(hp["text"]["lr_scale"]))
            if self.text_finetune
            else None
        )
        optimizer = make_optimizer(rest, cfg, extra=extra_opt)

        trained = nn.ModuleDict({"dit": gen.dit, "duration": gen.duration, "text": gen.text})
        ema = AveragedModel(
            trained,
            multi_avg_fn=get_ema_multi_avg_fn(float(cfg["ema_decay"])),
            use_buffers=True,
        )
        ema.eval().requires_grad_(False)
        avg = ema.module
        evaluated = Generator(avg["text"], avg["dit"], avg["duration"])

        loader = make_loader(
            LatentDataset(cache["train_q"], cache["train_items"]),
            cfg, 0, self.device, self.ctx.seed, shuffle=True,
        )
        val_loader = make_loader(
            LatentDataset(cache["val_q"], cache["val_items"]),
            cfg, 0, self.device, self.ctx.seed, shuffle=False,
        )

        def validate() -> dict[str, float]:
            rng = torch.Generator(device=self.device).manual_seed(self.ctx.seed + 1)
            return evaluate_loader(
                val_loader,
                lambda b: self._flow_losses(b, evaluated, rng),
                self.device,
                self.precision,
            )

        path = self.ctx.ckpt_dir / "model.pt"
        info = train_stage(
            "flow",
            loader,
            cfg,
            optimizer,
            (gen,),
            lambda batch: self._flow_losses(batch, gen),
            self.device,
            self.precision,
            self.ctx,
            validate=validate,
            select="flow",
            save=lambda _step: atomic_save(self._state(evaluated), path),
            after_step=lambda _step: ema.update_parameters(trained),
            patience=patience,
            min_early_stop=min_early_stop,
        )
        if not path.is_file():
            atomic_save(self._state(evaluated), path)
        self.load_checkpoint(path)
        info["model_sha256"] = file_sha256(path)
        info["codec_sha256"] = self.provenance.get("codec_sha256")
        return info

    def _noise(self, keys: list[str], lengths: list[int]) -> Tensor:
        """Per-utterance noise keyed strictly by (seed, lang/name) — independent of caption."""
        assert self.space is not None
        rows = []
        rng = torch.Generator(device=self.device)
        for key, n in zip(keys, lengths, strict=True):
            digest = hashlib.blake2b(f"{self.ctx.seed}/{key}".encode(), digest_size=8).digest()
            rng.manual_seed(int.from_bytes(digest, "little"))
            rows.append(torch.randn((n, self.space.latent_dim), device=self.device, generator=rng))
        return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)

    @torch.inference_mode()
    def _sample(self, texts: list[str], languages: Tensor, keys: list[str], *,
                oracle_lengths: list[int] | None = None,
                steps: int | None = None, solver: str | None = None,
                cfg_scale: float | None = None, temperature: float | None = None
                ) -> list[np.ndarray]:
        assert self.gen is not None and self.space is not None
        s = self.sampler
        gen = self.gen
        n_steps = int(steps if steps is not None else s["steps"])
        use_solver = str(solver if solver is not None else s.get("solver", "euler"))
        scale = float(cfg_scale if cfg_scale is not None else s.get("cfg_scale", 1.0))
        temp = float(temperature if temperature is not None else s["temperature"])

        with precision_context(self.device, self.precision):
            tokens, mask = gen.text(texts, languages)
            if oracle_lengths is not None:
                lengths = [int(n) for n in oracle_lengths]
            else:
                log_t = gen.duration(tokens, mask, languages).float()
                lo, hi = math.log(int(s["min_frames"])), math.log(int(s["max_frames"]))
                lengths = log_t.clamp(lo, hi).exp().round().long().tolist()
            length_t = torch.tensor(lengths, device=self.device, dtype=torch.long)
            valid = valid_frames(length_t, max(lengths))

            no_drop = torch.zeros(len(texts), dtype=torch.bool, device=self.device)
            cond = gen.dit.condition(tokens, mask, languages, no_drop)
            uncond = None
            if abs(scale - 1.0) > 1e-6:
                all_drop = torch.ones(len(texts), dtype=torch.bool, device=self.device)
                uncond = gen.dit.condition(tokens, mask, languages, all_drop)

            def field(state: Tensor, t: Tensor) -> Tensor:
                v_cond = gen.dit(state, t, valid, cond).float()
                if uncond is None:
                    return v_cond
                v_uncond = gen.dit(state, t, valid, uncond).float()
                return v_uncond + scale * (v_cond - v_uncond)

            x = self._noise(keys, lengths) * temp
            if use_solver == "euler":
                q = euler_integrate(field, x, n_steps, valid)
            elif use_solver == "heun":
                q = heun_integrate(field, x, n_steps, valid)
            else:
                raise ValueError(f"Unsupported ODE solver {use_solver!r}; expected 'euler' or 'heun'")

            with torch.autocast(self.device.type, enabled=False):
                poses = self.space.decode_flow(q.float(), length_t)

        poses_np = poses.cpu().numpy()
        return [poses_np[i, :k].astype(np.float32, copy=True) for i, k in enumerate(lengths)]

    def predict(self, inputs, *, oracle_lengths: list[int] | None = None,
                noise_names: list[str] | None = None, steps: int | None = None,
                solver: str | None = None, cfg_scale: float | None = None,
                temperature: float | None = None) -> list[np.ndarray]:
        if not self.ready:
            raise RuntimeError("Fit or load Multi-Mask SignRAE before prediction")
        if not inputs:
            return []
        if oracle_lengths is not None and len(oracle_lengths) != len(inputs):
            raise ValueError("oracle_lengths length must match inputs length")
        if noise_names is not None and len(noise_names) != len(inputs):
            raise ValueError("noise_names length must match inputs length")

        names = [str(item.get("name", i)) for i, item in enumerate(inputs)]
        keys = [name.replace("/", "__") for name in names]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate sample keys after normalizing names")

        use_names = noise_names if noise_names is not None else names
        predictions: list[np.ndarray] = []
        size = int(self.sampler["batch_size"])
        for start in range(0, len(inputs), size):
            chunk = inputs[start : start + size]
            texts, langs = zip(*(text_input(item) for item in chunk))
            lang_t = torch.tensor(langs, device=self.device, dtype=torch.long)
            noise_keys = [
                f"{lang}/{name}"
                for lang, name in zip(lang_t.tolist(), use_names[start : start + size], strict=True)
            ]
            ol = oracle_lengths[start : start + size] if oracle_lengths is not None else None
            predictions.extend(
                self._sample(
                    list(texts),
                    lang_t,
                    noise_keys,
                    oracle_lengths=ol,
                    steps=steps,
                    solver=solver,
                    cfg_scale=cfg_scale,
                    temperature=temperature,
                )
            )
        return predictions
