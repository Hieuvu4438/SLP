"""Union-pretrained SignRAE with dataset-only velocity flow and single-sample Euler decoding."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .autoencoder import LatentSpace
from .data import LatentDataset, Split, subset_indices, text_input, valid_frames
from .dit import DurationHead, LatentDiT
from .layers import masked_mean
from .stages import atomic_save, encode_split, latent_stats, load_space, save_space
from .text import TextEncoder
from .training import RunContext, evaluate_loader, make_loader, make_optimizer, precision_context, train_stage

CHECKPOINT_VERSION = 1
DIT_KEYS = ("width", "depth", "heads", "ff", "dropout", "text_mode", "max_frames")
TEXT_KEYS = ("backend", "model", "max_tokens", "byte_dim")


def training_pair(q: Tensor, noise: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """z_t = (1 - t) eps + t z and the velocity target z - eps."""
    tt = t.view(-1, *([1] * (q.dim() - 1))).to(q.dtype)
    return (1 - tt) * noise + tt * q, q - noise


def euler(field: Callable[[Tensor, Tensor], Tensor], x: Tensor, steps: int,
          valid: Tensor) -> Tensor:
    """Integrate the learned velocity on the original forward Euler grid."""
    keep = valid.unsqueeze(-1).to(x.dtype)
    grid = torch.linspace(0.0, 1.0, steps + 1).tolist()
    for t0, t1 in zip(grid[:-1], grid[1:]):
        t = torch.full((len(x),), t0, device=x.device)
        x = x + (t1 - t0) * (field(x, t) * keep)
    return x * keep


class Generator(nn.Module):
    """Everything the flow stage trains (EMA is taken over this module)."""

    def __init__(self, text: TextEncoder, dit: LatentDiT, duration: DurationHead):
        super().__init__()
        self.text, self.dit, self.duration = text, dit, duration


class Method:
    def __init__(self, cfg: dict, ctx: RunContext):
        self.cfg, self.ctx = cfg, ctx
        self.hparams = hp = cfg["method"]
        requested = hp["device"]
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                                   if requested == "auto" else requested)
        self.precision = hp["precision"]
        self.flow_cfg, self.sampler = hp["flow"], hp["sampler"]
        self.dit_args = {k: self.flow_cfg[k] for k in DIT_KEYS}
        self.text_args = {k: hp["text"][k] for k in TEXT_KEYS}
        if self.dit_args["text_mode"] != "xattn" or self.text_args["backend"] != "mbart":
            raise ValueError("SignRAE requires mBART with DiT cross-attention")
        self.ready = False

    def _cache_latents(self, train: Split, val: Split, train_limit, val_limit) -> dict:
        """Encode train/val clips once; (re)calibrate flow statistics on the train clips."""
        hp, workers = self.hparams, self.hparams["workers"]
        recalibrate = hp["latent"]["recalibrate"]
        train_idx = subset_indices(len(train), train_limit)
        val_idx = subset_indices(len(val), val_limit)
        raw = encode_split(self.space, train, train_idx, self.device, workers)
        if recalibrate:
            mean, std = latent_stats(raw, train_idx, hp["latent"]["min_std"])
            self.space.latent_mean.copy_(mean)
            self.space.latent_std.copy_(std)
        mean, std = self.space.latent_mean.cpu(), self.space.latent_std.cpu()
        train_q = [((raw[i] - mean) / std) for i in train_idx]
        val_raw = encode_split(self.space, val, val_idx, self.device, workers)
        val_q = [((val_raw[i] - mean) / std) for i in val_idx]
        log_len = float(np.mean([math.log(len(q)) for q in train_q]))
        info = {"clips": len(train_q), "frames": int(sum(len(q) for q in train_q)),
                "std_min": float(std.min()), "std_max": float(std.max()),
                "mean_log_length": log_len, "recalibrated": bool(recalibrate)}
        save_space(self.space, self.spec, self.ctx.ckpt_dir / "ae.pt",
                   extra={"calibration": info, "data": self.cfg["data"]["name"]})
        self.ctx.logger.info("Latent cache: %s", info)
        return {"train_q": train_q, "train_items": [train.inputs[i] for i in train_idx],
                "val_q": val_q, "val_items": [val.inputs[i] for i in val_idx],
                "log_len": log_len}

    def _build_generator(self) -> Generator:
        text = TextEncoder(self.text_args["model"], self.text_args["max_tokens"])
        args = {k: v for k, v in self.dit_args.items() if k != "text_mode"}
        dit = LatentDiT(self.space.latent_dim, text.output_dim, **args)
        return Generator(text, dit, DurationHead(text.output_dim)).to(self.device)

    def _drop_tokens(self, mask: Tensor) -> Tensor:
        p = self.flow_cfg["token_drop"]
        kept = mask & (torch.rand(mask.shape, device=mask.device) >= p)
        return torch.where(~kept.any(1, keepdim=True), mask, kept)

    def _flow_losses(self, batch, gen: Generator, rng: torch.Generator | None = None) -> dict:
        f = self.flow_cfg
        q, lengths = batch.values.float(), batch.lengths
        valid = valid_frames(lengths, q.shape[1])
        tokens, mask = gen.text(batch.texts, batch.languages)
        if rng is None:
            drop = torch.rand(len(q), device=q.device) < f["cond_drop"]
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
        return {"flow": flow, "log_duration": duration,
                "loss": flow + f["duration_weight"] * duration}

    def _read_state(self, path: str | Path) -> dict:
        state = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
        if state.get("version") != CHECKPOINT_VERSION:
            raise ValueError("Unsupported SignRAE checkpoint version")
        if state["dit_args"] != self.dit_args or state["text_args"] != self.text_args:
            raise ValueError("Checkpoint DiT or mBART configuration differs from this run")
        if (state.get("flow_prediction", "velocity") != "velocity" or state.get("memory_args")
                or state.get("duration_args", {}).get("token_count")
                or state.get("duration_bias", 0) or not state.get("text_finetune")):
            raise ValueError("Expected the fine-tuned SignRAE velocity checkpoint from the benchmark")
        return state

    def _load_flow_init(self, path: str | Path, gen: Generator) -> None:
        """Continue CSL training in the stage-one latent space."""
        state = self._read_state(path)
        if state["space_spec"] != self.spec:
            raise ValueError("CSL warm start needs the same latent architecture")
        for key in ("latent_mean", "latent_std"):
            if not torch.allclose(state["space"][key].float(), getattr(self.space, key).cpu()):
                raise ValueError(f"CSL warm start needs the same latent statistics ({key})")
        gen.load_state_dict(state["generator"])

    def _state(self, gen: Generator) -> dict:
        decoder_only = {k: v for k, v in self.space.state_dict().items()
                        if not k.startswith(("encoder.", "compressor."))}
        return {"version": CHECKPOINT_VERSION, "space_spec": self.spec, "space": decoder_only,
                "text_args": self.text_args, "dit_args": self.dit_args, "text_finetune": True,
                "flow_prediction": "velocity", "memory_args": None,
                "duration_args": {"token_count": False}, "duration_bias": 0.0,
                "generator": gen.state_dict()}

    def load_checkpoint(self, path: str | Path) -> None:
        self.ready = False
        state = self._read_state(path)
        self.spec = state["space_spec"]
        self.space = LatentSpace(**self.spec)
        missing, unexpected = self.space.load_state_dict(state["space"], strict=False)
        if unexpected or any(not k.startswith(("encoder.", "compressor.")) for k in missing):
            raise ValueError(f"Latent decoder state mismatch: {missing} {unexpected}")
        self.space.to(self.device).eval().requires_grad_(False)
        self.gen = self._build_generator()
        self.gen.load_state_dict(state["generator"])
        self.gen.eval().requires_grad_(False)
        self.ready = True

    def fit(self, train: Split, val: Split) -> None:
        """Fit the dataset-specific flow on a pretrained, frozen Sign-JEPA latent space."""
        hp, cfg = self.hparams, self.flow_cfg
        self.ready = False
        if hp.get("init_flow") and hp["latent"]["recalibrate"]:
            raise ValueError("CSL continuation must keep the stage-one latent statistics")
        self.space, self.spec = load_space(hp["init_ae"], self.device,
                                           need_calibration=not hp["latent"]["recalibrate"])
        if self.spec["latent_dim"] != hp["latent"]["dim"]:
            raise ValueError("Autoencoder checkpoint has a different latent dimension")
        cache = self._cache_latents(train, val, hp.get("debug_limit"), hp["val_limit"])

        torch.manual_seed(self.ctx.seed)
        gen = self._build_generator()
        gen.duration.init_prior(cache["log_len"])
        if hp.get("init_flow"):
            self._load_flow_init(hp["init_flow"], gen)
        text_ids = {id(p) for p in gen.text.encoder.parameters()}
        rest = [p for p in gen.parameters() if id(p) not in text_ids]
        optimizer = make_optimizer(rest, cfg,
                                   extra=(list(gen.text.encoder.parameters()), hp["text"]["lr_scale"]))
        trained = nn.ModuleDict({"dit": gen.dit, "duration": gen.duration, "text": gen.text})
        ema = AveragedModel(trained, multi_avg_fn=get_ema_multi_avg_fn(cfg["ema_decay"]),
                            use_buffers=True)
        ema.eval().requires_grad_(False)
        avg = ema.module
        evaluated = Generator(avg["text"], avg["dit"], avg["duration"])

        loader = make_loader(LatentDataset(cache["train_q"], cache["train_items"]),
                             cfg, 0, self.device, self.ctx.seed, shuffle=True)
        val_loader = make_loader(LatentDataset(cache["val_q"], cache["val_items"]),
                                 cfg, 0, self.device, self.ctx.seed, shuffle=False)

        def validate() -> dict:
            rng = torch.Generator(device=self.device).manual_seed(self.ctx.seed + 1)
            return evaluate_loader(val_loader, lambda b: self._flow_losses(b, evaluated, rng),
                                   self.device, self.precision)

        path = self.ctx.ckpt_dir / "model.pt"
        train_stage("flow", loader, cfg, optimizer, (gen,),
                    lambda batch: self._flow_losses(batch, gen), self.device, self.precision,
                    self.ctx, validate=validate, select="flow",
                    save=lambda: atomic_save(self._state(evaluated), path),
                    after_step=lambda step: ema.update_parameters(trained))

    def _noise(self, keys: list[str], lengths: list[int]) -> Tensor:
        """Per-utterance noise: identical across batch sizes and sampler settings."""
        rows, rng = [], torch.Generator(device=self.device)
        for key, n in zip(keys, lengths, strict=True):
            digest = hashlib.blake2b(f"{self.ctx.seed}/{key}".encode(), digest_size=8).digest()
            rng.manual_seed(int.from_bytes(digest, "little"))
            rows.append(torch.randn((n, self.space.latent_dim), device=self.device, generator=rng))
        return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)

    @torch.inference_mode()
    def _sample(self, texts: list[str], languages: Tensor, keys: list[str]) -> list[np.ndarray]:
        s, gen = self.sampler, self.gen
        with precision_context(self.device, self.precision):
            tokens, mask = gen.text(texts, languages)
            log_t = gen.duration(tokens, mask, languages).float()
            lo, hi = math.log(s["min_frames"]), math.log(s["max_frames"])
            lengths = log_t.clamp(lo, hi).exp().round().long().tolist()
            length_t = torch.tensor(lengths, device=self.device)
            valid = valid_frames(length_t, max(lengths))
            no_drop = torch.zeros(len(texts), dtype=torch.bool, device=self.device)
            cond = gen.dit.condition(tokens, mask, languages, no_drop)

            def field(state, t):
                return gen.dit(state, t, valid, cond).float()

            x = self._noise(keys, lengths) * s["temperature"]
            q = euler(field, x, s["steps"], valid)
            with torch.autocast(self.device.type, enabled=False):
                poses = self.space.decode_flow(q.float(), length_t)
        poses = poses.cpu().numpy()
        return [poses[i, :k].astype(np.float32, copy=True) for i, k in enumerate(lengths)]

    def predict(self, inputs):
        if not self.ready:
            raise RuntimeError("Fit or load SignRAE before prediction")
        if not inputs:
            return []
        names = [str(item.get("name", i)) for i, item in enumerate(inputs)]
        keys = [name.replace("/", "__") for name in names]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate sample keys after normalising names")
        predictions: list[np.ndarray] = []
        size = self.sampler["batch_size"]
        for start in range(0, len(inputs), size):
            chunk = inputs[start:start + size]
            texts, languages = zip(*(text_input(item) for item in chunk))
            languages = torch.tensor(languages, device=self.device)
            noise_keys = [f"{lang}/{name}" for lang, name in
                          zip(languages.tolist(), names[start:start + size], strict=True)]
            predictions.extend(self._sample(list(texts), languages, noise_keys))
        return predictions
