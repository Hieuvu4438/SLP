"""Opt-in continuation experiment. The V3 method and checkpoint loader stay separate."""

from __future__ import annotations

import json
from functools import partial

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from .articulation_transport import calibrate, observe
from ..core.data import LatentDataset, collate_microbatches, valid_frames
from ..core.flow import SOLVERS, sample_time
from .latent_transport import PHASE_PATHS, Transport, fit_band_power
from ..core.layers import masked_mean
from ..v3.method import Generator
from ..v3.method import Method as SignRAE
from ..core.stages import atomic_save
from ..core.training import evaluate_loader, make_optimizer, train_stage

PILOT_CHECKPOINT = 2


class PilotDataset(LatentDataset):
    def __init__(self, latents, items, correlations: list[Tensor] | None):
        super().__init__(latents, items)
        self.correlations = correlations

    def __getitem__(self, i):
        base = super().__getitem__(i)
        return base, None if self.correlations is None else self.correlations[i]


class PilotBatch:
    def __init__(self, motion, correlation):
        self.motion = motion
        self.correlation = correlation

    @property
    def lengths(self):
        return self.motion.lengths

    def to(self, device):
        correlation = None if self.correlation is None else self.correlation.to(device)
        return PilotBatch(self.motion.to(device), correlation)


def collate(items, microbatch: int) -> list[PilotBatch]:
    items = sorted(items, key=lambda item: len(item[0][0]))
    output = []
    for start in range(0, len(items), microbatch):
        motions, correlations = zip(*items[start:start + microbatch], strict=True)
        motion, = collate_microbatches(list(motions), microbatch)
        correlation = None if correlations[0] is None else pad_sequence(correlations, batch_first=True)
        output.append(PilotBatch(motion, correlation))
    return output


class PilotMethod(SignRAE):
    def __init__(self, cfg, ctx):
        super().__init__(cfg, ctx)
        pilot = self.hparams["transport"]
        self.transport = Transport(pilot["kind"], pilot["clock_shift"], pilot["window"])
        self.strength = float(pilot["correlation_strength"])
        if not 0 <= self.strength <= .45:
            raise ValueError("Need correlation strength in [0, .45]")
        if cfg["data"]["name"] != "phoenix_smplx":
            raise ValueError("This calibration recipe uses PHOENIX broadcast IDs")
        if (self.prediction != "velocity" or self.sampler["solver"] not in SOLVERS
                or self._fk_active() or self._gloss_active() or self.memory_args is not None):
            raise ValueError("Pilot requires a velocity ODE with no V3 auxiliary objectives")
        if self.sampler["temperature"] != 1 or self.sampler.get("length_scale", 1) != 1:
            raise ValueError("Pilot compares each trained source at unit temperature and duration")
        if not self.hparams.get("init_flow") or self.hparams["text"]["finetune"]:
            raise ValueError("Pilot requires the same V3 warm start and frozen text encoder")

    def _flow_losses(self, batch: PilotBatch, gen: Generator,
                     rng: torch.Generator | None = None) -> dict:
        motion = batch.motion
        q, lengths = motion.values.float(), motion.lengths
        valid = valid_frames(lengths, q.shape[1])
        tokens, mask = gen.text(motion.texts, motion.languages)
        duration_mask = mask
        if rng is None:
            drop = torch.rand(len(q), device=q.device) < self.flow_cfg["cond_drop"]
            mask = self._drop_tokens(mask)
        else:
            drop = torch.zeros(len(q), dtype=torch.bool, device=q.device)
        condition = gen.dit.condition(tokens, mask, motion.languages, drop)
        time = sample_time(len(q), self.flow_cfg["time_sampling"], q.device, rng)
        noise = torch.randn(q.shape, device=q.device, generator=rng)
        state, velocity = self.transport.pair(q, noise, time, lengths, batch.correlation)
        estimate = gen.dit(state, time, valid, condition).float()
        flow = masked_mean((estimate - velocity).square(), valid)
        with torch.no_grad():
            # Diagnostic only. All arms keep the same warm-started duration predictor.
            duration = F.l1_loss(gen.duration(tokens, duration_mask, motion.languages),
                                 lengths.float().log())
        return {"flow": flow, "loss": flow, "log_duration": duration}

    def _prepare(self, train, val, cache):
        mode = self.transport.kind
        if mode == "colored":
            self.transport.band_power = fit_band_power(cache["train_q"])
            self.ctx.logger.info("Train low/high source variance ratio %.4f",
                                 self.transport.band_power)
        if mode not in PHASE_PATHS:
            return None, None
        fk = self._fk_module().fk
        width = self.transport.window
        train_rows = observe(train, cache["train_idx"], cache["train_q"], fk, self.device, width)
        val_rows = observe(val, cache["val_idx"], cache["val_q"], fk, self.device, width)
        fitted = calibrate(train_rows, cache["train_items"])
        self.transport.directions = fitted.axes.to(self.device)
        train_coeff, train_shuffled = fitted.coefficients(
            train_rows, mode, self.ctx.seed, self.strength)
        val_coeff, val_shuffled = fitted.coefficients(
            val_rows, mode, self.ctx.seed + 1, self.strength)
        diagnostic = {**fitted.diagnostics, "threshold": fitted.threshold.tolist(),
                      "window": width, "strength": self.strength,
                      "train_cross_clip_shuffle": train_shuffled,
                      "val_cross_clip_shuffle": val_shuffled}
        (self.ctx.run_dir / "articulation.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
        self.ctx.logger.info("Calibrated articulation path %s", diagnostic)
        return train_coeff, val_coeff

    def _loader(self, cache, split, coefficients, shuffle):
        dataset = PilotDataset(cache[f"{split}_q"], cache[f"{split}_items"], coefficients)
        return DataLoader(dataset, batch_size=self.flow_cfg["batch_size"], shuffle=shuffle,
                          collate_fn=partial(collate, microbatch=self.flow_cfg["microbatch"]),
                          generator=torch.Generator().manual_seed(self.ctx.seed))

    def fit(self, train, val):
        self.ready = False
        train_limit, val_limit = self._limits()
        self._fit_space(train, val, train_limit, val_limit)
        cache = self._cache_latents(train, val, train_limit, val_limit)
        train_coeff, val_coeff = self._prepare(train, val, cache)
        torch.manual_seed(self.ctx.seed)
        gen = self._build_generator()
        self._load_flow_init(gen)
        gen.text.requires_grad_(False).eval()
        gen.duration.requires_grad_(False).eval()
        optimizer = make_optimizer(gen.dit.parameters(), self.flow_cfg)
        decay = self.flow_cfg["ema_decay"]
        ema = AveragedModel(gen.dit, multi_avg_fn=get_ema_multi_avg_fn(decay)) if decay else None
        if ema is not None:
            ema.eval().requires_grad_(False)
        evaluated = Generator(gen.text, gen.dit if ema is None else ema.module, gen.duration)
        loader = self._loader(cache, "train", train_coeff, True)
        validation = self._loader(cache, "val", val_coeff, False)
        path = self.ctx.ckpt_dir / "model.pt"

        def validate():
            rng = torch.Generator(device=self.device).manual_seed(self.ctx.seed + 1)
            return evaluate_loader(validation, lambda b: self._flow_losses(b, evaluated, rng),
                                   self.device, self.precision)

        def ema_update(_step):
            if ema is not None:
                ema.update_parameters(gen.dit)

        # Checkpoint is fixed at the last update in every arm. Path-specific losses do not select it.
        train_stage("flow", loader, self.flow_cfg, optimizer, (gen.dit,),
                    lambda b: self._flow_losses(b, gen), self.device, self.precision, self.ctx,
                    validate=validate, after_step=ema_update,
                    save=lambda: atomic_save(self._state(evaluated), path))
        self.gen = evaluated.eval().requires_grad_(False)
        self.ready = True

    def _state(self, gen):
        state = super()._state(gen)
        # V3 excludes frozen mBART. These frozen weights are fine-tuned weights from its checkpoint.
        state["generator"] = gen.state_dict()
        state["version"] = PILOT_CHECKPOINT
        state["transport"] = {"kind": self.transport.kind, "band_power": self.transport.band_power,
                              "clock_shift": self.transport.clock_shift,
                              "window": self.transport.window, "strength": self.strength}
        return state

    def _restore(self, state, path=None):
        if state.get("version") != PILOT_CHECKPOINT or not isinstance(state.get("transport"), dict):
            raise ValueError("Expected a latent-flow pilot checkpoint")
        spec = state["transport"]
        if (spec["kind"], spec["clock_shift"], spec["window"], spec["strength"]) != (
            self.transport.kind, self.transport.clock_shift, self.transport.window, self.strength,
        ):
            raise ValueError("Pilot checkpoint and configured path differ")
        power = spec["band_power"]
        if self.transport.kind == "colored" and (power is None or not .25 <= power <= 4):
            raise ValueError("Invalid source variance in checkpoint")
        self.transport.band_power = power
        # Adapt the envelope only after checking the pilot's separate on-disk format.
        super()._restore({**state, "version": 1}, path)

    def _noise(self, keys, lengths):
        noise = super()._noise(keys, lengths)
        if self.transport.kind == "colored":
            with torch.autocast(self.device.type, enabled=False):
                return self.transport.source(noise, torch.tensor(lengths, device=self.device))
        return noise
