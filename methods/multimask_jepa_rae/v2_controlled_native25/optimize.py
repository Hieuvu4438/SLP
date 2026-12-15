"""Checkpointable, budget-neutral optimization for all v2 stages."""

import json
import math
import time
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from slp.utils.seed import set_seed

from ..encoder import JointTimeStack, patch_views
from ..flow import Duration, duration_loss, flow_loss
from ..jepa import JEPA
from ..training import Means, Trainer, atomic_torch_save
from .audit import metadata_window, motion_tracks, observed_patches
from .masks import FAMILIES, sample


class FullDecoder(nn.Module):
    """Oracle decoder with no 3-token compression and no raw-rotation skip."""

    def __init__(self, encoder, distances, decoder):
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)
        options = decoder.copy()
        width = options.pop("width")
        self.lift = nn.Linear(encoder.width, width)
        self.stack = JointTimeStack(distances, width, **options)
        self.heads = nn.ModuleList(nn.Linear(width, 6 * encoder.patch) for _ in range(2))

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x, available, frames):
        patch = self.encoder.patch
        with torch.no_grad():
            h = self.encoder(x, available, available, frames)
        active = patch_views(available, patch).any(-1)
        h = self.stack(self.lift(h).masked_fill(~active[..., None], 0), active)
        rot = torch.cat((self.heads[0](h[:, :, :10]), self.heads[1](h[:, :, 10:])), 2)
        return rot.unflatten(-1, (patch, 6)).transpose(2, 3).flatten(1, 2).masked_fill(
            ~frames[..., None, None], 0)


def initialize(seed, constructor):
    """Stage initialization and dropout do not depend on preceding experiment branches."""
    set_seed(seed, deterministic=False)
    return constructor()


def frame_intervals(cpu, device):
    result = torch.zeros((len(cpu.items), cpu.valid.shape[1] - 1))
    for row, item in enumerate(cpu.items):
        dt = np.diff(item["indices"]) / item["source_fps"]
        result[row, :len(dt)] = torch.from_numpy(dt)
    return result.to(device)


class StudyTrainer(Trainer):
    def __init__(self, hp, output, seed, audit=None):
        super().__init__(hp, output, seed, log=lambda text: print(text, flush=True))
        self.audit = audit
        self.tracks = {}
        self.text_cache = {}

    def autocast(self):
        return (torch.autocast(self.device.type, dtype=torch.bfloat16)
                if self.bf16 else nullcontext())

    def learner(self):
        return JEPA(self.encoder(), **self.hp["predictor"]).to(self.device)

    @torch.no_grad()
    def make_duration(self, train):
        model = Duration(self.make_text()).to(self.device)
        median = np.median([math.log1p(len(clip.paired_indices)) for clip in train])
        model.head[-1].weight.zero_()
        model.head[-1].bias.fill_(float(median))
        return model

    def masks(self, cpu, source, weights, totals=None, *, fixed=False):
        visible = cpu.available.clone()
        patch = self.hp["patch"]
        families = []
        for row, item in enumerate(cpu.items):
            n = int(cpu.lengths[row])
            availability = cpu.available[row, :n]
            observed = observed_patches(availability, patch)
            key = (self.seed, item["draw"], item["v2_key"], item["crop_offset"])
            if fixed:
                family = FAMILIES[int.from_bytes(item["v2_key"].encode(), "little") % len(FAMILIES)]
                requested = {family: 100}
            else:
                requested = weights
            events, energy = (), None
            if set(requested) & {"S", "B", "S0", "B0", "E(T)"}:
                clip_key = item["v2_key"]
                if clip_key not in self.tracks:
                    clip = source.lookup[clip_key]
                    x, a, _ = source.sample(clip, "events")
                    self.tracks[clip_key] = motion_tracks(self, x, a)
                events, energy, _ = metadata_window(
                    self.tracks[clip_key], item, patch, self.audit["thresholds"].get(item["src"]))
            m = sample(observed, requested, key=key, fps=item["nominal_fps"], patch=patch,
                       events=events, energy=energy, bank=self.audit["banks"],
                       part_matched=requested == {"R": 100} or
                       self.hp["v2"].get("part_matched_R", False))
            visible[row, :n] &= ~torch.from_numpy(m.hidden.repeat(patch, axis=0)[:n])
            families.append((item["src"], str(m.requested)))
            if totals is not None:
                rec = m.record(observed, item["nominal_fps"], patch, item["crop_offset"])
                tag = item["src"] + "/" + str(m.requested)
                totals.add(tag + "/fallback", rec["fallback"])
                totals.add(tag + "/ratio", rec["ratio"])
                totals.add(tag + "/target_slots", rec["target_slots"])
                totals.add("body_target_fraction", rec["part_counts"][0] / rec["target_slots"],
                           rec["target_slots"])
                for side, count in zip(("body", "left", "right"), rec["part_counts"], strict=True):
                    totals.add(tag + "/" + side + "_target_slots", count)
                totals.add(tag + "/span_seconds_nominal", rec["span_seconds_nominal"])
                totals.add(tag + "/effective/" + str(m.effective), 1)
                totals.add(tag + "/crop_offset", rec["crop_offset"])
        return visible.to(self.device), families

    @torch.no_grad()
    def text_for(self, items):
        missing = {a["v2_key"]: a for a in items if a["v2_key"] not in self.text_cache}
        if missing:
            self.make_text()
            # Embed frozen captions in FP32 one clip at a time so cached features and rounded
            # durations cannot drift across batch groupings or process restarts.
            with torch.autocast(self.device.type, enabled=False):
                for key, item in missing.items():
                    text, mask, langs = super().embed([item])
                    self.text_cache[key] = text[0, mask[0]].float().cpu(), int(langs[0])
        rows, langs = zip(*(self.text_cache[a["v2_key"]] for a in items))
        tokens = pad_sequence(rows, batch_first=True).to(self.device)
        lengths = torch.tensor([len(x) for x in rows], device=self.device)
        mask = torch.arange(tokens.shape[1], device=self.device) < lengths[:, None]
        return tokens, mask, torch.tensor(langs, device=self.device)

    def embed(self, items):
        return self.text_for(items)

    @torch.no_grad()
    def latent_cache(self, codec, source, train, dev, filename, identity):
        """Cache immutable physical latents and calibrate the standardizer on train only."""
        codec.eval().requires_grad_(False)
        if filename.exists():
            state = torch.load(filename, weights_only=True, map_location="cpu")
            if state["identity"] != identity:
                raise ValueError("Latent cache has a different codec or support")
            codec.stats.load_state_dict(state["stats"])
            return state["latents"]
        cache = {}
        for cpu in source.sequential([*train, *dev]):
            batch = cpu.to(self.device)
            with self.autocast():
                z, valid = codec.encode(self.normalized(batch), batch.available, batch.valid)
            for row, item in enumerate(cpu.items):
                k = math.ceil(int(cpu.lengths[row]) / self.hp["patch"])
                cache[item["v2_key"]] = z[row, :k].float().cpu(), valid[row, :k].cpu()
        codec.stats.fit(((cache[c.key][0].to(self.device), cache[c.key][1].to(self.device))
                         for c in train), floor=.01)
        atomic_torch_save({"identity": identity, "latents": cache,
                           "stats": codec.stats.state_dict()}, filename)
        return cache

    def objective_v2(self, stage, model, cpu, source, generator, totals, *, weights=None,
                     latents=None, fixed=False):
        if stage == "SSL":
            batch = cpu.to(self.device)
            visible, families = self.masks(cpu, source, weights, totals, fixed=fixed)
            output = model(self.normalized(batch), batch, visible, diagnostic=fixed)
            if totals is not None:
                for (src, family), sample_loss in zip(families, output[1].cpu().tolist(), strict=True):
                    totals.add(f"{src}/{family}/loss", sample_loss)
            return output[0], output[2] if fixed else {}
        if stage in ("CODEC", "FULL", "REFINE"):
            batch = cpu.to(self.device)
            x = self.normalized(batch)
            if stage == "REFINE":
                c3 = self.hp["stages"]["c3"]
                stds = c3.get("noise_stds")
                if stds:
                    idx = (int(torch.randint(len(stds), (1,), generator=generator,
                                             device=generator.device).item())
                           if len(stds) > 1 else 0)
                    sigma = float(stds[idx])
                else:
                    sigma = float(c3.get("refine_noise_std", 0.))
                pose = model(x, batch.available, batch.valid, sigma, generator)
            else:
                pose = model(x, batch.available, batch.valid)
            return self.geometry.loss(pose, x, batch.available, batch.confidence,
                                      self.pose_stats, self.hp["fps"], self.hp["loss"],
                                      chunk=self.hp.get("geometry_chunk", 1024),
                                      frame_dt=frame_intervals(cpu, self.device))
        tokens, mask, language = self.text_for(cpu.items)
        if stage == "LENGTH":
            lengths = cpu.lengths.to(self.device)
            loss = duration_loss(model, tokens, mask, language, lengths)
            pred = model.lengths(tokens, mask, language, self.hp["max_frames"], self.hp["min_frames"])
            return loss, {"mae_frames": (pred - lengths).abs().float().mean()}
        if stage != "FLOW":
            raise ValueError(f"Unknown stage {stage}")
        z, valid = zip(*(latents[item["v2_key"]] for item in cpu.items))
        z = pad_sequence(z, batch_first=True).to(self.device)
        valid = pad_sequence(valid, batch_first=True).to(self.device)
        loss = flow_loss(model, self.codec.stats(z), valid, tokens, mask, language,
                         self.hp["flow"]["text_dropout"] if not fixed else 0, generator)
        return loss, {}

    def optimize(self, stage, model, source, stop, schedule, stage_dir, identity, *, seed_offset,
                 snapshots=(), weights=None, latents=None, checkpoint_every=1000, callback=None):
        """Run to an absolute update; resume restores optimizer and all stochastic state."""
        if not (1 <= stop <= schedule["steps"]) or checkpoint_every < 1:
            raise ValueError(f"Invalid request for {stage}: stop={stop}, schedule={schedule}")
        stage_dir.mkdir(parents=True, exist_ok=True)
        latest = stage_dir / "latest.pt"
        optimizer_opts = self.hp["optim"]
        params = [p for p in model.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(params, lr=schedule["lr"], betas=tuple(optimizer_opts["betas"]),
                                  weight_decay=optimizer_opts["weight_decay"],
                                  fused=self.device.type == "cuda")
        seed = self.seed + seed_offset
        generator = torch.Generator(device=self.device).manual_seed(seed)
        identity = identity | {"stage": stage, "schedule": schedule, "seed": seed,
                               "device_type": self.device.type}
        previous = 0
        elapsed_total = 0.
        snapshot = stage_dir / f"step{stop:06d}.pt"
        if latest.exists():
            state = torch.load(latest, map_location="cpu", weights_only=True)
            if state["identity"] != identity:
                raise ValueError(f"Cannot resume {stage_dir}: training provenance changed")
            if state["step"] > stop:
                point = torch.load(snapshot, map_location="cpu", weights_only=True)
                if point["identity"] != identity or point["step"] != stop:
                    raise ValueError(f"Incompatible historical stage snapshot {snapshot}")
                model.load_state_dict(point["model"])
                model.eval()
                return snapshot
            model.load_state_dict(state["model"])
            optim.load_state_dict(state["optimizer"])
            generator.set_state(state["generator"])
            torch.set_rng_state(state["cpu_rng"])
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], self.device)
            previous, elapsed_total = state["step"], state["elapsed_seconds"]
            del state
        metrics = Means()
        started = time.monotonic()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        snapshots = set(snapshots) | {stop}
        count = self.hp["clips_per_update"]
        for step in range(previous + 1, stop + 1):
            optim.param_groups[0]["lr"] = self.rate(step, schedule)
            optim.zero_grad(set_to_none=True)
            model.train()
            seen = 0
            for cpu in source.update(seed, step, count, metadata_only=stage in {"FLOW", "LENGTH"}):
                b = len(cpu.items)
                with self.autocast():
                    loss, parts = self.objective_v2(stage, model, cpu, source, generator, metrics,
                                                   weights=weights, latents=latents)
                (loss * b / count).backward()
                metrics.add("loss", loss.detach(), b)
                for key, value in parts.items():
                    metrics.add(key, value.detach(), b)
                metrics.add("native_frames_per_clip", int(cpu.lengths.sum()) / b, b)
                seen += b
            if seen != count:
                raise ValueError(f"{stage} expected {count} clips per optimizer update, saw {seen}")
            norm = nn.utils.clip_grad_norm_(params, optimizer_opts["grad_clip"])
            if not torch.isfinite(norm):
                raise FloatingPointError(f"{stage_dir}: nonfinite gradient at optimizer update {step}")
            optim.step()
            metrics.add("gradient_norm", norm.detach())
            if stage == "SSL":
                ema = model.update_teacher(step, schedule["steps"], schedule["ema_start"],
                                           schedule["ema_end"])
                metrics.add("ema_momentum", ema)
            first_ssl = stage == "SSL" and step == 1
            if not first_ssl and step not in snapshots and step % checkpoint_every:
                continue
            model.eval()
            timing = elapsed_total + time.monotonic() - started
            record = {"stage": stage, "step": step, "elapsed_seconds": timing,
                      "learning_rate": optim.param_groups[0]["lr"], "train": metrics.values(),
                      "observations": dict(metrics.counts),
                      "peak_cuda_mib": (torch.cuda.max_memory_allocated(self.device) / 2**20
                                        if self.device.type == "cuda" else None)}
            if callback is not None:
                record["validation"] = callback(model, step)
            metrics = Means()
            state = {"model": model.state_dict(), "step": step, "identity": identity,
                     "elapsed_seconds": timing}
            if step in snapshots:
                atomic_torch_save(state, stage_dir / f"step{step:06d}.pt")
            state.update(optimizer=optim.state_dict(), generator=generator.get_state(),
                         cpu_rng=torch.get_rng_state())
            if self.device.type == "cuda":
                state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
            atomic_torch_save(state, latest)
            with (stage_dir / "updates.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            self.log(f"{stage_dir} {step}/{stop} loss={record['train']['loss']:.5f} "
                     f"elapsed={timing:.1f}s peak_MiB={record['peak_cuda_mib']}")
        model.eval()
        if not snapshot.exists():
            raise FileNotFoundError(f"Missing completed stage snapshot {snapshot}")
        return snapshot

    @torch.no_grad()
    def pose_stats_for(self, source, train):
        def observations():
            for cpu in source.sequential(train):
                batch = cpu.to(self.device)
                yield batch.x, batch.available
        self.pose_stats.fit(observations(), floor=.001)

    @torch.no_grad()
    def fixed_bank(self, model, source, clips):
        rng = torch.Generator(device=self.device).manual_seed(self.seed)
        stats = Means()
        model.eval()
        for cpu in source.sequential(clips, center_crop=True):
            with self.autocast():
                loss, parts = self.objective_v2("SSL", model, cpu, source, rng, None, fixed=True)
            stats.add("loss", loss, len(cpu.items))
            for key, value in parts.items():
                stats.add(key, value, len(cpu.items))
        result = stats.values()
        return result | {"shuffle_gain_relative": (result["shuffled"] - result["loss"])
                          / max(result["shuffled"], 1e-12)}
