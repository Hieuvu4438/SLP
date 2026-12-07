"""Staged optimization, validation and resumable stage checkpoints."""

import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from slp.sign_text import TextEncoder

from .codec import Codec
from .data import BatchSource, check_disjoint, index_clips, text_fields
from .diagnostics import latent_spectrum, linear_probe
from .encoder import Encoder
from .flow import Duration, LatentFlow, duration_loss, flow_loss
from .jepa import JEPA
from .masks import motion_events, sample_masks
from .pose import MANUAL, ManualGeometry, Standardizer

STAGES = ("c1", "c2", "c3", "c4", "length")


def atomic_torch_save(value, path):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


class Means:
    def __init__(self):
        self.totals = defaultdict(float)
        self.counts = defaultdict(int)

    def add(self, key, value, count=1):
        self.totals[key] += float(value) * count
        self.counts[key] += count

    def values(self):
        return {k: v / self.counts[k] for k, v in self.totals.items()}


class Trainer:
    def __init__(self, hp, output, seed, log=print, *, for_inference=False):
        self.hp = hp
        if hp["patch"] < 1 or hp["fps"] <= 0 or hp["max_frames"] < 2:
            raise ValueError("Expected a positive patch size and FPS, with at least two frames")
        if min(hp["microbatch"], hp["clips_per_update"], hp["bucket_frames"],
               hp["token_budget"], hp["validate_every"]) < 1:
            raise ValueError("Batch size, token budget, bucket size and validation interval must be positive")
        if not hp["crop_lengths"] or min(hp["crop_lengths"]) < 1:
            raise ValueError("Provide positive C1 crop lengths")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.log = log
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if hp["device"] == "auto"
            else hp["device"])
        self.bf16 = (self.device.type == "cuda" and hp["precision"] == "bf16"
                     and torch.cuda.is_bf16_supported())
        if not for_inference:
            self.geometry = ManualGeometry(hp["smplx_dir"], hp["soke_stats"]).to(self.device)
            fk = self.geometry.fk
            self.export_buffers = fk.hand_mean[:len(MANUAL)], fk.feat_mean, fk.feat_std
            self.hand_mean = self.export_buffers[0].cpu()
        self.pose_stats = Standardizer((len(MANUAL), 6)).to(self.device)
        self.text = None
        self.jepa = self.codec = self.flow = self.duration = None

    def encoder(self):
        return Encoder(self.geometry.distances, self.hp["patch"], **self.hp["encoder"])

    def make_codec(self, encoder):
        return Codec(encoder, self.geometry.distances, **self.hp["codec"]).to(self.device)

    def make_text(self):
        if self.text is None:
            opts = self.hp["text"]
            model = opts["model"]
            path = Path(model).expanduser()
            if not path.is_dir():
                from huggingface_hub import snapshot_download

                path = Path(snapshot_download(
                    model, revision=opts["revision"], local_files_only=opts["local_files_only"],
                    allow_patterns=["model.safetensors", "pytorch_model.bin", "config.json",
                                    "sentencepiece.bpe.model", "tokenizer*.json",
                                    "special_tokens_map.json"]))
            self.text_path = path
            self.text = TextEncoder("mbart", str(path.resolve()), opts["max_tokens"],
                                    finetune=False, byte_dim=0).requires_grad_(False)
            self.text = self.text.to(self.device).eval()
        return self.text.output_dim

    def make_flow(self):
        keys = ("width", "depth", "heads", "dropout")
        args = {key: self.hp["flow"][key] for key in keys}
        return LatentFlow(self.hp["codec"]["latent_dim"], self.make_text(), **args,
                          rotary_time=self.hp["flow"].get("rotary_time", False)).to(self.device)

    @torch.no_grad()
    def embed(self, items):
        texts, langs = zip(*(text_fields(item) for item in items))
        lang = torch.tensor(langs, device=self.device)
        tokens, mask = self.text(list(texts), lang)
        return tokens, mask, lang

    def normalized(self, batch):
        return self.pose_stats(batch.x).masked_fill(~batch.available[..., None], 0)

    def _save_manifest(self, train, val):
        manifest = self.output / "manifest.json"
        rows = {s: [c.manifest_row() for c in clips] for s, clips in (("train", train), ("val", val))}
        text = json.dumps(rows, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(text.encode()).hexdigest()
        if manifest.is_file() and manifest.read_text() != text:
            raise ValueError("Data manifest differs from the existing experiment")
        manifest.write_text(text)
        self.identity = {"manifest": digest, "seed": self.seed, "hparams": self.hp}
        return rows

    def fit(self, train_splits, val_splits, until="length"):
        stages = STAGES[:STAGES.index(until) + 1]
        train = index_clips(train_splits, self.hp["fps"], self.hp["source_fps"],
                            limit=self.hp["train_limit"])
        val = index_clips(val_splits, self.hp["fps"], self.hp["source_fps"],
                          limit=self.hp["val_limit"])
        check_disjoint(train, val)
        self._save_manifest(train, val)
        full = {}
        crop = {}
        for split, clips in (("train", train), ("val", val)):
            full[split] = [c for c in clips if 2 <= c.length <= self.hp["max_frames"]
                           and c.coverage >= self.hp["min_coverage"]]
            crop[split] = [c for c in clips if c.coverage >= self.hp["min_coverage"]]
            for corpus in sorted({c.corpus for c in clips}):
                rows = [c for c in clips if c.corpus == corpus]
                keep = [c for c in full[split] if c.corpus == corpus]
                self.log(f"{split}/{corpus} clips={len(rows)} full_clip_eligible={len(keep)} "
                         f"p50_frames={np.median([c.length for c in rows]):.0f}")
            if not crop[split] or (until != "c1" and not full[split]):
                raise ValueError(f"No usable {split} clips after coverage and length filtering")

        self.jepa = JEPA(self.encoder(), **self.hp["predictor"]).to(self.device)
        source = BatchSource(crop["train"], self.hand_mean, self.hp,
                             crop_lengths=self.hp["crop_lengths"])
        statsfile = self.output / "pose_stats.pt"
        if statsfile.exists():
            state = torch.load(statsfile, map_location=self.device, weights_only=True)
            self.check_identity(state)
            self.pose_stats.load_state_dict(state["model"])
        else:
            def observations():
                for cpu in source.sequential(crop["train"]):
                    batch = cpu.to(self.device)
                    yield batch.x, batch.available
            self.pose_stats.fit(observations())
            atomic_torch_save({"identity": self.identity, "model": self.pose_stats.state_dict()},
                              statsfile)

        stage_opts = self.hp["stages"]
        if not stage_opts["c1"]["random_encoder_control"]:
            self.run_stage("c1", self.jepa, source, crop["val"])
        elif not self.best_path("c1").exists():
            atomic_torch_save({"model": self.jepa.state_dict(), "identity": self.identity},
                              self.best_path("c1"))
        else:
            state = torch.load(self.best_path("c1"), map_location=self.device, weights_only=True)
            self.check_identity(state)
            self.jepa.load_state_dict(state["model"])
        probe_path = self.output / "c1.probe.json"
        if self.hp["probe_clips_per_corpus"] and not probe_path.exists():
            values = linear_probe(self, self.jepa.teacher, source, crop["train"], crop["val"],
                                  self.hp["probe_clips_per_corpus"])
            tmp = probe_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(values, indent=2, allow_nan=False))
            os.replace(tmp, probe_path)
        if stages[-1] == "c1":
            return
        self.codec = self.make_codec(self.jepa.teacher)
        self.jepa = None
        clean = BatchSource(full["train"], self.hand_mean, self.hp)
        self.run_stage("c2", self.codec, clean, full["val"])
        if stages[-1] == "c2":
            return
        self.codec.compressor.requires_grad_(False)
        self.fit_latent_stats(clean, full["train"])
        if stage_opts["c3"]["steps"]:
            self.run_stage("c3", self.codec, clean, full["val"])
        if stages[-1] == "c3":
            return
        self.codec.eval().requires_grad_(False)
        self.flow = self.make_flow()
        self.run_stage("c4", self.flow, clean, full["val"])
        if stages[-1] == "c4":
            return
        self.duration = Duration(self.make_text()).to(self.device)
        with torch.no_grad():
            self.duration.head[-1].weight.zero_()
            self.duration.head[-1].bias.fill_(float(np.median(
                [math.log1p(c.length) for c in full["train"]])))
        self.run_stage("length", self.duration, clean, full["val"])

    @torch.no_grad()
    def fit_latent_stats(self, source, clips):
        self.codec.eval()
        path = self.output / "latent_stats.pt"
        # The compressor is frozen throughout C3, so its C2 normalization is also used by C4.
        if path.exists():
            state = torch.load(path, map_location=self.device, weights_only=True)
            self.check_identity(state)
            self.codec.stats.load_state_dict(state["model"])
            return

        def observations():
            for cpu in source.sequential(clips):
                batch = cpu.to(self.device)
                yield self.codec.encode(self.normalized(batch), batch.available, batch.valid)

        self.codec.stats.fit(observations())
        limit = self.hp["probe_clips_per_corpus"]
        if limit:
            result = latent_spectrum(self, source, clips, limit)
            (self.output / "latent.spectrum.json").write_text(
                json.dumps(result, indent=2, allow_nan=False))
        atomic_torch_save({"identity": self.identity, "model": self.codec.stats.state_dict()}, path)

    def check_identity(self, state):
        if state["identity"] != self.identity:
            raise ValueError("Checkpoint seed, configuration or train/val data has changed")

    def best_path(self, name):
        return self.output / f"{name}.best.pt"

    def run_stage(self, name, model, source, val):
        opts = self.hp["stages"][name]
        steps = int(opts["steps"])
        if steps < 1:
            raise ValueError(f"{name} requires at least one optimizer step")
        snapshots = set(opts.get("snapshot_steps", ()))
        if any(type(step) is not int or not 1 <= step <= steps for step in snapshots):
            raise ValueError(f"{name}.snapshot_steps must be integers within the training budget")
        trainable = [p for p in model.parameters() if p.requires_grad]
        common = self.hp["optim"]
        optimizer = torch.optim.AdamW(trainable, lr=opts["lr"], betas=tuple(common["betas"]),
                                      weight_decay=common["weight_decay"])
        rng = np.random.default_rng(self.seed + STAGES.index(name) * 1000)
        generator = torch.Generator(device=self.device).manual_seed(self.seed + STAGES.index(name))
        best_file = self.best_path(name)
        latest = self.output / f"{name}.latest.pt"
        previous, best_loss = 0, math.inf
        if latest.exists():
            state = torch.load(latest, map_location=self.device, weights_only=True)
            self.check_identity(state)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            rng.bit_generator.state = state["numpy_rng"]
            generator.set_state(state["generator"].cpu())
            torch.set_rng_state(state["torch_rng"].cpu())
            if self.device.type == "cuda" and "cuda_rng" in state:
                torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)
            previous, best_loss = state["step"], state["best_loss"]
        totals = Means()
        started = time.monotonic()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        for step in range(previous + 1, steps + 1):
            lr = self.rate(step, opts)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            model.train()
            processed = tokens = 0
            for cpu in source.update_batches(rng, self.hp["clips_per_update"]):
                batch = cpu.to(self.device)
                count = len(cpu.items)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                    loss, stats = self.objective(name, model, batch, rng, generator, totals)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{name} step {step} produced non-finite loss")
                (loss * count / self.hp["clips_per_update"]).backward()
                totals.add("loss", loss.detach(), count)
                processed += int(cpu.lengths.sum())
                tokens += int(cpu.available.unflatten(1, (-1, self.hp["patch"])).any(2).sum())
                for key, value in stats.items():
                    totals.add(key, value.detach(), count)
            grad = torch.nn.utils.clip_grad_norm_(trainable, common["grad_clip"],
                                                   error_if_nonfinite=True)
            optimizer.step()
            totals.add("grad_norm", grad)
            totals.add("frames_per_update", processed)
            totals.add("observed_patches_per_update", tokens)
            if name == "c1":
                model.update_teacher(step, steps, opts["ema_start"], opts["ema_end"])
            if step in snapshots:
                atomic_torch_save({"identity": self.identity, "model": model.state_dict(),
                                   "stage": name, "step": step},
                                  self.output / f"{name}.step{step:06d}.pt")
            if step == 1 or step % self.hp["validate_every"] == 0 or step == steps:
                result = self.validate(name, model, source, val)
                self.log(f"{name} step {step}/{steps} train={totals.values().get('loss'):.5f} "
                         f"val={result['macro_score']:.5f} lr={lr:.2g}")
                log = dict(stage=name, step=step, learning_rate=lr, train=totals.values(),
                           validation=result, elapsed_seconds=time.monotonic() - started)
                if self.device.type == "cuda":
                    log["peak_allocated_cuda_mib"] = torch.cuda.max_memory_allocated(self.device) / 2**20
                with (self.output / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(log, allow_nan=False) + "\n")
                totals = Means()
                state = {"identity": self.identity, "model": model.state_dict()}
                if result["macro_score"] < best_loss:
                    best_loss = result["macro_score"]
                    atomic_torch_save(state | {"step": step, "score": best_loss}, best_file)
                state.update(optimizer=optimizer.state_dict(), step=step, best_loss=best_loss,
                             numpy_rng=rng.bit_generator.state, generator=generator.get_state(),
                             torch_rng=torch.get_rng_state())
                if self.device.type == "cuda":
                    state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
                atomic_torch_save(state, latest)
        state = torch.load(best_file, map_location=self.device, weights_only=True)
        self.check_identity(state)
        model.load_state_dict(state["model"])
        model.eval()

    def rate(self, step, opts):
        warmup = opts["warmup"]
        if warmup and step <= warmup:
            return opts["lr"] * step / warmup
        fraction = (step - warmup) / max(1, opts["steps"] - warmup)
        floor = self.hp["optim"]["min_lr"]
        return floor + (opts["lr"] - floor) * (1 + math.cos(math.pi * fraction)) / 2

    def objective(self, name, model, batch, rng, generator, totals, *, validation=False):
        x = self.normalized(batch)
        if name == "c1":
            with torch.autocast(self.device.type, enabled=False):
                events = motion_events(batch.x, batch.available, batch.lengths, self.geometry,
                                       self.hp["fps"])
            mask = sample_masks(batch.available, batch.lengths, events, self.hp["patch"],
                                self.hp["mask"], rng, self.hp["fps"])
            for item, family, fallback, ratio, targets in zip(
                    batch.items, mask.family, mask.fallback, mask.ratios, mask.target_slots):
                tag = item["src"] + "/" + family
                totals.add(tag + "/fallback", fallback)
                totals.add(tag + "/mask_ratio", ratio)
                totals.add(tag + "/target_slots", targets)
            output = model(x, batch, mask.visible, diagnostic=validation)
            loss, samples = output[:2]
            for item, family, count, sample_loss in zip(batch.items, mask.family, mask.target_slots,
                                                       samples.cpu().tolist()):
                if count:
                    totals.add(item["src"] + "/" + family + "/loss", sample_loss)
            return loss, output[2] if validation else {}
        if name in {"c2", "c3"}:
            noise = 0.0
            if name == "c3" and not validation:
                noise = float(rng.choice(self.hp["stages"]["c3"]["noise_stds"]))
            pose = model(x, batch.available, batch.valid, noise, generator)
            return self.geometry.loss(pose, x, batch.available, batch.confidence,
                                      self.pose_stats, self.hp["fps"], self.hp["loss"])
        tokens, textmask, language = self.embed(batch.items)
        if name == "length":
            loss = duration_loss(model, tokens, textmask, language, batch.lengths)
            lengths = model.lengths(tokens, textmask, language, self.hp["max_frames"])
            return loss, {"mae_frames": (lengths - batch.lengths).abs().float().mean()}
        with torch.no_grad():
            latent, valid = self.codec.encode(x, batch.available, batch.valid)
        loss = flow_loss(model, self.codec.stats(latent), valid, tokens, textmask, language,
                         0.0 if validation else self.hp["flow"]["text_dropout"], generator)
        return loss, {}

    @torch.no_grad()
    def validate(self, name, model, source, clips):
        model.eval()
        rng = np.random.default_rng(self.seed + 100_000)
        gen = torch.Generator(device=self.device).manual_seed(self.seed + 100_000)
        values = {}
        for corpus in sorted({c.corpus for c in clips}):
            totals = Means()
            crop = max(self.hp["crop_lengths"]) if name == "c1" else None
            for cpu in source.sequential([c for c in clips if c.corpus == corpus], crop=crop):
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                    loss, stats = self.objective(name, model, cpu.to(self.device), rng, gen, totals,
                                                 validation=True)
                totals.add("loss", loss, len(cpu.items))
                for key, value in stats.items():
                    totals.add(key, value, len(cpu.items))
            values[corpus] = totals.values()
        key = "mae_frames" if name == "length" else "loss"
        return {"macro_score": float(np.mean([v[key] for v in values.values()])), "corpora": values}
