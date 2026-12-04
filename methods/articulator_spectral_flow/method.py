"""Text-only training and sampling for the SOKE/SignNMFlow benchmark."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from slp.config import compose, load_yaml
from slp.data.sign_smplx import load_sign_smplx_split, load_stats
from slp.evaluation.smplx_fk import smplx_dir
from slp.fingertip_fk import SigningEndpointLoss
from slp.method import BaseMethod
from slp.paths import PROJECT_ROOT
from slp.sign_text import TextEncoder
from slp.temporal_tensors import valid_mask

from .batching import LengthBucketBatches
from .flow import flow_loss, integrate
from .model import SpectralDiT
from .representation import PART_CHANNELS, WIDTH, PoseCodec, load_hand_offset
from .retrieval_context import DONOR_DC_CHANNELS, DonorAdapter, DonorBank, build_donor_bank, donor_start, lift_templates
from .rotation_path import RotationPath
from .semantic import SemanticFeatureLoss
from .text_cache import FrozenTextCache
from .spectral import SpectralGrid, TemporalGrid

LANGUAGES = {"phoenix": (0, 25.0), "csl": (1, 30.0), "how2sign": (2, 24.0)}
BENCHMARK_DATASETS = ("phoenix_smplx", "csl_smplx", "how2sign_smplx_soke")
SOURCE_HASHES = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in sorted(Path(__file__).resolve().parent.glob("*.py"))}


class MotionDataset(Dataset):
    def __init__(self, split, limit, seed):
        self.split = split
        indices = np.arange(len(split))
        if limit and limit < len(indices):
            indices = np.sort(np.random.default_rng(seed).choice(indices, limit, replace=False))
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = int(self.indices[index])
        return self.split.inputs[i], torch.from_numpy(self.split.targets[i])


def collate(rows):
    meta, motion = zip(*rows)
    lengths = torch.tensor([len(pose) for pose in motion])
    return list(meta), torch.nn.utils.rnn.pad_sequence(motion, batch_first=True), lengths


class Method(BaseMethod):
    def _setup(self):
        hp = self.hparams
        self.device = torch.device(hp["device"])
        if hp["flow"]["prediction"] not in {"target", "velocity"}:
            raise ValueError("flow.prediction must be target or velocity")
        trajectory = hp["flow"].get("trajectory_weight", 0.)
        if not np.isfinite(trajectory) or trajectory < 0:
            raise ValueError("trajectory weight must be finite and non-negative")
        self.stats_dir = PROJECT_ROOT / self.cfg["data"]["stats"]
        caption_response = hp["flow"].get("caption_response_weight", 0.)
        pairs = hp["flow"].get("caption_response_pairs", 4)
        if (not np.isfinite(caption_response) or caption_response < 0
                or (caption_response and (hp["flow"].get("band_normalization") or pairs < 1))):
            raise ValueError("caption-response loss requires a non-negative weight, "
                             "positive pair budget and no band normalization")
        rig_dir = smplx_dir()
        self.codec = PoseCodec(*load_stats(str(self.stats_dir)), load_hand_offset(rig_dir)).to(self.device)
        path_mode = hp["flow"].get("rotation_path", "linear")
        self.rotation_path = None
        if path_mode != "linear":
            flow = hp["flow"]
            if (flow["prediction"] != "target" or flow["coupling"] != "independent"
                    or flow.get("band_normalization") or hp["sampler"]["solver"] != "euler"):
                raise ValueError("rotation paths require target prediction, independent coupling, "
                                 "no band normalization and a replanned Euler sampler")
            self.rotation_path = RotationPath(self.codec, path_mode)
        self.text = TextEncoder(**hp["text"]).to(self.device)
        text_layers = hp["optimization"].get("text_last_layers", 0)
        if text_layers:
            self.text.unfreeze_last_layers(text_layers)
        self.net = SpectralDiT(text_dim=self.text.output_dim, **hp["model"]).to(self.device)
        self.retrieval_adapter = None
        self.donor_bank = None
        self.retrieval_tokens = hp.get("retrieval_tokens", 0)
        self.retrieval_representative = hp.get("retrieval_representative", "first")
        if self.retrieval_representative not in {"first", "medoid"}:
            raise ValueError("retrieval_representative must be first or medoid")
        if self.retrieval_representative != "first" and not self.retrieval_tokens:
            raise ValueError("donor selection requires a retrieval bank")
        self.retrieval_source_time = hp.get("retrieval_source_time", 0.)
        self.retrieval_proximal_gain = hp.get("retrieval_proximal_gain", 1.)
        self.retrieval_dc_gain = hp.get("retrieval_dc_gain", 1.)
        self.retrieval_dynamics_gain = hp.get("retrieval_dynamics_gain", 1.)
        self.retrieval_source_dropout = hp.get("retrieval_source_dropout", 0.)
        self.retrieval_source_uniform_mix = hp.get("retrieval_source_uniform_mix", 0.)
        source_probabilities = (self.retrieval_source_dropout, self.retrieval_source_uniform_mix)
        if (not all(0. <= probability < 1. for probability in source_probabilities)
                or (any(source_probabilities) and not self.retrieval_source_time)
                or all(source_probabilities)):
            raise ValueError("donor dropout and uniform mixing are exclusive and require donor-source flow")
        donor_gains = (self.retrieval_proximal_gain, self.retrieval_dc_gain, self.retrieval_dynamics_gain)
        donor_gains += tuple(hp["sampler"].get(key, 1.)
                             for key in ("retrieval_gain", "retrieval_dc_gain", "retrieval_dynamics_gain"))
        if (not all(0. <= gain <= 1. for gain in donor_gains)
                or (any(gain != 1. for gain in donor_gains) and not self.retrieval_source_time)):
            raise ValueError("donor gains in [0,1] require the donor source when non-unit")
        dc_part = hp["sampler"].get("retrieval_dc_part", "all")
        if dc_part != "all" and (dc_part not in DONOR_DC_CHANNELS or not self.retrieval_source_time):
            raise ValueError("a regional DC gain requires a donor-source model and an arms or hands region")
        if self.retrieval_tokens < 0 or (self.retrieval_tokens and hp["optimization"].get("multilingual")):
            raise ValueError("retrieval requires a non-negative template size and monolingual data")
        if (not 0 <= self.retrieval_source_time < 1 or
                (self.retrieval_source_time and (not self.retrieval_tokens or self.rotation_path
                 or hp["flow"]["prediction"] != "target" or hp["flow"].get("band_normalization")
                 or hp["flow"]["coupling"] != "independent" or hp["flow"]["text_dropout"]
                 or caption_response or hp["sampler"]["guidance"] != 1
                 or hp["sampler"].get("detail_guidance") not in {None, 1}))):
            raise ValueError("donor source requires train retrieval, ambient independent endpoint flow, "
                             "no band normalization, caption-response loss, dropout or guidance")
        if self.retrieval_tokens and not self.retrieval_source_time:
            with torch.random.fork_rng(devices=[]):
                self.retrieval_adapter = DonorAdapter(WIDTH, self.net.width, hp["model"]["heads"],
                                                       self.retrieval_tokens).to(self.device)
        self.band_scale = None
        self.semantic_teacher = None
        self.text_cache = None
        if hp["flow"].get("band_normalization", False) and self.net.mode not in {"spectral", "temporal"}:
            raise ValueError("band normalization requires two temporal grids")

    def _make_rig(self):
        flow = self.hparams["flow"]
        full_hands = any(flow.get(key, 0.) > 0 for key in ("handshape_weight", "endpoint_jpe_weight"))
        rig = SigningEndpointLoss(str(self.stats_dir), full_hands=full_hands)
        return rig.requires_grad_(False).eval().to(self.device)

    def _condition(self, meta, *, cache=False):
        language, fps = zip(*(LANGUAGES[row["src"]] for row in meta), strict=True)
        language = torch.tensor(language, device=self.device)
        fps = torch.tensor(fps, device=self.device)
        captions = [row["text"] for row in meta]
        encode = self.text_cache.encode if cache and self.text_cache is not None else self.text
        tokens, mask = encode(captions, language)
        text, log_length = self.net.condition(tokens, mask, language)
        if self.retrieval_adapter is not None and (cache or self.hparams["sampler"].get("use_retrieval", True)):
            templates, present = self.donor_bank.encode(captions, self.device)
            text = self.retrieval_adapter(text, templates, present)
        return text, mask, log_length, fps

    def _source_motion(self, meta, lengths, fps, frames, *, dc_scale=1., dynamics_scale=1.):
        templates, present = self.donor_bank.encode([row["text"] for row in meta], self.device)
        return lift_templates(templates, present, lengths, frames, fps,
                              self.hparams["flow"]["cutoff_hz"], SpectralGrid,
                              proximal_gain=self.retrieval_proximal_gain,
                              dc_gain=self.retrieval_dc_gain * dc_scale,
                              dynamics_gain=self.retrieval_dynamics_gain * dynamics_scale)

    def prepare_start(self, noise, meta, lengths, fps):
        time = self.retrieval_source_time
        if not time:
            return noise, 0.
        sampler = self.hparams["sampler"]
        gain = sampler.get("retrieval_gain", 1.)
        dc_scale = sampler.get("retrieval_dc_gain", 1.)
        dc_part = sampler.get("retrieval_dc_part", "all")
        dynamics_scale = sampler.get("retrieval_dynamics_gain", 1.)
        motion = None
        if gain and (dc_scale or dynamics_scale or dc_part != "all") and sampler.get("use_retrieval", True):
            if dc_scale != 1. and dc_part != "all":
                channel_scales = noise.new_ones(noise.shape[-1])
                channel_scales[list(DONOR_DC_CHANNELS[dc_part])] = dc_scale
                dc_scale = channel_scales
            motion = self._source_motion(meta, lengths, fps, noise.shape[1],
                                         dc_scale=dc_scale, dynamics_scale=dynamics_scale)
            if gain != 1.:
                motion = motion * gain
        return donor_start(noise, motion, time), time

    def _grid(self, lengths, frames, fps):
        if self.net.mode not in {"spectral", "temporal"}:
            return None
        grid = SpectralGrid if self.net.mode == "spectral" else TemporalGrid
        return grid(lengths, frames, fps, self.hparams["flow"]["cutoff_hz"])

    @torch.no_grad()
    def _fit_scale(self, dataset, limit):
        indices = np.round(np.linspace(0, len(dataset) - 1, min(limit, len(dataset)))).astype(int)
        sums = torch.zeros(WIDTH, dtype=torch.float64, device=self.device)
        squares = torch.zeros_like(sums)
        count = 0
        log_lengths = []
        for i in indices:
            _, pose = dataset[i]
            x = self.codec.physical_columns(pose.to(self.device)).double()
            sums += x.sum(0)
            squares += x.square().sum(0)
            count += len(pose)
            log_lengths.append(np.log(len(pose)))
        self.net.length_head[-1].bias.fill_(float(np.mean(log_lengths)))
        self.net.length_head[-1].weight.zero_()
        center = sums / count
        scale = (squares / count - center.square()).clamp_min(.05**2).sqrt()
        self.codec.center.copy_(center)
        self.codec.scale.copy_(scale)

    @torch.no_grad()
    def _fit_band_scale(self, train, limit, batch_size):
        indices = np.round(np.linspace(0, len(train) - 1, min(limit, len(train)))).astype(int)
        energy = torch.zeros(WIDTH, device=self.device, dtype=torch.float64)
        dimensions = 0
        for start in range(0, len(indices), batch_size):
            meta, pose, lengths = collate([train[int(i)] for i in indices[start:start + batch_size]])
            pose, lengths = pose.to(self.device), lengths.to(self.device)
            fps = torch.tensor([LANGUAGES[row["src"]][1] for row in meta], device=self.device)
            grid = self._grid(lengths, pose.shape[1], fps)
            _, high = grid.split(self.codec.encode(pose))
            energy += high.square().sum((0, 1)).double()
            dimensions += int((lengths - grid.low_lengths).sum())
        if dimensions == 0:
            raise ValueError("training clips have no detail coordinates")
        self.band_scale = torch.ones(WIDTH, device=self.device)
        for part in PART_CHANNELS:
            # Pool within each articulator, preserving relative channel and phase content.
            scale = (energy[list(part)].mean() / dimensions).sqrt().clamp(.2, 1)
            self.band_scale[list(part)] = scale.float()
        self.ctx.logger.info("Detail scale by articulator: %s",
                             [round(float(self.band_scale[part[0]]), 3) for part in PART_CHANNELS])

    def _batch_loss(self, batch, rig=None, generator=None):
        meta, pose, lengths = batch
        pose, lengths = pose.to(self.device), lengths.to(self.device)
        mask = valid_mask(lengths, pose.shape[1])
        target = self.codec.encode(pose)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                            enabled=self.hparams["optimization"]["bf16"] and self.device.type == "cuda"):
            text, text_mask, log_length, fps = self._condition(meta, cache=True)
            grid = self._grid(lengths, pose.shape[1], fps)
            flow_cfg = self.hparams["flow"]
            losses = flow_cfg if self.net.training else {**flow_cfg, "text_dropout": 0, "coupling": "independent"}
            caption_data = (meta, self._grid) if self.net.training and losses.get("caption_response_weight") else None
            donor_motion = (self._source_motion(meta, lengths, fps, pose.shape[1])
                            if self.retrieval_source_time else None)
            loss, terms = flow_loss(self.net, self.codec, text, text_mask, target,
                                    lengths, fps, mask, grid, losses, rig, generator, self.band_scale,
                                    self.semantic_teacher if self.net.training else None,
                                    self.rotation_path, caption_data=caption_data, donor_motion=donor_motion,
                                    source_time=self.retrieval_source_time,
                                    source_dropout=self.retrieval_source_dropout if self.net.training else 0.,
                                    source_uniform_mix=(self.retrieval_source_uniform_mix
                                                        if self.net.training else 0.))
            terms["length"] = F.smooth_l1_loss(log_length.float(), lengths.float().log(), beta=.2)
            loss = loss + self.hparams["optimization"]["length_weight"] * terms["length"]
        return loss, terms

    def _datasets(self, train, val):
        opt = self.hparams["optimization"]
        if not opt.get("multilingual", False):
            return (MotionDataset(train, opt["train_limit"], self.ctx.seed),
                    MotionDataset(val, opt["val_limit"], self.ctx.seed + 1))
        train_sets, val_sets = [], []
        for dataset in BENCHMARK_DATASETS:
            cfg = compose(self.cfg["method_name"], dataset, [])
            if (PROJECT_ROOT / cfg["data"]["stats"]).resolve() != self.stats_dir.resolve():
                raise ValueError("multilingual training requires a shared SOKE normalization")
            is_current = cfg["data"] == self.cfg["data"]
            tr = train if is_current else load_sign_smplx_split(cfg, "train")
            va = val if is_current else load_sign_smplx_split(cfg, "val")
            train_sets.append(MotionDataset(tr, opt["train_limit"], self.ctx.seed))
            val_sets.append(MotionDataset(va, opt["val_limit"], self.ctx.seed + 1))
        return ConcatDataset(train_sets), ConcatDataset(val_sets)

    def fit(self, train, val):
        hp = self.hparams
        self._setup()
        (self.ctx.run_dir / "method_source_hashes.json").write_text(json.dumps(SOURCE_HASHES, indent=2) + "\n")
        opt = hp["optimization"]
        selection = opt.get("selection", "best_flow")
        if selection not in {"best_flow", "last"}:
            raise ValueError("optimization.selection must be best_flow or last")
        if cache_mib := opt.get("text_cache_mib", 0):
            self.text_cache = FrozenTextCache(self.text, cache_mib)
        if hp["flow"].get("semantic_weight", 0):
            if opt.get("multilingual"):
                raise ValueError("semantic supervision currently requires the monolingual teacher")
            path = hp["flow"].get("semantic_checkpoint")
            if not path or hp["flow"]["semantic_weight"] < 0:
                raise ValueError("semantic supervision requires a checkpoint and positive weight")
            self.semantic_teacher = SemanticFeatureLoss.load(PROJECT_ROOT / path).to(self.device)
        tr, va = self._datasets(train, val)
        if opt["epochs"] < 1 or opt["scale_clips"] < 1:
            raise ValueError("training requires positive epochs and scale_clips")
        if not len(tr) or not len(va):
            raise ValueError("flow training requires non-empty train and dev splits")
        resume = opt["resume_from"]
        initialize = opt.get("initialize_from")
        if resume and initialize:
            raise ValueError("choose resume_from or initialize_from")
        if initialize:
            self._initialize_from(PROJECT_ROOT / initialize)
        elif resume is None:
            self._fit_scale(tr, opt["scale_clips"])
            if hp["flow"].get("band_normalization", False):
                self._fit_band_scale(tr, opt["scale_clips"], opt["batch_size"])
        if self.retrieval_tokens:
            if resume:
                self._load_donor_bank(PROJECT_ROOT / resume)
            elif self.donor_bank is None:
                fps = LANGUAGES[self.cfg["data"]["source"]][1]
                self.donor_bank = build_donor_bank(
                    tr, collate, self.codec, SpectralGrid, tokens=hp["retrieval_tokens"],
                    fps=fps, cutoff=hp["flow"]["cutoff_hz"], device=self.device,
                    batch_size=opt["batch_size"], representative=self.retrieval_representative,
                )
                self.ctx.logger.info("Train retrieval bank: %d templates, representative=%s",
                                     len(self.donor_bank.captions), self.retrieval_representative)
            self._save_donor_bank()
        geometry_weights = [hp["flow"].get(key, 0.)
                            for key in ("fk_weight", "handshape_weight", "endpoint_jpe_weight")]
        if any(not np.isfinite(weight) or weight < 0 for weight in geometry_weights):
            raise ValueError("FK, handshape and endpoint JPE weights must be finite and non-negative")
        rig = self._make_rig() if any(geometry_weights) else None
        order = torch.Generator().manual_seed(self.ctx.seed)
        if bucket_window := opt.get("bucket_window_batches", 0):
            lengths = [len(tr[i][1]) for i in range(len(tr))]
            batch_sampler = LengthBucketBatches(lengths, opt["batch_size"], bucket_window, order)
            dl = DataLoader(tr, batch_sampler=batch_sampler, generator=order, collate_fn=collate)
            self.ctx.logger.info("Length bucketing uses windows of %d batches", bucket_window)
        else:
            dl = DataLoader(tr, opt["batch_size"], shuffle=True, generator=order, collate_fn=collate)
        vl = DataLoader(va, opt["batch_size"], collate_fn=collate)
        groups = [{"params": self.net.parameters()}]
        if self.retrieval_adapter is not None:
            groups.append({"params": self.retrieval_adapter.parameters()})
        if self.text.trained:
            groups.append({"params": [p for p in self.text.parameters() if p.requires_grad],
                           "lr": opt["text_lr"]})
        optimizer = torch.optim.AdamW(groups, lr=opt["lr"], weight_decay=opt["weight_decay"])
        step, start_epoch, best = 0, 0, float("inf")
        if resume is not None:
            resume = PROJECT_ROOT / Path(resume)
            state = torch.load(resume / "training.pt", weights_only=True, map_location="cpu")
            if state["signature"] != self._training_signature():
                raise ValueError("resume requires the same dataset, seed, architecture and training settings")
            self._restore(state["motion"])
            optimizer.load_state_dict(state["optimizer"])
            order.set_state(state["order_rng"])
            torch.set_rng_state(state["torch_rng"])
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], self.device)
            step, start_epoch, best = state["step"], state["epoch"], state["best"]
            destination = self.ctx.ckpt_dir / "model.pt"
            if (resume / "model.pt").resolve() != destination.resolve():
                temp = destination.with_suffix(".tmp")
                shutil.copyfile(resume / "model.pt", temp)
                temp.replace(destination)
            self.ctx.logger.info("Resuming from epoch %d, step %d", start_epoch, step)
        self.ctx.logger.info("ASF %s, train=%d dev=%d denoiser=%.2fM", self.net.mode,
                             len(tr), len(va), sum(p.numel() for p in self.net.parameters()) / 1e6)
        for epoch in range(start_epoch, opt["epochs"]):
            self.net.train()
            self.text.train()
            for batch in dl:
                optimizer.zero_grad(set_to_none=True)
                loss, terms = self._batch_loss(batch, rig)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for group in optimizer.param_groups for p in group["params"]],
                    opt["grad_clip"], error_if_nonfinite=True,
                )
                optimizer.step()
                step += 1
                if step == 1 or step % opt["log_every"] == 0:
                    self.ctx.log_metrics({"train_loss": float(loss.detach()),
                                          **{f"train_{k}": float(v.detach()) for k, v in terms.items()}}, step)
            self.net.eval()
            self.text.eval()
            with torch.no_grad():
                noise = torch.Generator(device=self.device).manual_seed(self.ctx.seed + 10_000)
                scores = []
                for batch in vl:
                    _, terms = self._batch_loss(batch, generator=noise)
                    scores.append((len(batch[0]), float(terms["flow"])))
                score = sum(n * x for n, x in scores) / len(va)
            self.ctx.log_metrics({"epoch": epoch + 1, "val_flow": score}, step)
            if score < best or selection == "last":
                best = min(best, score)
                self.save()
            self._save_atomic({
                "signature": self._training_signature(), "motion": self._state(),
                "optimizer": optimizer.state_dict(), "order_rng": order.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
                "step": step, "epoch": epoch + 1, "best": best,
            }, self.ctx.ckpt_dir / "training.pt")
        self.load(self.ctx.ckpt_dir)
        self.text_cache = None

    def _initialize_from(self, checkpoints):
        source = load_yaml(checkpoints.parent / "config.yaml")
        previous = source["method"]
        if source["data"] != self.cfg["data"]:
            raise ValueError("checkpoint initialization requires the same data protocol")
        if any(previous[key] != self.hparams[key] for key in ("model", "text")):
            raise ValueError("checkpoint initialization requires identical model and text layouts")
        flow_keys = ("prediction", "cutoff_hz", "band_normalization")
        if any(previous["flow"].get(key, False) != self.hparams["flow"].get(key, False)
               for key in flow_keys):
            raise ValueError("checkpoint initialization requires unchanged flow coordinates")
        before_tail = previous["optimization"].get("text_last_layers", 0)
        if before_tail not in (0, self.text.tuned_tail):
            raise ValueError("initialize with the same text suffix or a frozen source encoder")
        state = torch.load(checkpoints / "model.pt", weights_only=True, map_location="cpu")
        self._restore(state, initialize_text_tail=bool(self.text.tuned_tail and not before_tail),
                      initialize_retrieval=self.retrieval_tokens > 0 and "retrieval_adapter" not in state)
        if "retrieval_adapter" in state or state.get("retrieval_source_time"):
            self._load_donor_bank(checkpoints)
        self.ctx.logger.info("Initializing weights from %s with a fresh optimizer", checkpoints)

    def _training_signature(self):
        signature = {key: self.hparams[key] for key in ("device", "model", "flow", "text")}
        optional_flow = {
            "band_normalization", "semantic_weight", "semantic_checkpoint",
            "handshape_weight", "trajectory_weight", "caption_response_weight", "endpoint_jpe_weight",
        }
        signature["flow"] = {k: v for k, v in signature["flow"].items()
                             if k not in optional_flow or v}
        if not signature["flow"].get("caption_response_weight"):
            signature["flow"].pop("caption_response_pairs", None)
        if signature["flow"].get("rotation_path") == "linear":
            del signature["flow"]["rotation_path"]
        excluded = {"epochs", "resume_from", "initialize_from", "log_every"}
        if not self.hparams["optimization"].get("multilingual"):
            excluded.add("multilingual")
        if not self.hparams["optimization"].get("bucket_window_batches"):
            excluded.add("bucket_window_batches")
        if not self.hparams["optimization"].get("text_cache_mib"):
            excluded.add("text_cache_mib")
        if not self.hparams["optimization"].get("text_last_layers"):
            excluded.add("text_last_layers")
        if self.hparams["optimization"].get("selection", "best_flow") == "best_flow":
            excluded.add("selection")
        signature["optimization"] = {k: v for k, v in self.hparams["optimization"].items()
                                     if k not in excluded}
        if self.retrieval_tokens:
            signature["retrieval_tokens"] = self.retrieval_tokens
            if self.retrieval_representative != "first":
                signature["retrieval_representative"] = self.retrieval_representative
        if self.retrieval_source_time:
            signature["retrieval_source_time"] = self.retrieval_source_time
            if self.retrieval_source_dropout:
                signature["retrieval_source_dropout"] = self.retrieval_source_dropout
            if self.retrieval_source_uniform_mix:
                signature["retrieval_source_uniform_mix"] = self.retrieval_source_uniform_mix
            for key in ("retrieval_proximal_gain", "retrieval_dc_gain", "retrieval_dynamics_gain"):
                if getattr(self, key) != 1.:
                    signature[key] = getattr(self, key)
        return {"seed": self.ctx.seed, "data": self.cfg["data"], **signature}

    @staticmethod
    def _save_atomic(state, path):
        temp = path.with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(path)

    def _state(self):
        state = {"version": 1, "net": self.net.state_dict(), "codec": self.codec.state_dict()}
        if self.text.tuned_tail:
            state["text_tail"] = {name: value.detach() for name, value in self.text.named_parameters()
                                  if value.requires_grad}
        elif self.text.trained:
            state["text"] = self.text.state_dict()
        if self.band_scale is not None:
            state["band_scale"] = self.band_scale
        if getattr(self, "retrieval_adapter", None) is not None:
            state["retrieval_adapter"] = self.retrieval_adapter.state_dict()
        if getattr(self, "retrieval_source_time", 0.):
            state["retrieval_source_time"] = self.retrieval_source_time
            for key in ("retrieval_proximal_gain", "retrieval_dc_gain", "retrieval_dynamics_gain"):
                state[key] = getattr(self, key)
        return state

    def _save_donor_bank(self):
        path = self.ctx.ckpt_dir / "retrieval_bank.pt"
        if self.donor_bank is not None and not path.exists():
            self._save_atomic(self.donor_bank.state(), path)

    def _load_donor_bank(self, ckpt_dir):
        state = torch.load(Path(ckpt_dir) / "retrieval_bank.pt", weights_only=True, map_location="cpu")
        expected_shape = (self.hparams["retrieval_tokens"], WIDTH)
        if tuple(state["templates"].shape[1:]) != expected_shape:
            raise ValueError("retrieval bank shape does not match checkpoint configuration")
        representative = state.get("representative", "first")
        if representative != self.retrieval_representative:
            raise ValueError("retrieval bank representative does not match configuration")
        self.donor_bank = DonorBank(**state)

    def save(self):
        self._save_donor_bank()
        self._save_atomic(self._state(), self.ctx.ckpt_dir / "model.pt")

    def _restore(self, state, *, initialize_text_tail=False, initialize_retrieval=False):
        if state["version"] != 1:
            raise ValueError("unsupported checkpoint version")
        self.net.load_state_dict(state["net"])
        self.codec.load_state_dict(state["codec"])
        band_scale = state.get("band_scale")
        self.band_scale = band_scale.to(self.device) if band_scale is not None else None
        if self.text.tuned_tail:
            tuned = {name: value for name, value in self.text.named_parameters() if value.requires_grad}
            if not initialize_text_tail:
                updates = state.get("text_tail", {})
                if tuned.keys() != updates.keys() or any(
                    updates[name].shape != tensor.shape for name, tensor in tuned.items()
                ):
                    raise ValueError("checkpoint text suffix does not match configured trainable layers")
                with torch.no_grad():
                    for name, tensor in tuned.items():
                        tensor.copy_(updates[name])
        elif self.text.trained:
            self.text.load_state_dict(state["text"])
        elif "text_tail" in state or "text" in state:
            raise ValueError("checkpoint contains tuned text weights but evaluation encoder is frozen")
        adapter = getattr(self, "retrieval_adapter", None)
        if adapter is not None and "retrieval_adapter" in state:
            adapter.load_state_dict(state["retrieval_adapter"])
        elif (adapter is not None and not initialize_retrieval) or "retrieval_adapter" in state:
            raise ValueError("retrieval adapter checkpoint does not match configuration")
        source_time = getattr(self, "retrieval_source_time", 0.)
        stored_time = state.get("retrieval_source_time", 0.)
        if stored_time != source_time and (stored_time or not initialize_retrieval):
            raise ValueError("checkpoint donor source interval mismatch")
        gain_fields = ("retrieval_proximal_gain", "retrieval_dc_gain", "retrieval_dynamics_gain")
        if stored_time and any(state.get(key, 1.) != getattr(self, key) for key in gain_fields):
            raise ValueError("checkpoint donor source gain mismatch")
        self.net.eval()
        self.text.eval()

    def load(self, ckpt_dir):
        if not hasattr(self, "net"):
            self._setup()
        state = torch.load(Path(ckpt_dir) / "model.pt", weights_only=True, map_location="cpu")
        self._restore(state)
        if self.retrieval_tokens:
            self._load_donor_bank(ckpt_dir)

    def _noise(self, meta, lengths, frames):
        values = []
        for row, length in zip(meta, lengths.tolist(), strict=True):
            key = f"{self.ctx.seed}:{row.get('name', row['text'])}"
            seed = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little")
            generator = torch.Generator(device=self.device).manual_seed(seed)
            value = torch.randn(length, WIDTH, generator=generator, device=self.device)
            values.append(F.pad(value, (0, 0, 0, frames - length)))
        return torch.stack(values)

    def _predicted_lengths(self, log_lengths):
        sample = self.hparams["sampler"]
        return log_lengths.float().exp().round().clamp(sample["min_frames"], sample["max_frames"]).long()

    @torch.no_grad()
    def sample_condition(self, text, text_mask, lengths, fps, noise, *, initial_time=0.):
        """Decode conditional samples from caller-specified durations and starting states."""
        hp = self.hparams
        sample = hp["sampler"]
        frames = noise.shape[1]
        mask = valid_mask(lengths, frames)
        grid = self._grid(lengths, frames, fps)
        detail = sample.get("detail_guidance")
        guidance_grid = None
        if detail is not None and detail != sample["guidance"]:
            guidance_grid = (grid if self.net.mode == "spectral" else
                             SpectralGrid(lengths, frames, fps, hp["flow"]["cutoff_hz"]))
        motion = integrate(self.net, noise, text, text_mask, lengths, fps, mask, grid,
                           steps=sample["steps"], solver=sample["solver"],
                           prediction=hp["flow"]["prediction"], guidance=sample["guidance"],
                           detail_guidance=detail, guidance_grid=guidance_grid,
                           rotation_path=self.rotation_path, guidance_steps=sample.get("guidance_steps"),
                           initial_time=initial_time, time_grid_power=sample.get("time_grid_power", 1.))
        if self.band_scale is not None:
            motion = grid.scale_detail(motion, self.band_scale)
        return self.codec.decode(motion)

    @torch.no_grad()
    def predict(self, inputs):
        self.net.eval()
        self.text.eval()
        hp = self.hparams
        sample = hp["sampler"]
        output = []
        for i in range(0, len(inputs), sample["batch_size"]):
            meta = inputs[i:i + sample["batch_size"]]
            text, text_mask, log_len, fps = self._condition(meta)
            lengths = self._predicted_lengths(log_len)
            noise = self._noise(meta, lengths, int(lengths.max()))
            state, arrival = self.prepare_start(noise, meta, lengths, fps)
            poses = self.sample_condition(text, text_mask, lengths, fps, state,
                                          initial_time=arrival).cpu().numpy()
            output.extend(poses[j, :length].copy() for j, length in enumerate(lengths.tolist()))
        if hp["export_predictions"] and inputs:
            path = self.ctx.run_dir / "predictions.npz"
            temp = path.with_suffix(".tmp")
            names = [row["name"].replace("/", "__") for row in inputs]
            if len(set(names)) != len(names):
                raise ValueError("prediction archive requires unique clip names")
            with temp.open("wb") as file:
                np.savez_compressed(file, **dict(zip(names, output, strict=True)))
            temp.replace(path)
        return output
