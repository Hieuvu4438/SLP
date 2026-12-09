"""Update-based, exact-resumable training loop shared across JEPA, Full-H, AE, and Flow stages.

Preserves the full planned LR/EMA horizon across multi-fidelity rung resumes (05 §6),
records GPU wall time / valid frames / target slots, and supports exact RNG state restore.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset

from .data import BalancedCorpusSampler, Batch, ConcatSplit, collate_microbatches


@dataclass
class RunContext:
    run_dir: Path
    seed: int
    logger: logging.Logger

    @property
    def ckpt_dir(self) -> Path:
        path = self.run_dir / "checkpoints"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def log_metrics(self, metrics: dict, step: int) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": step, **metrics}) + "\n")
        self.logger.info(
            "step=%d %s",
            step,
            " ".join(
                f"{k}={v:.4g}" if isinstance(v, (int, float)) else f"{k}={v}"
                for k, v in metrics.items()
            ),
        )


def capture_rng_state(device: torch.device | None = None) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None, device: torch.device | None = None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.random.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available() and (device is None or device.type == "cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


class ResumableBatchSampler:
    """Deterministic epoch-shuffled batch sampler supporting O(1) skip to ``start_batch``."""

    def __init__(self, n_items: int, batch_size: int, seed: int, start_batch: int = 0):
        self.n_items = int(n_items)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.batches_per_epoch = max(1, math.ceil(self.n_items / self.batch_size))
        self.epoch = int(start_batch) // self.batches_per_epoch
        self.offset_in_epoch = int(start_batch) % self.batches_per_epoch

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch * 1_000_003)
        perm = torch.randperm(self.n_items, generator=rng).tolist()
        start_b = self.offset_in_epoch
        self.offset_in_epoch = 0
        self.epoch += 1
        for b in range(start_b, self.batches_per_epoch):
            s = b * self.batch_size
            yield perm[s : s + self.batch_size]

    def __len__(self) -> int:
        return self.batches_per_epoch


def make_loader(data: Dataset, cfg: dict, workers: int, device: torch.device, seed: int,
                shuffle: bool, *, corpus_sampling: str = "concat",
                balanced_alpha: float = 0.5, start_batch: int = 0) -> DataLoader:
    batch_size = int(cfg["batch_size"])
    if (
        shuffle
        and corpus_sampling == "balanced"
        and hasattr(data, "split")
        and isinstance(data.split, ConcatSplit)
        and len(data.split.splits) > 1
    ):
        sampler = BalancedCorpusSampler(data.split, len(data), seed=seed, alpha=balanced_alpha)
        batches_per_epoch = max(1, math.ceil(len(data) / batch_size))
        sampler.set_epoch(int(start_batch) // batches_per_epoch)
        return DataLoader(
            data,
            batch_size=batch_size,
            shuffle=False,
            sampler=sampler,
            num_workers=int(workers),
            collate_fn=partial(collate_microbatches, microbatch=int(cfg["microbatch"])),
            pin_memory=device.type == "cuda",
            persistent_workers=int(workers) > 0,
            drop_last=False,
        )

    if shuffle and start_batch >= 0:
        batch_sampler = ResumableBatchSampler(len(data), batch_size, seed=int(seed), start_batch=int(start_batch))
        return DataLoader(
            data,
            batch_sampler=batch_sampler,
            num_workers=int(workers),
            collate_fn=partial(collate_microbatches, microbatch=int(cfg["microbatch"])),
            pin_memory=device.type == "cuda",
            persistent_workers=int(workers) > 0,
        )

    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(workers),
        collate_fn=partial(collate_microbatches, microbatch=int(cfg["microbatch"])),
        pin_memory=device.type == "cuda",
        persistent_workers=int(workers) > 0,
        generator=torch.Generator().manual_seed(int(seed)),
        drop_last=False,
    )


def precision_context(device: torch.device, precision: str):
    if precision == "bf16" and device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU cannot use BF16; set method.precision=fp32")
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def lr_factor(step: int, warmup: int, total: int, floor: float) -> float:
    """Linear warmup then cosine decay over the FULL planned horizon ``total``."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def make_optimizer(params, cfg: dict, extra: tuple[list, float] | None = None
                   ) -> torch.optim.AdamW:
    """AdamW without weight decay on 1-D params (biases, LayerNorm gains, embeddings)."""
    def split(ps, lr):
        ps = [p for p in ps if p.requires_grad]
        return [
            {"params": [p for p in ps if p.ndim >= 2], "weight_decay": float(cfg["weight_decay"]), "lr": lr},
            {"params": [p for p in ps if p.ndim < 2], "weight_decay": 0.0, "lr": lr},
        ]

    params = list({id(p): p for p in params if p.requires_grad}.values())
    groups = split(params, float(cfg["lr"]))
    if extra is not None:
        seen = {id(p) for p in params}
        slow = list({id(p): p for p in extra[0] if id(p) not in seen}.values())
        groups += split(slow, float(cfg["lr"]) * float(extra[1]))
    active = [g for g in groups if g["params"]]
    if not active:
        raise ValueError("No trainable parameters")
    return torch.optim.AdamW(active, lr=float(cfg["lr"]), betas=tuple(cfg["betas"]))


def batch_losses(batch: list[Batch], criterion: Callable[[Batch], dict], device: torch.device,
                 precision: str, backward: bool) -> dict[str, Tensor]:
    """Exact sample-weighted accumulation across microbatches."""
    count = sum(len(item.lengths) for item in batch)
    averaged: dict[str, Tensor] = {}
    sum_keys = {"valid_frames", "target_slots"}
    for item in batch:
        weight = len(item.lengths) / max(1, count)
        with precision_context(device, precision):
            losses = criterion(item.to(device))
        if backward:
            (weight * losses["loss"]).backward()
        for key, value in losses.items():
            val = value.detach().float()
            if key in sum_keys:
                averaged[key] = averaged.get(key, val.new_zeros(())) + val
            else:
                averaged[key] = averaged.get(key, val.new_zeros(())) + weight * val
    return averaged


@torch.no_grad()
def evaluate_loader(loader: DataLoader, criterion: Callable[[Batch], dict], device: torch.device,
                    precision: str) -> dict[str, float]:
    totals: dict[str, Tensor] = {}
    count = 0
    sum_keys = {"valid_frames", "target_slots"}
    for batch in loader:
        items = sum(len(item.lengths) for item in batch)
        for key, value in batch_losses(batch, criterion, device, precision, False).items():
            if key in sum_keys:
                totals[key] = totals.get(key, value.new_zeros(())) + value
            else:
                totals[key] = totals.get(key, value.new_zeros(())) + items * value
        count += items
    out: dict[str, float] = {}
    for key, total in totals.items():
        out[key] = total.item() if key in sum_keys else (total / max(1, count)).item()
    return out


def train_stage(
    name: str,
    train: DataLoader,
    cfg: dict,
    optimizer: torch.optim.Optimizer,
    models: tuple[torch.nn.Module, ...],
    loss: Callable[[Batch], dict],
    device: torch.device,
    precision: str,
    ctx: RunContext,
    *,
    validate: Callable[[], dict[str, float]] | None = None,
    select: str | None = None,
    save: Callable[[int], None] | None = None,
    after_step: Callable[[int], None] | None = None,
    snapshot_steps: set[int] | None = None,
    on_snapshot: Callable[[int], None] | None = None,
    start_step: int = 0,
    stop_step: int | None = None,
    planned_total: int | None = None,
    base_lrs: list[float] | None = None,
    patience: int | None = None,
    min_early_stop: int = 0,
    initial_best: float = math.inf,
    initial_best_step: int | None = None,
    initial_elapsed_s: float = 0.0,
    initial_valid_frames: int = 0,
    initial_target_slots: int = 0,
    step_criterion_hook: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Run updates from ``start_step`` to ``stop_step`` while keeping ``planned_total`` horizon."""
    planned = int(planned_total if planned_total is not None else cfg["updates"])
    target_stop = int(stop_step if stop_step is not None else planned)
    if base_lrs is None:
        base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    params = [p for group in optimizer.param_groups for p in group["params"]]

    best = float(initial_best)
    best_step = initial_best_step
    bad_evals = 0
    running: dict[str, Tensor] = {}
    since = 0
    valid_frames_total = int(initial_valid_frames)
    target_slots_total = int(initial_target_slots)
    elapsed_s = float(initial_elapsed_s)
    snaps = set(snapshot_steps or ())
    last_val: dict[str, float] = {}

    iterator = iter(train)
    t_start = time.perf_counter()

    for step in range(int(start_step), target_stop):
        for model in models:
            model.train()
        batch = next(iterator, None)
        if batch is None:
            iterator = iter(train)
            batch = next(iterator)

        factor = lr_factor(step, int(cfg["warmup_updates"]), planned, float(cfg["min_lr_ratio"]))
        for group, lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = lr * factor

        if step_criterion_hook is not None:
            step_criterion_hook(step + 1)

        optimizer.zero_grad(set_to_none=True)
        losses = batch_losses(batch, loss, device, precision, backward=True)
        grad_norm = clip_grad_norm_(params, float(cfg["grad_clip"]), error_if_nonfinite=True)
        optimizer.step()
        # EMA updates strictly AFTER successful optimizer step (04 §3).
        if after_step is not None:
            after_step(step + 1)

        valid_frames_total += int(losses.get("valid_frames", torch.tensor(0.0)).item())
        target_slots_total += int(losses.get("target_slots", torch.tensor(0.0)).item())

        for key, value in losses.items():
            if key not in ("valid_frames", "target_slots"):
                running[key] = running.get(key, value.new_zeros(())) + value
        running["grad_norm"] = running.get("grad_norm", grad_norm.new_zeros(())) + grad_norm.detach().float()
        since += 1

        step_num = step + 1
        if step_num in snaps and on_snapshot is not None:
            on_snapshot(step_num)

        eval_every = max(1, int(cfg["eval_every"]))
        if step_num % eval_every == 0 or step_num == target_stop:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now_elapsed = elapsed_s + (time.perf_counter() - t_start)
            record: dict[str, Any] = {
                f"{name}/train_{k}": (v / max(1, since)).item() for k, v in running.items()
            }
            record[f"{name}/lr"] = optimizer.param_groups[0]["lr"]
            record[f"{name}/elapsed_s"] = now_elapsed
            record[f"{name}/valid_frames"] = valid_frames_total
            record[f"{name}/target_slots"] = target_slots_total

            if validate is not None:
                for model in models:
                    model.eval()
                scores = validate()
                last_val = dict(scores)
                record.update({f"{name}/val_{k}": v for k, v in scores.items()})
                if select is not None:
                    score = float(scores[select])
                    if not math.isfinite(score):
                        raise RuntimeError(
                            f"Non-finite {name} validation {select} at update {step_num}"
                        )
                    if score < best:
                        best, best_step = score, step_num
                        bad_evals = 0
                        if save is not None:
                            save(step_num)
                    else:
                        bad_evals += 1

            if select is None and save is not None:
                save(step_num)

            ctx.log_metrics(record, step=step_num)
            running.clear()
            since = 0

            if (
                select is not None
                and patience is not None
                and step_num >= int(min_early_stop)
                and bad_evals >= int(patience)
            ):
                ctx.logger.info(
                    "Early stopping %s at update %d (best %s=%.5f at %s)",
                    name, step_num, select, best, best_step,
                )
                return {
                    "step": step_num,
                    "best": best,
                    "best_step": best_step,
                    "elapsed_s": now_elapsed,
                    "valid_frames": valid_frames_total,
                    "target_slots": target_slots_total,
                    "last_val": last_val,
                    "stopped_early": True,
                }

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_elapsed = elapsed_s + (time.perf_counter() - t_start)
    return {
        "step": target_stop,
        "best": best,
        "best_step": best_step,
        "elapsed_s": total_elapsed,
        "valid_frames": valid_frames_total,
        "target_slots": target_slots_total,
        "last_val": last_val,
        "stopped_early": False,
    }
