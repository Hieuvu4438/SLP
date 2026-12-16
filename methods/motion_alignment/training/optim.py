"""Optimization utilities: AdamW param grouping, cosine warmup, dynamic EMA, and atomic checkpoints."""

from __future__ import annotations

import copy
import hashlib
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch import nn

_NO_DECAY_MODULES = (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm)


def autocast_context(device: torch.device, precision: str):
    """Return BF16 autocast context on CUDA when requested and supported, else nullcontext."""
    if precision == "bf16" and device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def cosine_warmup_lr_factor(
    step: int,
    warmup: int,
    total: int,
    min_lr_fraction: float = 0.05,
) -> float:
    """Linear warmup over ``warmup`` steps, then cosine decay to ``min_lr_fraction``."""
    if total <= 1:
        return 1.0
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    denom = max(1, total - warmup - 1)
    progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
    return float(min_lr_fraction) + (1.0 - float(min_lr_fraction)) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )


def _collect_norm_param_ids(modules: Sequence[nn.Module]) -> set[int]:
    norm_param_ids: set[int] = set()
    for mod in modules:
        for sub in mod.modules():
            if isinstance(sub, _NO_DECAY_MODULES):
                for p in sub.parameters(recurse=False):
                    norm_param_ids.add(id(p))
    return norm_param_ids


def _split_decay_named_params(
    named_params: Iterable[tuple[str, nn.Parameter]],
    norm_param_ids: set[int],
    decay_bias_and_norm: bool = False,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, p in named_params:
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if (
            not decay_bias_and_norm
            and (p.ndim < 2 or name.endswith(".bias") or name == "bias" or id(p) in norm_param_ids)
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    return decay, no_decay


def build_adamw(
    module_lr_groups: Sequence[tuple[Sequence[nn.Module], float]],
    *,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 0.05,
    decay_bias_and_norm: bool = False,
) -> torch.optim.AdamW:
    """Build AdamW with separate LR groups and optional weight-decay exclusion on bias/norm."""
    all_mods = [m for mods, _ in module_lr_groups for m in mods]
    norm_ids = set() if decay_bias_and_norm else _collect_norm_param_ids(all_mods)
    named_groups = [
        ([(n, p) for m in mods for n, p in m.named_parameters()], lr)
        for mods, lr in module_lr_groups
    ]
    return build_adamw_from_named_params(
        named_groups,
        norm_param_ids=norm_ids,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        decay_bias_and_norm=decay_bias_and_norm,
    )


def build_adamw_from_named_params(
    named_param_lr_groups: Sequence[tuple[Sequence[tuple[str, nn.Parameter]], float]],
    *,
    norm_param_ids: set[int] | None = None,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 0.05,
    decay_bias_and_norm: bool = False,
) -> torch.optim.AdamW:
    """Build AdamW from explicit ``(name, param)`` groups (captures top-level nn.Parameters too)."""
    nids = norm_param_ids or set()
    param_groups: list[dict[str, Any]] = []
    global_seen: set[int] = set()
    for nparams, lr in named_param_lr_groups:
        decay, no_decay = _split_decay_named_params(
            nparams, nids, decay_bias_and_norm=decay_bias_and_norm
        )
        decay = [p for p in decay if id(p) not in global_seen]
        global_seen.update(id(p) for p in decay)
        no_decay = [p for p in no_decay if id(p) not in global_seen]
        global_seen.update(id(p) for p in no_decay)
        if decay:
            param_groups.append(
                {"params": decay, "lr": float(lr), "initial_lr": float(lr), "weight_decay": float(weight_decay)}
            )
        if no_decay:
            param_groups.append(
                {"params": no_decay, "lr": float(lr), "initial_lr": float(lr), "weight_decay": 0.0}
            )
    if not param_groups:
        raise ValueError("build_adamw received no trainable parameters")
    return torch.optim.AdamW(param_groups, betas=tuple(betas), eps=float(eps))


def set_optimizer_lr_scale(optimizer: torch.optim.Optimizer, factor: float) -> None:
    for group in optimizer.param_groups:
        base_lr = float(group.get("initial_lr", group["lr"]))
        group["lr"] = base_lr * float(factor)


class ModelEMA:
    """EMA shadow copy with warm-up decay min(target_decay, (1 + k) / (10 + k)) (06_experiments.md §1)."""

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.target_decay = float(decay)
        self.updates = 0
        self.module = copy.deepcopy(model)
        self.module.requires_grad_(False)
        self.module.eval()

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        self.updates += 1
        d = min(self.target_decay, (1.0 + self.updates) / (10.0 + self.updates))
        for p_ema, p in zip(self.module.parameters(), model.parameters(), strict=True):
            p_ema.data.mul_(d).add_(p.data.to(device=p_ema.device, dtype=p_ema.dtype), alpha=1.0 - d)
        for b_ema, b in zip(self.module.buffers(), model.buffers(), strict=True):
            b_ema.data.copy_(b.data.to(device=b_ema.device, dtype=b_ema.dtype))
        return d

    def state_dict(self) -> dict[str, Any]:
        return {
            "target_decay": self.target_decay,
            "updates": self.updates,
            "module": self.module.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.target_decay = float(state["target_decay"])
        self.updates = int(state["updates"])
        self.module.load_state_dict(state["module"], strict=True)


def model_weights_sha256(model: nn.Module) -> str:
    """Stable SHA-256 fingerprint of a model's sorted state_dict tensors."""
    h = hashlib.sha256()
    sd = model.state_dict()
    for key in sorted(sd.keys()):
        h.update(key.encode("utf-8"))
        arr = sd[key].detach().cpu().contiguous().numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


def atomic_torch_save(payload: Any, path: str | Path) -> Path:
    """Write a torch checkpoint atomically via temporary file + rename."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(dst)
    return dst
