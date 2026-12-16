"""Training utilities, stage runners (codec, duration, flow F0/F1/F2), and experiment presets."""

from .experiments import PRESET_DESCRIPTIONS, apply_experiment_preset, list_presets
from .optim import (
    ModelEMA,
    atomic_torch_save,
    autocast_context,
    build_adamw,
    cosine_warmup_lr_factor,
    model_weights_sha256,
    set_optimizer_lr_scale,
)
from .stages import (
    finetune_decoder_flow_error,
    fit_latent_standardizer,
    train_codec,
    train_duration,
    train_flow,
    train_repa_e_joint,
)

__all__ = [
    "autocast_context",
    "cosine_warmup_lr_factor",
    "build_adamw",
    "set_optimizer_lr_scale",
    "ModelEMA",
    "model_weights_sha256",
    "atomic_torch_save",
    "PRESET_DESCRIPTIONS",
    "list_presets",
    "apply_experiment_preset",
    "train_codec",
    "train_duration",
    "fit_latent_standardizer",
    "train_flow",
    "train_repa_e_joint",
    "finetune_decoder_flow_error",
]
