"""Method 1: A4 Teacher-Aligned Parted Codec + Latent Flow Matching DiT (F0 / REPA F1 / REPA-E F2)."""

from .experiments import PRESET_DESCRIPTIONS, apply_experiment_preset, list_presets
from .flow import (
    LatentFlowDiT,
    LatentStandardizer,
    MaskAwareLatentBatchNorm,
    REPAHeads,
    SampleStats,
    compute_flow_step,
    compute_repa_e_flow_losses,
    integrate_ode,
    masked_flow_mse,
    repa_lambda_schedule,
    sample_flow_latents,
    sample_flow_pair,
    stable_sample_seed,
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
    "PRESET_DESCRIPTIONS",
    "list_presets",
    "apply_experiment_preset",
    "LatentStandardizer",
    "MaskAwareLatentBatchNorm",
    "LatentFlowDiT",
    "REPAHeads",
    "repa_lambda_schedule",
    "masked_flow_mse",
    "sample_flow_pair",
    "compute_flow_step",
    "compute_repa_e_flow_losses",
    "stable_sample_seed",
    "SampleStats",
    "integrate_ode",
    "sample_flow_latents",
    "train_codec",
    "train_duration",
    "fit_latent_standardizer",
    "train_flow",
    "train_repa_e_joint",
    "finetune_decoder_flow_error",
]
