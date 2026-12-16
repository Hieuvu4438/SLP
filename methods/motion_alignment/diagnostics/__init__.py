"""Representation diagnostics, sensitivity probes, retrieval, and paired cluster bootstrap."""

from __future__ import annotations

from .probes import (
    compute_latent_spectrum,
    cross_signer_retrieval,
    decoder_noise_sensitivity,
    paired_ratio_bootstrap,
    part_intervention_leakage,
    pc_band_substitution,
    text_shuffle_predictability,
)

__all__ = [
    "compute_latent_spectrum",
    "decoder_noise_sensitivity",
    "text_shuffle_predictability",
    "pc_band_substitution",
    "part_intervention_leakage",
    "cross_signer_retrieval",
    "paired_ratio_bootstrap",
]
