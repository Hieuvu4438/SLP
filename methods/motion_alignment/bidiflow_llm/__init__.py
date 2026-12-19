"""Method 10 (First-Principles): BiDiFlow-LLM — Bidirectional Continuous Masked Flow Matching inside Qwen3-0.6B."""

from .inference import BiDiFlowSigner, make_geo_feedback_fn, pack_bidiflow_checkpoint
from .model import (
    PATCH_DIM,
    PATCH_TOKENS,
    BiDiFlowLLM,
    pack_stride4_patches,
    sample_smooth_gp_noise,
    unpack_stride4_patches,
)

__all__ = [
    "BiDiFlowLLM",
    "BiDiFlowSigner",
    "make_geo_feedback_fn",
    "pack_bidiflow_checkpoint",
    "pack_stride4_patches",
    "PATCH_DIM",
    "PATCH_TOKENS",
    "sample_smooth_gp_noise",
    "unpack_stride4_patches",
]
