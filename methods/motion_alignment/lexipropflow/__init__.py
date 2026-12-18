"""Method 8: LexiPropFlow — Lexical-Scale Token-Focused 3D Proprioceptive Flow (Single-Encoder mBART)."""

from .inference import LexiPropFlowSigner, pack_lexipropflow_checkpoint
from .losses import compute_kinematic_saliency, lexi_rollout_3d_loss, windowed_kinematic_envelope_loss
from .model import (
    LexicalScaleCrossAttention,
    LexiPropFlowTransducer,
    MultiScaleTextConv,
    build_lexipropflow_flow_head,
)

__all__ = [
    "build_lexipropflow_flow_head",
    "compute_kinematic_saliency",
    "lexi_rollout_3d_loss",
    "LexicalScaleCrossAttention",
    "LexiPropFlowSigner",
    "LexiPropFlowTransducer",
    "MultiScaleTextConv",
    "pack_lexipropflow_checkpoint",
    "windowed_kinematic_envelope_loss",
]
