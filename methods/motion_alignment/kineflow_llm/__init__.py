"""Method 5: KineFlow-LLM — VQ-Free Bidirectional Qwen3-0.6B Continuous Kinematic Flow Model.

Combines:
  1. LoRA-adapted Bidirectional Qwen3-0.6B with Elastic Lexical-Duration Field (per-token additive
     durations + learned non-uniform semantic phase coordinates, 1-pass LLM).
  2. Clean-Sample (x1) Anchor-Centered Articulated Residual Flow Head with Articulated Self-Flow
     (heterogeneous body/hand noise + EMA teacher self-distillation).
  3. Closed-Loop 3D Proprioceptive Geometric Feedback (sparse SMPL-X FK feedback at each step) +
     End-to-End Differentiable 4-Step 3D Phonological Soft-DTW Rollout & Contrastive Semantic Margin.
"""

from .inference import KineFlowSigner, pack_kineflow_checkpoint
from .kinematic_flow import (
    PROPRIO_3D_DIM,
    ArticulatedKinematicFlowHead,
    articulated_self_flow_loss,
    build_part_interpolant,
    extract_proprioceptive_3d,
)
from .objectives import (
    anchor_latent_objective,
    rollout_3d_phonological_loss,
    rollout_semantic_margin_loss,
)
from .qwen_backbone import (
    DEFAULT_QWEN_PATH,
    ElasticDurationField,
    LoRALinear,
    Qwen3BidirectionalSignBackbone,
    Qwen3TokenizerAdapter,
    inject_qwen_lora,
)

__all__ = [
    "DEFAULT_QWEN_PATH",
    "PROPRIO_3D_DIM",
    "LoRALinear",
    "inject_qwen_lora",
    "Qwen3TokenizerAdapter",
    "ElasticDurationField",
    "Qwen3BidirectionalSignBackbone",
    "ArticulatedKinematicFlowHead",
    "extract_proprioceptive_3d",
    "build_part_interpolant",
    "articulated_self_flow_loss",
    "anchor_latent_objective",
    "rollout_semantic_margin_loss",
    "rollout_3d_phonological_loss",
    "pack_kineflow_checkpoint",
    "KineFlowSigner",
]
