"""Method 4: Articulated Semantic-Bridge Path Field (BridgePathField) — 1-pass SOTA SLP generator."""

from .bridge_path import (
    PART_DIMS,
    BridgePathField,
    bridge_moment_objective,
    condition_articulator_bridge,
    fit_articulator_readouts,
    make_filter_bank,
)
from .inference import BridgeSigner, pack_bridge_checkpoint
from .semantic_reader import (
    ContrastiveLinearPathReader,
    exact_gaussian_semantic_shortfall,
    exact_gaussian_semantic_shortfall_global_bank,
    multiscale_temporal_basis,
)
from .soft_dtw import (
    articulated_pairwise_cost,
    articulated_soft_dtw_divergence,
    banded_soft_dtw,
    extract_articulated_3d_state,
    hand_canonical_frame,
)

__all__ = [
    "PART_DIMS",
    "make_filter_bank",
    "BridgePathField",
    "fit_articulator_readouts",
    "condition_articulator_bridge",
    "bridge_moment_objective",
    "banded_soft_dtw",
    "extract_articulated_3d_state",
    "hand_canonical_frame",
    "articulated_pairwise_cost",
    "articulated_soft_dtw_divergence",
    "multiscale_temporal_basis",
    "ContrastiveLinearPathReader",
    "exact_gaussian_semantic_shortfall",
    "exact_gaussian_semantic_shortfall_global_bank",
    "BridgeSigner",
    "pack_bridge_checkpoint",
]
