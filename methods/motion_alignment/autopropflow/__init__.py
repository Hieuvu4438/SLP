"""Method 9: AutoPropFlow — VQ-Free Continuous Autoregressive Qwen3-0.6B + 3D Proprioceptive Chunk Flow."""

from .model import (
    CHUNK_LATENT_DIM,
    CHUNK_PROPRIO_DIM,
    CHUNK_SIZE,
    AutoPropFlowModel,
    ChunkProprioFlowHead,
    chunk_sequence,
)

__all__ = [
    "AutoPropFlowModel",
    "CHUNK_LATENT_DIM",
    "CHUNK_PROPRIO_DIM",
    "CHUNK_SIZE",
    "ChunkProprioFlowHead",
    "chunk_sequence",
]
