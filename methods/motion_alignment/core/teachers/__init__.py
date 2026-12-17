"""Frozen teacher adapters (MaDiS, Uni-Sign, MotionBERT), controls, caching, and guidance losses."""

from .adapters import (
    TEACHER_SHA256,
    MaDiSTeacher,
    MotionBERTTeacher,
    ShardedTeacherCache,
    TeacherBundle,
    TeacherFeatureStats,
    UniSignTeacher,
    build_derangement,
    verify_file_sha256,
)
from .guidance import (
    GROUP_NAMES,
    AdaptiveGuideWeight,
    PartGuidanceLoss,
    SigntokTextAlignmentLoss,
    guide_lambda_schedule,
    sample_temporal_pairs,
)
from .stgcn import Graph, STGCNBlock, STGCNChain, get_stgcn_chain

__all__ = [
    "Graph",
    "STGCNBlock",
    "STGCNChain",
    "get_stgcn_chain",
    "TEACHER_SHA256",
    "verify_file_sha256",
    "MaDiSTeacher",
    "UniSignTeacher",
    "MotionBERTTeacher",
    "TeacherFeatureStats",
    "ShardedTeacherCache",
    "TeacherBundle",
    "build_derangement",
    "GROUP_NAMES",
    "sample_temporal_pairs",
    "PartGuidanceLoss",
    "AdaptiveGuideWeight",
    "guide_lambda_schedule",
    "SigntokTextAlignmentLoss",
]
