"""Direction 1 (R1) time-varying multi-masking (J-C_h-W and core families) for MoRAE V3 Sign-JEPA."""

from .jepa import MultiMaskSignJEPA, velocity_closure
from .policies import CORE_FAMILIES, PRESETS, MultiMaskPolicy, resolve_policy

__all__ = [
    "CORE_FAMILIES",
    "PRESETS",
    "MultiMaskPolicy",
    "MultiMaskSignJEPA",
    "resolve_policy",
    "velocity_closure",
]
