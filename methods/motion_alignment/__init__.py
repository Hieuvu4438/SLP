"""Motion Alignment for 3D Sign Language Production — organized cleanly by method subpackage.

Subpackages:
  * ``core``                     Shared foundation: SOKE data/mBART text, sparse exact SMPL-X FK
                                 & losses, frozen teachers (MaDiS/Uni-Sign/MotionBERT/THMR),
                                 parted/flat/direct codecs, duration head, optim, and probes.
  * ``a4_latent_flow``           Method 1: A4 teacher-aligned codec + Latent Flow DiT (F0 / REPA / REPA-E).
  * ``a4_phase_planner``         Method 2: A4 Flow + PhasePlanner slow-trajectory blending (5/6 Euler).
  * ``ordered_path_field``       Method 3: 1-pass Ordered PathField + linear Ridge semantic pullback.
  * ``articulated_bridge_field`` Method 4: Articulated Semantic-Bridge Path Field (Text-Adapted GP +
                                 Dual-Path 3D Banded Soft-DTW Divergence + Global-Bank Contrastive
                                 Semantic Pullback + Articulator Woodbury Bridge Conditioning).

Legacy import paths (``methods.motion_alignment.{data,geometry,teachers,diagnostics,models,training,
ordered_inference}``) are transparently redirected to their canonical subpackages with identical
``sys.modules`` objects so existing scripts, tests, and checkpoints keep working cleanly.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
import types

_PKG = __name__

# Direct module / package redirects: legacy_suffix -> canonical_suffix
_DIRECT_ALIASES: dict[str, str] = {
    "data": "core.data",
    "data.pose": "core.data.pose",
    "data.datasets": "core.data.datasets",
    "data.text": "core.data.text",
    "geometry": "core.geometry",
    "geometry.fk": "core.geometry.fk",
    "geometry.losses": "core.geometry.losses",
    "teachers": "core.teachers",
    "teachers.stgcn": "core.teachers.stgcn",
    "teachers.adapters": "core.teachers.adapters",
    "teachers.guidance": "core.teachers.guidance",
    "teachers.thmr": "core.teachers.thmr",
    "diagnostics": "core.probes",
    "diagnostics.probes": "core.probes",
    "models.layers": "core.codec.layers",
    "models.codec": "core.codec.codec",
    "models.duration": "core.codec.duration",
    "models.flow": "a4_latent_flow.flow",
    "models.planner": "a4_phase_planner.planner",
    "models.ordered_path": "ordered_path_field.ordered_path",
    "models.semantic_path": "ordered_path_field.semantic_path",
    "models.bridge_path": "articulated_bridge_field.bridge_path",
    "models.soft_dtw": "articulated_bridge_field.soft_dtw",
    "models.semantic_reader": "articulated_bridge_field.semantic_reader",
    "training.optim": "core.optim",
    "training.stages": "a4_latent_flow.stages",
    "training.experiments": "a4_latent_flow.experiments",
    "ordered_inference": "ordered_path_field.inference",
}

# Virtual aggregate packages for legacy `from methods.motion_alignment.models import ...`
_VIRTUAL_AGGREGATES: dict[str, tuple[str, ...]] = {
    "models": ("core.codec", "a4_latent_flow", "a4_phase_planner"),
    "training": ("core.optim", "a4_latent_flow"),
}


class _AliasLoader(importlib.abc.InspectLoader):
    def __init__(self, target_name: str):
        self.target_name = target_name

    def create_module(self, spec):
        mod = importlib.import_module(self.target_name)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module):
        return None

    def get_source(self, fullname):
        return None


class _VirtualPackageLoader(importlib.abc.Loader):
    def __init__(self, source_mods: tuple[str, ...]):
        self.source_mods = source_mods

    def create_module(self, spec):
        pkg = types.ModuleType(spec.name)
        pkg.__path__ = []  # mark as package so submodule lookups continue through meta_path
        pkg.__package__ = spec.name
        return pkg

    def exec_module(self, module):
        for rel in self.source_mods:
            sub = importlib.import_module(f"{_PKG}.{rel}")
            names = getattr(sub, "__all__", [k for k in dir(sub) if not k.startswith("_")])
            for name in names:
                if hasattr(sub, name):
                    setattr(module, name, getattr(sub, name))


class _LegacyRedirectFinder(importlib.abc.MetaPathFinder):
    _PREFIX = f"{_PKG}."

    def find_spec(self, fullname: str, path=None, target=None):
        if not fullname.startswith(self._PREFIX):
            return None
        rel = fullname[len(self._PREFIX) :]
        if rel in _VIRTUAL_AGGREGATES:
            return importlib.machinery.ModuleSpec(
                fullname,
                _VirtualPackageLoader(_VIRTUAL_AGGREGATES[rel]),
                is_package=True,
            )
        if rel in _DIRECT_ALIASES:
            target_full = f"{_PKG}.{_DIRECT_ALIASES[rel]}"
            is_pkg = rel in ("data", "geometry", "teachers", "diagnostics")
            return importlib.machinery.ModuleSpec(
                fullname,
                _AliasLoader(target_full),
                is_package=is_pkg,
            )
        return None


if not any(isinstance(f, _LegacyRedirectFinder) and f._PREFIX == f"{_PKG}." for f in sys.meta_path):
    sys.meta_path.insert(0, _LegacyRedirectFinder())

__all__ = [
    "core",
    "a4_latent_flow",
    "a4_phase_planner",
    "ordered_path_field",
    "articulated_bridge_field",
]
