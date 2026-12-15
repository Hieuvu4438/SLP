"""Multi-Mask SignRAE: Structured Multi-Masking & Fast Candidate Selection for 3D SLP.

Subpackages:
* ``data_and_masking``          Data contract, layers, text encoders, Mask Library v2, training.
* ``architecture``              R0/R0N/R1 Frame & R2 Joint-Time JEPA, Compact AE, DiT, stages, Method.
* ``evaluation_and_selection``  Official-compatible SOKE evaluator, probes & candidate selection.
* ``study_cli``                 Multi-fidelity candidate study orchestrator & unified CLI.

Legacy flat imports (``methods.multimask_signrae.<module>``) transparently alias to their
canonical subpackage modules with identical ``sys.modules`` objects.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

SUBPACKAGES: dict[str, tuple[str, ...]] = {
    "data_and_masking": ("data", "layers", "text", "masking", "training"),
    "architecture": ("jepa", "autoencoder", "dit", "stages"),
    "evaluation_and_selection": ("evaluate", "probe", "select"),
    "study_cli": ("study", "cli"),
}

LEGACY_MAP: dict[str, str] = {
    mod: f"{__name__}.{pkg}.{mod}" for pkg, mods in SUBPACKAGES.items() for mod in mods
}


class _AliasLoader(importlib.abc.InspectLoader):
    def __init__(self, target_name: str, target_spec: importlib.machinery.ModuleSpec):
        self.target_name = target_name
        self.target_spec = target_spec

    def create_module(self, spec):
        module = importlib.import_module(self.target_name)
        sys.modules[spec.name] = module
        return module

    def exec_module(self, module):
        module.__spec__ = self.target_spec
        return None

    def get_source(self, fullname):
        loader = self.target_spec.loader
        return loader.get_source(self.target_name) if hasattr(loader, "get_source") else None

    def get_code(self, fullname):
        loader = self.target_spec.loader
        return loader.get_code(self.target_name) if hasattr(loader, "get_code") else None

    def is_package(self, fullname):
        return False


class _LegacyRedirectFinder(importlib.abc.MetaPathFinder):
    _PREFIX = f"{__name__}."

    def find_spec(self, fullname: str, path=None, target=None):
        if not fullname.startswith(self._PREFIX):
            return None
        short = fullname[len(self._PREFIX):]
        target_name = LEGACY_MAP.get(short)
        if target_name is None:
            return None
        target_spec = importlib.util.find_spec(target_name)
        if target_spec is None:
            return None
        return importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_AliasLoader(target_name, target_spec),
            origin=target_spec.origin,
            is_package=False,
        )


if not any(isinstance(f, _LegacyRedirectFinder) for f in sys.meta_path):
    sys.meta_path.append(_LegacyRedirectFinder())


def __getattr__(name: str):
    target = LEGACY_MAP.get(name)
    if target is not None:
        module = importlib.import_module(target)
        globals()[name] = module
        sys.modules[f"{__name__}.{name}"] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


from .architecture.method import Method  # noqa: E402
from .data_and_masking.masking import FAMILIES, LEGACY_POLICIES, POLICIES, MaskPolicy  # noqa: E402

__all__ = ["FAMILIES", "LEGACY_POLICIES", "POLICIES", "MaskPolicy", "Method"]
