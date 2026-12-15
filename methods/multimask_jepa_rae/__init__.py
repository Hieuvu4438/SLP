"""Multi-Mask JEPA + Compact RAE (Method C) — organized by version and research protocol.

Subpackages:
* ``backbone``                 Shared Method C backbone, pose geometry, training & SOKE evaluation.
* ``v1_legacy_20fps``          Historical v1 (20 fps) entrypoint, PHOENIX diagnostics & C4 finetune.
* ``v2_controlled_native25``   Protocol 03/05 controlled native-25fps masking study & paper eval.
* ``v3_affinity_guided``       Protocol 07 affinity-guided multi-masking (Gram, TAG, tracks, R1/R2).
* ``v4_exhaustive_search``     Protocol 08 exhaustive 32-arm L1 + L2-L5 multi-fidelity search.

Legacy imports (``methods.multimask_jepa_rae.<module>``, ``.v2.*``, ``.affinity_v3.*``)
transparently alias to their canonical subpackage modules with identical ``sys.modules`` objects.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

SUBPACKAGES: dict[str, tuple[str, ...]] = {
    "backbone": (
        "pose", "data", "encoder", "jepa", "codec", "flow",
        "masks", "training", "scoring", "soke_eval", "diagnostics",
    ),
    "v1_legacy_20fps": (
        "diagnose_phoenix", "score_diagnostics", "finetune_c4",
    ),
}

LEGACY_MAP: dict[str, str] = {
    mod: f"{__name__}.{pkg}.{mod}" for pkg, mods in SUBPACKAGES.items() for mod in mods
}

LEGACY_PREFIXES: dict[str, str] = {
    "v2": f"{__name__}.v2_controlled_native25",
    "affinity_v3": f"{__name__}.v3_affinity_guided",
}

_EXHAUSTIVE_MODS = ("exhaustive", "exhaustive_registry", "exhaustive_schedule", "exhaustive_signals")


def _resolve_target(short: str) -> str | None:
    if short in LEGACY_MAP:
        return LEGACY_MAP[short]
    head, _, rest = short.partition(".")
    if head in LEGACY_PREFIXES:
        if head == "affinity_v3" and rest in _EXHAUSTIVE_MODS:
            return f"{__name__}.v4_exhaustive_search.{rest}"
        base = LEGACY_PREFIXES[head]
        return f"{base}.{rest}" if rest else base
    return None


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
        return self.target_spec.submodule_search_locations is not None


class _LegacyRedirectFinder(importlib.abc.MetaPathFinder):
    _PREFIX = f"{__name__}."

    def find_spec(self, fullname: str, path=None, target=None):
        if not fullname.startswith(self._PREFIX):
            return None
        target_name = _resolve_target(fullname[len(self._PREFIX):])
        if target_name is None:
            return None
        target_spec = importlib.util.find_spec(target_name)
        if target_spec is None:
            return None
        is_pkg = target_spec.submodule_search_locations is not None
        spec = importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_AliasLoader(target_name, target_spec),
            origin=target_spec.origin,
            is_package=is_pkg,
        )
        if is_pkg:
            spec.submodule_search_locations = list(target_spec.submodule_search_locations)
        return spec


if not any(isinstance(f, _LegacyRedirectFinder) for f in sys.meta_path):
    # Insert before PathFinder so legacy subpackage submodules (v2.*, affinity_v3.*)
    # alias to their canonical module objects instead of being loaded twice from __path__.
    sys.meta_path.insert(0, _LegacyRedirectFinder())


def __getattr__(name: str):
    target = _resolve_target(name)
    if target is not None:
        module = importlib.import_module(target)
        globals()[name] = module
        sys.modules[f"{__name__}.{name}"] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
