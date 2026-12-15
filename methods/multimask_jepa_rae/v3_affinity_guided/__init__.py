"""Protocol 07 affinity-guided multi-mask study for Method C; see README.md.

Protocol 08 modules live in sibling package ``..v4_exhaustive_search``; legacy imports
``v3_affinity_guided.exhaustive*`` / ``affinity_v3.exhaustive*`` remain transparently aliased.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

_EXHAUSTIVE_ALIAS = {
    name: f"methods.multimask_jepa_rae.v4_exhaustive_search.{name}"
    for name in ("exhaustive", "exhaustive_registry", "exhaustive_schedule", "exhaustive_signals")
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


class _ExhaustiveRedirectFinder(importlib.abc.MetaPathFinder):
    _PREFIX = f"{__name__}."

    def find_spec(self, fullname: str, path=None, target=None):
        if not fullname.startswith(self._PREFIX):
            return None
        short = fullname[len(self._PREFIX):]
        target_name = _EXHAUSTIVE_ALIAS.get(short)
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


if not any(isinstance(f, _ExhaustiveRedirectFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _ExhaustiveRedirectFinder())


def __getattr__(name: str):
    target = _EXHAUSTIVE_ALIAS.get(name)
    if target is not None:
        module = importlib.import_module(target)
        globals()[name] = module
        sys.modules[f"{__name__}.{name}"] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
