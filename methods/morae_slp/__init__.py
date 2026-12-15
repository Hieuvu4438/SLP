"""SignRAE / MoRAE for Sign Language Production — organized by method subpackage.

Subpackages:
* ``core``             Shared backbone primitives (data, layers, Sign-JEPA, AE, DiT, flow, text, stages).
* ``v3``               MoRAE / SignRAE V3 method, PLAN_V3 extensions (C1-C6), pretraining, sweep, job.
* ``multimask``        Direction 1 (R1) time-varying multi-masking (J-C_h-W, etc.) for Sign-JEPA.
* ``guided_vae``       VA-VAE-style guided codec alignment and representation probes.
* ``system_redesign``  Phoenix assignment objective, broadcast isolation and redesigned codec/flow.
* ``latent_flow``      Latent-flow continuation, articulation transport and proximal arm transport.
* ``handshape_timing`` Conditional handshape, timing, segmental grounding and decoder subspace.

Legacy flat imports (``methods.morae_slp.<module>``) and ``python -m methods.morae_slp.<cli>``
are transparently redirected to their canonical subpackage modules with identical ``sys.modules``
objects so existing configs, scripts, checkpoints and tests keep working without duplication.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

SUBPACKAGES: dict[str, tuple[str, ...]] = {
    "core": (
        "data", "layers", "jepa", "autoencoder", "dit", "flow", "text", "training", "stages",
    ),
    "v3": (
        "pretrain", "gloss", "retrieval", "decode", "diagnostics",
        "frontier", "sweep", "select_best", "job", "smoke",
    ),
    "guided_vae": (
        "alignment", "representation_probe",
    ),
    "system_redesign": (
        "assignment", "redesign_codec", "redesign_flow", "redesign_instrument",
    ),
    "latent_flow": (
        "latent_flow_pilot", "latent_transport", "articulation_transport", "proximal_transport",
    ),
    "handshape_timing": (
        "articulator_clock", "decoder_subspace", "endpoint_readout", "gloss_posterior",
        "hand_consensus", "receiver_slot_flow", "retimed_flow", "rollout_hand",
        "segmental_grounding", "timing_loss",
    ),
}

LEGACY_MAP: dict[str, str] = {
    mod: f"{__name__}.{pkg}.{mod}" for pkg, mods in SUBPACKAGES.items() for mod in mods
}


class _AliasLoader(importlib.abc.InspectLoader):
    def __init__(self, target_name: str, target_spec: importlib.machinery.ModuleSpec):
        self.target_name = target_name
        self.target_spec = target_spec

    def create_module(self, spec):
        # Return the exact canonical module object so monkeypatch/isinstance stay unified.
        module = importlib.import_module(self.target_name)
        sys.modules[spec.name] = module
        return module

    def exec_module(self, module):
        # Canonical module is already executed by importlib.import_module; keep its real spec
        # so lazy relative imports inside it see the canonical __spec__.parent.
        module.__spec__ = self.target_spec
        return None

    def get_source(self, fullname):
        loader = self.target_spec.loader
        if hasattr(loader, "get_source"):
            return loader.get_source(self.target_name)
        return None

    def get_code(self, fullname):
        loader = self.target_spec.loader
        if hasattr(loader, "get_code"):
            return loader.get_code(self.target_name)
        return None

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


def _install_redirects() -> None:
    if not any(isinstance(f, _LegacyRedirectFinder) for f in sys.meta_path):
        sys.meta_path.append(_LegacyRedirectFinder())


_install_redirects()


def __getattr__(name: str):
    target = LEGACY_MAP.get(name)
    if target is not None:
        module = importlib.import_module(target)
        globals()[name] = module
        sys.modules[f"{__name__}.{name}"] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
