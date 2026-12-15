"""Repository method entrypoint (required by ``slp.registry``); delegates to ``legacy_v1.method``."""

from .v1_legacy_20fps.method import *  # noqa: F401, F403
from .v1_legacy_20fps.method import Method  # noqa: F401
