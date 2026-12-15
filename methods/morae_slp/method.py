"""Repository method entrypoint (required by ``slp.registry``); delegates to ``v3.method``."""

from .v3.method import *  # noqa: F401, F403
from .v3.method import Method  # noqa: F401
