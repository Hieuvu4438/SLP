"""Repository method entrypoint (required by ``slp.registry``); delegates to ``models.method``."""

from .architecture.method import *  # noqa: F401, F403
from .architecture.method import Method  # noqa: F401
