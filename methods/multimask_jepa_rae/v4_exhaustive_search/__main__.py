"""Direct CLI entry point for Protocol 08 exhaustive multi-fidelity search."""

import sys

from ..v3_affinity_guided.__main__ import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("exhaustive", "policies", "test"):
        argv = ["exhaustive", *argv]
    main(argv)
