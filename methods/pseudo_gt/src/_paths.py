"""Central path bootstrapper for `methods/pseudo_gt/src/` modular subpackages."""

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent
METHOD_ROOT = SRC_ROOT.parent
REPO_ROOT = METHOD_ROOT.parents[1]

SUBPACKAGES = [
    SRC_ROOT,
    SRC_ROOT / "common",
    SRC_ROOT / "observers",
    SRC_ROOT / "pseudo_gt",
    SRC_ROOT / "pseudo_gt" / "legacy",
    SRC_ROOT / "baselines",
    SRC_ROOT / "slp",
    SRC_ROOT / "metrics",
    SRC_ROOT / "benchmarks",
    SRC_ROOT / "benchmarks" / "legacy_audits",
    REPO_ROOT / "src",
]


def add_paths():
    for p in reversed(SUBPACKAGES):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


add_paths()
