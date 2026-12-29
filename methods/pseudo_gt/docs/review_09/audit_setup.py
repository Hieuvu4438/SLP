"""Path bootstrap shared by the stand-alone CPU diagnostics."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import _paths  # noqa: F401
from slp.evaluation.smplx_fk import SMPLXJoints


torch.set_num_threads(2)
fk = SMPLXJoints("cpu", load_stats=False)
