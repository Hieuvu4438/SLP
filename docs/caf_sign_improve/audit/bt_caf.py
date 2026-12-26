"""Back-translation of stored runs with the released Uni-Sign model (docs/proposal15_caf_next/audit/bt.py, unchanged). (GPU)

usage: bt_caf.py <corpus> <run of outputs/caf_improve/pred> ...     hypotheses join outputs/slp_redesign/bt/<corpus>_bt.json
"""

import json
import sys

import bt
import numpy as np
from kit import ROOT, split
from parts import outputs

c, runs = sys.argv[1], sys.argv[2:]
old, bt.OUT, va = bt.load, ROOT / "bt", split(c)


def fetch(key):
    a = key.removeprefix(f"{c}_")
    if a not in runs:
        return old(key)
    z = outputs(c, f"caf:{a}", va)
    assert len(z) == len(va.inputs), a
    return {i: np.asarray(x, np.float32) for i, x in z.items()}


bt.load = fetch
todo = [a for a in runs if a not in json.loads((bt.OUT / f"{c}_bt.json").read_text())]
if todo:
    bt.main(c, todo)
