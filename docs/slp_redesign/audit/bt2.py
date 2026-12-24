"""Back-translation (released Uni-Sign pose-only model) of stored outputs, added to the earlier results. (GPU)

Uses docs/proposal15_caf_next/audit/bt.py unchanged; hypotheses are kept in outputs/slp_redesign/bt/<corpus>_bt.json.
usage: bt2.py <corpus> <system> [...]        then: bt2.py <corpus> --report [ref=v23]
"""

import json
import runpy
import shutil
import sys

import numpy as np
from kit import ROOT, load, split
from parts import EXT, outputs


def main(c, *names):
    import bt
    import common

    d = ROOT / "bt"
    d.mkdir(exist_ok=True)
    f = d / f"{c}_bt.json"
    if not f.exists():
        shutil.copy(common.OUT / f"{c}_bt.json", f)
    if "--report" in names:
        common.OUT = d
        sys.argv = ["bt_report.py", c, *[a for a in names if a.startswith("ref=")]]
        runpy.run_path(bt.__file__.replace("bt.py", "bt_report.py"), run_name="__main__")
        return
    todo = [a for a in names if a not in json.loads(f.read_text())]
    old, bt.OUT = bt.load, d

    def fetch(key):
        a = key.removeprefix(f"{c}_")
        if a == "free":
            return old(key)
        z = outputs(c, a, split(c)) if a in EXT else dict(enumerate(load(f"{c}_{a}")))
        assert len(z) == len(split(c).inputs), a
        return {i: np.asarray(x, np.float32) for i, x in z.items()}

    bt.load = fetch
    if todo:
        bt.main(c, todo)


if __name__ == "__main__":
    main(*sys.argv[1:])
