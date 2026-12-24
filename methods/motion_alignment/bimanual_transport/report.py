"""Check all pilot artifacts before reporting the fixed final checkpoint."""

import hashlib
import json
import torch
import numpy as np
from pathlib import Path

root = Path("outputs/motion_alignment/bimanual")
here = Path(__file__).parent
out = {}
for ds, n in [("how2sign", 1722), ("csl", 1077), ("phoenix", 519)]:
    ids = torch.load(root.parent / "bind" / ds / "val.pt", weights_only=True, mmap=True)["name"]
    for arm in (
        ["base", "role", "noenv", "norep", "neither"]
        if ds == "how2sign"
        else ["base", "role", "pair"]
    ):
        p = root / f"{ds}_{arm}_600_0"
        x = json.loads((p / "metrics.json").read_text())
        with np.load(p / "val.npz") as f:
            assert f.files == ids and len(set(ids)) == x["n"] == n
        ck = torch.load(p / "model.pt", map_location="cpu", weights_only=True, mmap=True)
        assert ck["step"] == 600 and ck["corpus"] == ds
        x["sha256"] = hashlib.sha256((p / "model.pt").read_bytes()).hexdigest()
        out[p.name] = x
        print(
            "|",
            ds,
            "|",
            arm,
            "|",
            " | ".join(
                f"{v:.4f}"
                for v in [
                    *[x["soke_dtw_jpe_" + k] for k in ("body", "hand", "all")],
                    100 * x["pred"]["left_faster"],
                    100 * x["pred"]["close"],
                    x["soke_speed_ratio_hand"],
                ]
            ),
            "|",
        )
(here / "validation.json").write_text(json.dumps(out, indent=2, allow_nan=False))
