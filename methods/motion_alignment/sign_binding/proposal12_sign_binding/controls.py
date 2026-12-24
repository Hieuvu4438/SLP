"""Validation only. Optional standalone step for MaDiS retrieval interventions."""

from generate_val import CACHE, DATA, split
import numpy as np
import json
import subprocess
from pathlib import Path


def intervention(x, arm):
    y = x.copy()
    if arm.endswith("_freeze"):
        y[:, 30:120] = y[:, 30:120].mean(0)
    if arm.endswith("_mean"):
        y[:, 30:120] = 0.0
    if arm.endswith("_shrink"):
        y *= 0.7
    if arm.endswith("_delay"):
        y[:, 75:120] = x[np.arange(len(x)).clip(8) - 8, 75:120]
    if arm.endswith("_face"):
        y[:, 120:] = 0.0
    return y


ARMS = [
    "GT",
    "GT_freeze",
    "GT_mean",
    "GT_delay",
    "GT_face",
    "B",
    "B_freeze",
    "B_mean",
    "B_shrink",
    "B_face",
]
if __name__ == "__main__":
    out = {}
    for ds in DATA:
        s = split(ds)
        ids = [i["name"] for i in s.inputs]
        gt = list(s.targets)
        with np.load(CACHE / f"{ds}.npz") as b:
            pred = [b[i] for i in ids]
        root = CACHE / f"control_{ds}"
        runs = {}
        for arm in ARMS:
            path = root / arm
            path.mkdir(exist_ok=True, parents=True)
            src = gt if arm.startswith("GT") else pred
            np.savez(
                path / "predictions.npz",
                **{i: intervention(x, arm) for i, x in zip(ids, src, strict=True)},
            )
            runs[arm] = str(path.resolve())
        (root / "manifest.json").write_text(
            json.dumps(
                dict(
                    corpus=ds, split="val", ids=ids, runs=runs, texts=[i["text"] for i in s.inputs]
                )
            )
        )
        subprocess.run(
            [
                "third_party/MaDiS/.venv/bin/python",
                "configs/experiments/motion_alignment/eval_frozen.py",
                "--workspace",
                ".",
                "--out",
                str(root),
                "--score-archives",
            ],
            check=True,
        )
        res = json.loads((root / "siclip.json").read_text())
        out[ds] = dict(
            batch=res["batch_size"], scores={k: v["recall"] for k, v in res["scores"].items()}
        )
        Path(__file__).with_name("retrieval.json").write_text(json.dumps(out, indent=2))
