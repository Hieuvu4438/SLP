"""Check independent FK, production metrics, video lengths and archive metadata."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from gallery import CASES
from probes import split, measure, state, KinemaSMPLX
from slp.evaluation.metrics import soke_protocol_scores


def main(folder, videos, dest):
    torch.set_num_threads(2)
    root = Path("outputs/chereme_anchor_flow")
    rows = []
    for file in sorted(root.glob("v2*/stage4/*/*val_metrics.json")):
        rows.append(dict(source=str(file), **json.loads(file.read_text())))
    pd.DataFrame(rows).to_csv(dest / "history.csv", index=False)
    print(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    print(sys.version, torch.version.cuda)
    for name in [
        "torch",
        "transformers",
        "smplx",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "numba",
    ]:
        print(name, importlib.metadata.version(name))
    fk = KinemaSMPLX().eval()
    files = [root / "v20/caget/chereme_codec_caget.pt", root / "v22/stage2/caf_v22_s2b_full.pt"]
    for corpus, ids in CASES.items():
        sp = split(corpus)
        paths = sorted((root / f"v23/stage4/{corpus}").glob("*.pt"))
        assert len(paths) == 1
        files.extend(paths)
        df = pd.read_csv(folder / f"{corpus}.csv").query("mode=='free'").set_index("idx")
        poses = np.load(folder / f"{corpus}_free.npz")
        ref = next(
            r for r in rows if f"v23/stage4/{corpus}" in r["source"] and "cfg100" in r["source"]
        )
        for col in ["body", "hand"]:
            delta = df[col].mean() - ref["soke_dtw_jpe_" + col]
            print(corpus, col, "full audit minus archive", delta)
            assert abs(delta) < 0.001
        assert np.isclose(df.P.sum() / df["T"].sum(), ref["dur_len_ratio"])
        idx = ids[0]
        pred, gt = poses[str(idx)], sp.targets[idx]
        score = soke_protocol_scores([pred], [gt], path_normalized=True)
        audit = measure(state(fk, pred), state(fk, gt), True)
        for key, suf, mul in [("", "", 1), ("_step", "_per_step", 100)]:
            for part, cols in [("body", ["body"]), ("hand", ["lhand", "rhand"])]:
                val = mul * np.mean([score["jpe_" + c + suf] for c in cols])
                print(corpus, idx, part + key, val, audit[part + key])
                assert np.isclose(audit[part + key], val, atol=0.0001)
    for file in files:
        with file.open("rb") as h:
            print(file, hashlib.file_digest(h, "sha256").hexdigest())
        ck = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
        print(
            {
                k: ck[k]
                for k in ("llm_cfg", "codec_cfg", "uniform_only", "step", "rollout_steps")
                if k in ck
            }
        )
    entries = json.loads((videos / "manifest.json").read_text())
    assert len(entries) == sum(map(len, CASES.values()))
    for ent in entries:
        path = videos / ent["mp4"]
        meta = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames,r_frame_rate,width,height",
                "-of",
                "json",
                str(path),
            ]
        )
        stream = json.loads(meta)["streams"][0]
        assert int(stream["nb_frames"]) == max(ent["gt_frames"], ent["pred_frames"])
        print(path, stream)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
