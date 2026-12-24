"""Render real-time videos and compare independently selected closest approaches."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from methods.chereme_anchor_flow import render_vis as vis
from probes import split

CASES = {
    "phoenix": [189, 294, 108],
    "csl": [339, 651, 747, 1053],
    "how2sign": [1347, 197, 269, 343],
}


def run(folder, out):
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    seg = json.loads(
        Path("third_party/SOKE/deps/smpl_models/smplx_vert_segmentation.json").read_text()
    )
    fk = vis.SMPLXJoints(device="cpu")
    faces = np.asarray(fk.layer.faces, dtype=np.int32)
    report = []
    for corpus, ids in CASES.items():
        sp = split(corpus)
        poses = np.load(folder / f"{corpus}_free.npz")
        df = pd.read_csv(folder / f"{corpus}.csv").query("mode=='free'").set_index("idx")
        for idx in ids:
            row = df.loc[idx]
            rec = dict(
                corpus=corpus,
                idx=idx,
                name=sp.inputs[idx]["name"],
                text=sp.inputs[idx]["text"],
                fps=vis.CORPORA[corpus][-1],
                gt=sp.targets[idx],
                pred=poses[str(idx)],
                body_jpe=row.body,
                hand_jpe=row.hand,
                pa_hand=None,
            )
            entry = vis.render_clip(fk, seg, rec, out, idx)
            key = f"{corpus}_{idx}"
            for field, suffix in [("mp4", ".mp4"), ("keyframes_jpg", ".jpg")]:
                path = out / (key + suffix)
                Path(entry[field]).replace(path)
                entry[field] = path.name
            panels = []
            for name, seq, color, expected in [
                ("GT", rec["gt"], (81, 217, 189), row.near_g),
                ("V23", rec["pred"], (255, 173, 75), row.near_p),
            ]:
                j = torch.as_tensor(fk(seq)[0]).cpu().numpy()
                dist = 100 * np.linalg.norm(j[:, 20] - j[:, 21], axis=-1)
                costs = np.lib.stride_tricks.sliding_window_view(dist, 3).max(1)
                mid = int(costs.argmin()) + 1
                assert abs(costs.min() - expected) < 0.01
                entry[name] = {"frame": mid + 1, "max3_cm": float(costs.min())}
                v = vis._smplx_vertices(fk, seq[mid : mid + 1])[0]
                im = vis._render_panel(v, faces, seg, color)
                vis._put_text(
                    im,
                    f"{name}   {key}    frame {mid + 1}/{len(seq)}    max3 {costs.min():.1f} cm",
                    15,
                    39,
                    0.72,
                    color,
                )
                panels.append(im)
            cv2.imwrite(str(out / (key + "_near.jpg")), np.concatenate(panels, axis=1)[:, :, ::-1])
            report.append(entry)
            (out / "manifest.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n"
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
