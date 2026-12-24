"""Render GT against V23 for cases picked by a fixed rule, not by eye. (CPU)

shape  : wrist error <= corpus median and fingertip error in the top decile, median-ranked inside
palm   : wrist error <= corpus median and palm error in the top decile, median-ranked inside
flat   : lowest-decile right-hand path ratio, median-ranked inside
typical: clip closest to the corpus median on wrist, palm and fingertip error together
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import NAMES, OUT, load, split

from methods.chereme_anchor_flow import render_vis as vis


def pick(c):
    d = pd.read_csv(f"outputs/caf_audit14/probes/{c}.csv").query("mode=='free'").set_index("idx")
    r = pd.read_csv(OUT / f"{c}_rhythm.csv").set_index("idx")
    d["ratio"] = r.p_path_R / r.g_path_R
    d = d[d["T"].between(50, 170)]
    near = d[d.wrist <= d.wrist.median()]
    mid = lambda q, k: int(q.sort_values(k).index[len(q) // 2])
    out = {
        "shape": mid(near[near.tip >= d.tip.quantile(0.9)], "tip"),
        "palm": mid(near[near.so3 >= d.so3.quantile(0.9)], "so3"),
        "flat": mid(d[(d.ratio <= d.ratio.quantile(0.1)) & (r.g_right_share.reindex(d.index) > 0.4)], "ratio"),
    }
    z = sum(((d[k] - d[k].median()) / d[k].std()) ** 2 for k in ("wrist", "so3", "tip"))
    out["typical"] = int(z.idxmin())
    return d, out


def main(folder):
    torch.set_num_threads(4)
    folder.mkdir(parents=True, exist_ok=True)
    seg = json.loads(Path("third_party/SOKE/deps/smpl_models/smplx_vert_segmentation.json").read_text())
    fk = vis.SMPLXJoints(device="cpu")
    rows = []
    for c in NAMES:
        d, cases = pick(c)
        sp, p = split(c), load(f"{c}_free")
        for kind, i in cases.items():
            q = d.loc[i]
            rec = dict(corpus=c, idx=i, name=sp.inputs[i]["name"], text=sp.inputs[i]["text"], fps=vis.CORPORA[c][-1],
                       gt=sp.targets[i], pred=p[i], body_jpe=q.body, hand_jpe=q.hand, pa_hand=None)
            e = vis.render_clip(fk, seg, rec, folder, i)
            for f, s in (("mp4", ".mp4"), ("keyframes_jpg", ".jpg")):
                t = folder / f"{c}_{kind}_{i}{s}"
                Path(e[f]).replace(t)
                e[f] = t.name
            e.update(kind=kind, wrist=float(q.wrist), palm=float(q.so3), tip=float(q.tip), right_path_ratio=float(q.ratio), text=rec["text"], gloss=sp.inputs[i].get("gloss", ""))
            rows.append(e)
            print(c, kind, i, {k: round(e[k], 2) for k in ("wrist", "palm", "tip", "right_path_ratio")}, e["gloss"] or e["text"], flush=True)
    (folder / "manifest.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
