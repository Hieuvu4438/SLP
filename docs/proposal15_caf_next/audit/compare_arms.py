"""Sign-by-sign picture of GT, V23 and trained arms, with the clips picked by a fixed rule. (CPU)

usage: compare_arms.py <corpus> <base arm> <arm> [more arms]
One column per annotated sign: the GT frame at the centre of the sign, and each system at the frame
that the DTW path pairs with it. Glosses the independent judge reads correctly are marked "ok".
Rule: clips with 4-7 signs, ranked by (judge hits of <arm> - judge hits of <base arm>) / signs, then the
clips at the 10th, 50th and 90th percentile and the one nearest the middle of the top 5 %. Losses show too.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from common import OUT, load, split
from PIL import Image, ImageDraw, ImageFont
from recog import Reader, align, batched
from scipy.spatial.distance import cdist

from methods.chereme_anchor_flow import render_vis as vis
from methods.chereme_anchor_flow.geometry import KinemaSMPLX
from methods.chereme_anchor_flow.ses.reader import ctc_windows
from slp.evaluation.metrics import dtw_path

c, base, *arms = sys.argv[1:]
torch.set_num_threads(4)
FONT = next((p for p in Path("/usr/share/fonts").rglob("NotoSansCJK-Regular.ttc")), None) or next(Path("/usr/share/fonts").rglob("DejaVuSans.ttf"))
font = ImageFont.truetype(str(FONT), 24)
folder = OUT / "compare"
folder.mkdir(exist_ok=True)
va = split(c)
S = {a: np.load(OUT / f"score_{c}_{a}.npz") for a in (base, arms[0])}
nsign = S[base]["len"]
gain = (S[arms[0]]["judge"] - S[base]["judge"]) / nsign
ok = np.flatnonzero((nsign >= 4) & (nsign <= 7) & np.array([40 <= len(t) <= 200 for t in va.targets]))
rank = ok[np.lexsort((ok, gain[ok]))]
cases = {f"p{q}": int(rank[int(q / 100 * (len(rank) - 1))]) for q in (10, 50, 90, 97)}
d = torch.load(OUT / f"{c}_judge.pt", weights_only=False, map_location="cpu")
net = Reader(81, len(d["vocab"]), d.get("width", 384))
net.load_state_dict(d["state"])
net.eval()
ix = {g: k for k, g in enumerate(d["vocab"])}
kin = KinemaSMPLX().eval()
fk = vis.SMPLXJoints(device="cpu")
import json

seg = json.loads(Path("third_party/SOKE/deps/smpl_models/smplx_vert_segmentation.json").read_text())
faces = np.asarray(fk.layer.faces, dtype=np.int32)


@torch.no_grad()
def logp(x):
    f = torch.as_tensor(np.asarray(x[0], np.float32))[None]
    lp, n = net(f, torch.ones(1, f.shape[1], dtype=torch.bool))
    return lp[0, : int(n[0])].numpy()


def read(lp):
    k = lp.argmax(-1)
    return [int(a) for i, a in enumerate(k) if a and (i == 0 or a != k[i - 1])]


def points(x):
    j = np.asarray(fk(np.asarray(x, np.float32))[0])
    j = j - j[:, 12:13]
    return j[:, list(range(16, 22)) + list(range(25, 55))].reshape(len(j), -1)


for kind, i in cases.items():
    glosses = va.inputs[i]["gloss"].split()
    ref = [ix.get(g, -1) for g in glosses]
    rows = [("GT", np.asarray(va.targets[i], np.float32))] + [(("V23" if a == "free" else a), np.asarray(load(f"{c}_{a}")[i], np.float32)) for a in dict.fromkeys(("free", base, *arms))]
    lps = [logp(batched(kin, [x])) for _, x in rows]
    w = ctc_windows(lps[0], [max(k, 1) for k in ref], len(rows[0][1]))
    if w is None:
        print("no alignment", c, kind, i)
        continue
    mid = [min(len(rows[0][1]) - 1, (a + b) // 2) for a, b in w]
    pg = points(rows[0][1])
    sheet = []
    for (name, x), lp in zip(rows, lps):
        good = set(align(read(lp), ref)[1])
        if name == "GT":
            at = mid
        else:
            a, b = dtw_path(cdist(points(x), pg))
            at = [int(np.median(a[b == m])) for m in mid]
        v = vis._smplx_vertices(fk, x)
        cells = []
        for k, t in enumerate(at):
            im = Image.fromarray(cv2.resize(vis._render_panel(v[t], faces, seg, (81, 217, 189) if k in good else (200, 90, 80)), (360, 450), interpolation=cv2.INTER_AREA))
            dr = ImageDraw.Draw(im)
            dr.text((8, 2), f"{name}  {glosses[k]}" + ("  ok" if k in good else ""), font=font, fill=(237, 242, 250))
            cells.append(np.asarray(im))
        sheet.append(np.concatenate(cells, 1))
    f = folder / f"{c}_{arms[0]}_{kind}_{i}.jpg"
    cv2.imwrite(str(f), np.concatenate(sheet, 0)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f, "gain", round(float(gain[i]), 2), " ".join(glosses), flush=True)
