"""Side-by-side videos of validation clips: ground truth and systems, each at its own length. (CPU)

usage: video.py <corpus> <system>[::label] [...] --ids 3,8 [--out DIR]     systems as in parts.outputs
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from kit import ROOT, split
from look import FONT
from parts import outputs
from PIL import Image, ImageDraw, ImageFont

from methods.chereme_anchor_flow import render_vis as vis

W, H, TOP = 480, 600, 70


def main(argv):
    out = ROOT / "look"
    if "--out" in argv:
        k = argv.index("--out")
        out, argv = Path(argv[k + 1]), argv[:k] + argv[k + 2 :]
    k = argv.index("--ids")
    ids, argv = [int(i) for i in argv[k + 1].split(",")], argv[:k] + argv[k + 2 :]
    c, *names = argv

    sp, fps, body = split(c), vis.CORPORA[c][2], vis.SMPLXJoints(device="cpu")
    seg = json.loads(Path("third_party/SOKE/deps/smpl_models/smplx_vert_segmentation.json").read_text())
    faces = np.asarray(body.layer.faces, dtype=np.int32)
    P = {"Người thật": sp.targets}
    for a in names:
        a, b = a.split("::")[0], a.split("::")[-1]
        P[b] = outputs(c, a, sp)
    font, small = ImageFont.truetype(str(FONT), 24), ImageFont.truetype(str(FONT), 17)
    out.mkdir(exist_ok=True)
    for i in ids:
        V = {a: vis._smplx_vertices(body, np.asarray(p[i], np.float32)) for a, p in P.items()}
        x = sp.inputs[i]
        head = Image.new("RGB", (W * len(V), TOP), (20, 35, 54))
        d = ImageDraw.Draw(head)
        d.text((10, 4), x["text"][:110], font=small, fill=(237, 242, 250))
        d.text((10, 38), x.get("gloss", "")[:110], font=small, fill=(150, 170, 195))
        f = out / f"{c}_val_{i}.mp4"
        w = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W * len(V)}x{H + TOP}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(f)], stdin=subprocess.PIPE)
        for t in range(max(map(len, V.values()))):
            row = []
            for a, v in V.items():
                im = Image.fromarray(cv2.resize(vis._render_panel(v[min(t, len(v) - 1)], faces, seg, (90, 120, 160)), (W, H), interpolation=cv2.INTER_AREA))
                ImageDraw.Draw(im).text((10, 5), a + ("" if t < len(v) else " (hết)"), font=font, fill=(237, 242, 250))
                row.append(np.asarray(im))
            w.stdin.write(np.concatenate((np.asarray(head), np.concatenate(row, 1)), 0).tobytes())
        w.stdin.close()
        print(f, w.wait(), {a: len(v) for a, v in V.items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
