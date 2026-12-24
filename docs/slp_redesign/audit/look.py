"""Contact sheet: ground truth against systems, one column per sign, clips picked by a fixed rule. (CPU)

Column = GT frame at the centre of the sign and, for each system, the frame paired with it by DTW. Tick = the reader
finds that sign in the clip. Clips: 4-7 signs, ranked by (hits of the last system - hits of the first) / signs; the
10th, 50th and 90th percentile are drawn, so losses show too.
How2Sign has no gloss: eight frames at equal distances instead, no ticks, clips
of 4-7 content words ranked by the relative gain in DTW (body + hand).
usage: look.py <corpus> <system>[::label] [...] [--ids 3,8] [--out DIR]     systems as in parts.outputs
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from content import content
from kit import ROOT, Scorer, fk_model, split
from parts import outputs
from PIL import Image, ImageDraw, ImageFont
from recog import align, batched, collate
from scipy.spatial.distance import cdist

from methods.chereme_anchor_flow import render_vis as vis
from methods.chereme_anchor_flow.ses.reader import ctc_windows
from slp.evaluation.metrics import dtw_path


FONT = ROOT / "fonts" / "NotoSansSC-Bold.otf"
GOOD, BAD, PLAIN = (28, 132, 92), (176, 58, 46), (70, 90, 120)


def main(argv):
    ids, out = None, ROOT / "look"
    if "--out" in argv:
        k = argv.index("--out")
        out, argv = Path(argv[k + 1]), argv[:k] + argv[k + 2 :]
    if "--ids" in argv:
        k = argv.index("--ids")
        ids, argv = [int(i) for i in argv[k + 1].split(",")], argv[:k] + argv[k + 2 :]
    c, *names = argv
    label = {a.split("::")[0]: a.split("::")[-1] for a in names} | {"GT": "Người thật"}
    names = [a.split("::")[0] for a in names]
    from common import OUT
    from score_arm import reader

    torch.set_num_threads(4)
    sp, fk = split(c), fk_model("cpu")
    n = len(sp.inputs)
    gt = [np.asarray(sp.targets[i], np.float32) for i in range(n)]
    P, have = {}, np.ones(n, bool)
    for a in names:
        z = outputs(c, a, sp)
        P[a] = [np.asarray(z.get(i, gt[i]), np.float32) for i in range(n)]
        have &= [i in z for i in range(n)]  # a clip that some system lacks is never drawn
    if c == "how2sign":
        gloss, S, cost = [["·"] * 8 for _ in range(n)], Scorer(c, fk), []
        for a in (names[0], names[-1]):
            S("look_" + a, P[a])
            cost.append(S.last["body"] + S.last["hand"])
        gain, size = (cost[0] - cost[1]) / cost[0], np.array([len(content(c, x["text"])) for x in sp.inputs])
    else:
        gloss = [x["gloss"].split() for x in sp.inputs]
        net, ix = reader(OUT / f"{c}_judge.pt")
        ref = [[ix.get(g, -1) for g in r] for r in gloss]
        size = np.array(list(map(len, gloss)))

    @torch.no_grad()
    def logp(seqs):
        out, ft = [], batched(fk, seqs)
        for s in range(0, len(ft), 32):
            lp, m = net(*collate(ft[s : s + 32]))
            out += [lp[b, : int(m[b])].numpy() for b in range(len(m))]
        return out

    def read(lp):
        k = lp.argmax(-1)
        return [int(a) for i, a in enumerate(k) if a and (i == 0 or a != k[i - 1])]

    if c != "how2sign":
        L = {a: logp(P[a]) for a in (names[0], names[-1])}
        hits = {a: np.array([len(align(read(q), r)[1]) for q, r in zip(L[a], ref)]) for a in L}
        gain = (hits[names[-1]] - hits[names[0]]) / np.maximum(size, 1)
    if ids is None:
        ok = np.flatnonzero(have & (size >= 4) & (size <= 7) & np.array([40 <= len(t) <= 200 for t in gt]))
        rank = ok[np.lexsort((ok, gain[ok]))]
        ids = [int(rank[int(q * (len(rank) - 1))]) for q in (0.1, 0.5, 0.9)]
    font = ImageFont.truetype(str(FONT if FONT.exists() else next(Path("/usr/share/fonts").rglob("DejaVuSans.ttf"))), 19)
    body = vis.SMPLXJoints(device="cpu")
    seg = json.loads(Path("third_party/SOKE/deps/smpl_models/smplx_vert_segmentation.json").read_text())
    faces = np.asarray(body.layer.faces, dtype=np.int32)

    def points(x):
        j = np.asarray(body(x)[0])
        j = j - j[:, 12:13]
        return j[:, list(range(16, 22)) + list(range(25, 55))].reshape(len(j), -1)

    out.mkdir(exist_ok=True)
    for i in ids:
        rows = [("GT", gt[i])] + [(a, P[a][i]) for a in names]
        if c == "how2sign":
            lps, w = [None] * len(rows), [(int(a), int(b)) for a, b in zip(*[np.linspace(0, len(gt[i]), 9)[q:][:8] for q in (0, 1)])]
        else:
            lps = logp([x for _, x in rows])
            w = ctc_windows(lps[0], [max(k, 1) for k in ref[i]], len(gt[i]))
        if w is None:
            continue
        mid, pg, sheet = [min(len(gt[i]) - 1, (a + b) // 2) for a, b in w], points(gt[i]), []
        for (name, x), lp in zip(rows, lps):
            good = set() if lp is None else set(align(read(lp), ref[i])[1])
            at = mid
            if name != "GT":
                a, b = dtw_path(cdist(points(x), pg))
                at = [int(np.median(a[b == m])) for m in mid]
            v, cells = vis._smplx_vertices(body, x), []
            for k, t in enumerate(at):
                ok = PLAIN if lp is None else GOOD if k in good else BAD
                im = Image.fromarray(cv2.resize(vis._render_panel(v[t], faces, seg, ok), (300, 375), interpolation=cv2.INTER_AREA))
                d = ImageDraw.Draw(im)
                d.rectangle((0, 0, 300, 27), fill=ok)
                d.text((6, 0), label[name] if lp is None else f"{label[name]}: {gloss[i][k]}", font=font, fill=(255, 255, 255))
                if lp is None:
                    cells.append(np.asarray(im))
                    continue
                d.line([(274, 14), (280, 20), (291, 7)] if k in good else [(276, 7), (290, 20)], fill=(255, 255, 255), width=3)
                if k not in good:
                    d.line([(290, 7), (276, 20)], fill=(255, 255, 255), width=3)
                cells.append(np.asarray(im))
            sheet.append(np.concatenate(cells, 1))
        f = out / f"{c}_{names[-1] if out == ROOT / 'look' else 'val'}_{i}.jpg"
        cv2.imwrite(str(f), np.concatenate(sheet, 0)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f, "gain", round(float(gain[i]), 2), sp.inputs[i]["text"], "|", " ".join(gloss[i]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
