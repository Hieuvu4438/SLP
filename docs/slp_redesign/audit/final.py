"""All columns of the comparison table for stored validation outputs, each system scored by the same code. (CPU)

all body hand   SOKE DTW-JPE with the functions of slp.evaluation.metrics (same numbers as scripts/run.py)
body_step hand_step   the same distances divided by the length of the warping path, mean over clips, in cm: the sum along the path
                is smaller for a shorter output, this mean is not
length          frames of the output / frames of the reference, summed over the split
signs           glosses found by the two readers of real motion, mean of both (PHOENIX, CSL-Daily)
fgd             Frechet distance to the reference in the feature space of the reader `judge` (How2Sign: word reader)
fgd6, pace6     the same as fgd and pace after a 6 Hz low-pass on both sides: faster than that the reference only shakes
                (tracker noise, 13 mm at the wrist on PHOENIX), and imitating it is not signing
shake           rms distance of the wrists to their 6 Hz low-pass, median over clips, reference = 1
amp             wrist movement around the clip mean after a 3 Hz low-pass, median over clips of the ratio to the reference (left, right)
pace            how far the wrists travel within 0.2 s, median over clips, both hands, reference = 1
                both in the middle 80 % of the clip: lifting the hands at the start and dropping them at the end is no signing
usage: final.py <corpus> <system>[::label] ...        then: final.py <corpus> --table [<label> ...]
       final.py <corpus> --movement                   everything about movement again, for every stored row
       final.py <corpus> --steps <label> ...          body_step and hand_step for stored rows that lack them
Results: outputs/slp_redesign/final_<corpus>.json; per clip: outputs/slp_redesign/final/<corpus>_<label>.npz
"""

import json
import sys

import numpy as np
import torch
from joblib import Parallel, delayed
from kit import ROOT, Judge, fk_model, joints, split
from parts import outputs


def distance(p, t):
    from slp.evaluation.metrics import dtw_cost, pairwise_part_cost
    from slp.evaluation.smplx_fk import UPPER_BODY_IDX, default_fk

    torch.set_num_threads(1)
    fk = default_fk()
    (a, al, ar), (b, bl, br) = fk(p), fk(t)
    c = [pairwise_part_cost(a, b, None, "root"), pairwise_part_cost(a, b, UPPER_BODY_IDX, "root"), pairwise_part_cost(al, bl, None, "root"), pairwise_part_cost(ar, br, None, "root")]
    d, n = zip(*(dtw_cost(z) for z in c))
    return d[0], d[1], (d[2] + d[3]) / 2, 100 * d[1] / n[1], 50 * (d[2] / n[2] + d[3] / n[3])


@torch.no_grad()
def movement(fk, x):
    """(amplitude, travel within 0.2 s, the same after a 6 Hz low-pass, shaking above 6 Hz) of the wrists [2] in the middle 80 % of the clip"""
    from jitter import low

    b, _ = joints(fk, torch.as_tensor(np.asarray(x, np.float32)))
    w, middle = b[:, 5:7].numpy(), lambda v: v[len(v) // 10 : max(len(v) - len(v) // 10, len(v) // 10 + 1)]
    z, s = middle(low(w - b[:, :1].numpy(), 3)), low(w, 6)
    travel = [middle(np.linalg.norm(v[5:] - v[:-5], axis=-1)).mean(0) if len(w) > 5 else np.zeros(2) for v in (w, s)]
    return np.sqrt(((z - z.mean(0)) ** 2).sum(-1).mean(0)), *travel, np.sqrt(((w - s) ** 2).sum(-1).mean(0))


def moving(fk, y, ref):
    """columns of one system: y {clip: motion}, ref {clip: movement of the reference}"""
    m = {i: movement(fk, x) for i, x in y.items()}
    amp = np.median([m[i][0] / np.maximum(ref[i][0], 1e-4) for i in m], 0)
    rest = {k: np.median([q[j] for q in m.values()], 0).mean() / np.median([ref[i][j] for i in m], 0).mean() for j, k in ((1, "pace"), (2, "pace6"), (3, "shake"))}
    return dict(amp_l=amp[0], amp_r=amp[1], **rest)


class Natural:
    """Frechet distances to the reference in the feature space of the reader `judge`, as it is and after a 6 Hz low-pass on both sides"""

    def __init__(self, c, fk, gt):
        from retrieve import readers

        self.fk, self.net = fk, readers(c)["judge"][0]
        self.ref = [self.features(gt, k, True) for k in (False, True)]

    def features(self, y, smooth, apart=False):
        from jitter import low
        from lively import feats
        from recog import batched

        ft = batched(self.fk, [low(np.asarray(x, np.float32), 6) for x in y] if smooth else y)
        return [feats(self.net, [f]) for f in ft] if apart else feats(self.net, ft)

    def __call__(self, ids, y):
        from lively import frechet

        return {k: frechet(self.features(y, s), np.concatenate([self.ref[s][i] for i in ids])) for k, s in (("fgd", False), ("fgd6", True))}


def main(c, names, workers=6):
    torch.set_num_threads(4)
    sp, fk = split(c), fk_model()
    n = len(sp.inputs)
    gt = [np.asarray(sp.targets[i], np.float32) for i in range(n)]
    gloss = [x.get("gloss", "").split() for x in sp.inputs]
    judge, natural, ref = Judge(c), Natural(c, fk, gt), [movement(fk, x) for x in gt]
    f, d = ROOT / f"final_{c}.json", ROOT / "final"
    d.mkdir(exist_ok=True)
    for a in names:
        name, _, label = a.partition("::")
        z = outputs(c, name, sp)
        ids = sorted(z)
        y = [np.asarray(z[i], np.float32) for i in ids]
        D = np.array(Parallel(workers)(delayed(distance)(p, gt[i]) for p, i in zip(y, ids)))
        hits = judge(fk, y, [gloss[i] for i in ids])
        r = dict(system=name, n=len(ids), all=D[:, 0].mean(), body=D[:, 1].mean(), hand=D[:, 2].mean(), body_step=D[:, 3].mean(), hand_step=D[:, 4].mean(), length=sum(map(len, y)) / sum(len(gt[i]) for i in ids),
                 **natural(ids, y), **moving(fk, dict(zip(ids, y)), ref))
        if hits:
            r["signs"] = 100 * np.mean([h.sum() for h in hits.values()]) / sum(len(gloss[i]) for i in ids)
        r = {k: v if isinstance(v, (str, int)) else round(float(v), 4) for k, v in r.items()}
        T = json.loads(f.read_text()) if f.exists() else {}
        T[label or name] = r
        f.write_text(json.dumps(T, indent=1, ensure_ascii=False))
        np.savez(d / f"{c}_{label or name}.npz", ids=ids, dist=D, signs=np.array([len(gloss[i]) for i in ids]), **{f"hits_{k}": v for k, v in hits.items()})
        print(label or name, r, flush=True)


def again(c):
    sp, fk, f = split(c), fk_model(), ROOT / f"final_{c}.json"
    ref, natural = {i: movement(fk, x) for i, x in enumerate(sp.targets)}, Natural(c, fk, [np.asarray(t, np.float32) for t in sp.targets])
    for a, r in json.loads(f.read_text()).items():
        y = outputs(c, r["system"], sp)
        ids = sorted(y)
        new = {k: round(float(v), 4) for k, v in (natural(ids, [np.asarray(y[i], np.float32) for i in ids]) | moving(fk, y, ref)).items()}
        T = json.loads(f.read_text())
        T[a] |= new
        f.write_text(json.dumps(T, indent=1, ensure_ascii=False))
        print(a, new, flush=True)


def steps(c, labels, workers=6):
    sp, f = split(c), ROOT / f"final_{c}.json"
    for a in labels:
        z = outputs(c, json.loads(f.read_text())[a]["system"], sp)
        D = np.array(Parallel(workers)(delayed(distance)(np.asarray(z[i], np.float32), np.asarray(sp.targets[i], np.float32)) for i in sorted(z)))
        T = json.loads(f.read_text())
        assert abs(T[a]["body"] - D[:, 1].mean()) < 1e-3, (a, T[a]["body"], D[:, 1].mean())
        T[a] |= dict(body_step=round(float(D[:, 3].mean()), 4), hand_step=round(float(D[:, 4].mean()), 4))
        f.write_text(json.dumps(T, indent=1, ensure_ascii=False))
        print(a, {k: T[a][k] for k in ("body", "hand", "body_step", "hand_step", "length")}, flush=True)


def table(c, labels):
    T = json.loads((ROOT / f"final_{c}.json").read_text())
    s = ROOT / f"siclip_{c}.json"
    C = json.loads(s.read_text()) if s.exists() else {}
    signs = any("signs" in r for r in T.values())
    print("| Hệ | DTW All | Body | Hand | Độ dài |" + " Dấu đọc được % |" * signs + " SiCLIP R@1 (bản gốc / bản sửa) | FGD | Biên độ T/P | Nhịp |")
    print("|---|" + "--:|" * (4 + signs + 4))
    for a in labels or T:
        r, q = T[a], C.get(a)
        v = [f"{r['all']:.2f}", f"{r['body']:.2f}", f"{r['hand']:.2f}", f"{r['length']:.2f}"] + [f"{r['signs']:.1f}"] * signs + [f"{q['release']:.1f} / {q['corrected']:.1f}" if q else "–", f"{r['fgd']:.0f}", f"{r['amp_l']:.2f} / {r['amp_r']:.2f}", f"{r['pace']:.2f}"]
        print(f"| {a} | " + " | ".join(v).replace(".", ",") + " |")


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if "--steps" in a:
        steps(c, [x for x in a if x != "--steps"])
    elif "--movement" in a:
        torch.set_num_threads(4)
        again(c)
    elif "--table" in a:
        table(c, [x for x in a if x != "--table"])
    else:
        main(c, a)
