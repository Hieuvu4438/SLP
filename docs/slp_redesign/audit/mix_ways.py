"""Points on the way from a rendering to a transported motion, per part of the body; both on the same frames. (CPU)

usage: mix_ways.py <corpus> <start> <end> <lifted> <setting> ...      start, end, lifted = stored outputs (names as in final.py)
setting = <share for trunk + arms>,<share for the fingers>,<share for the face>; a share is a number, or `lift` = as in <lifted>,
or <number>+lift for both
"""

import json
import sys

import numpy as np
from final import Natural, movement, moving
from kit import ROOT, Scorer, fk_model, save, split
from parts import outputs

PARTS = (slice(0, 30), slice(30, 120), slice(120, 133))


def main(c, start, end, lifted, *settings):
    va = split(c)
    A, B, C = ({i: np.asarray(x, np.float32) for i, x in outputs(c, n, va).items()} for n in (start, end, lifted))
    for z in (B, C):  # lengths predicted on the CPU and on the GPU differ by one frame in 9 of 519 clips
        odd = [i for i in A if len(A[i]) != len(z[i])]
        assert len(odd) <= 12 and all(abs(len(A[i]) - len(z[i])) == 1 for i in odd), "other frames"
        for i in odd:
            t = np.linspace(0, len(z[i]) - 1, len(A[i]))
            z[i] = np.stack([np.interp(t, np.arange(len(z[i])), v) for v in z[i].T], 1).astype(np.float32)
    fk, gt = fk_model("cpu"), [np.asarray(t, np.float32) for t in va.targets]
    S, natural, ref = Scorer(c), Natural(c, fk, gt), {i: movement(fk, x) for i, x in enumerate(gt)}
    for s in settings:
        y = []
        for i in range(len(gt)):
            z = A[i].copy()
            for u, w in zip(PARTS, s.split(",")):
                for k in w.split("+"):
                    z[:, u] += C[i][:, u] - A[i][:, u] if k == "lift" else float(k) * (B[i][:, u] - A[i][:, u])
            y.append(z)
        name = f"{end} ways {s}"
        S(name, y)
        save(f"{c}_{name}", y)
        n = natural(range(len(y)), y) | moving(fk, dict(enumerate(y)), ref)
        print("      ", {a: round(float(b), 3) for a, b in n.items()}, flush=True)
        with open(ROOT / "transport_pilot.jsonl", "a") as f:
            f.write(json.dumps(dict(corpus=c, name=name, **{a: float(b) for a, b in n.items()}, body=float(S.last["body"].mean()), hand=float(S.last["hand"].mean()), signs=float(np.mean([100 * S.last[k].sum() / S.n.sum() for k in S.last if k not in ("body", "hand")])))) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
