"""Scores next to signals whose content is known, as in "Auditing the Evaluation of SLP with Known-Content Controls" (2612.41070).

make    writes the control motions as runs of outputs/caf_improve/pred, so that every measure can score them:
        known_still   the mean pose of the reference clip                       no content
        known_damp25  the reference at a quarter of its movement                almost none
        known_wrong   the reference of another sentence, stretched to length    another sentence
        known_other   the same sentence by another signer (clips without one stand still; only the others are reported)
        <run>_swapped the motions of a system exchanged between sentences       another sentence
report  Uni-Sign translations (bt_caf.py) and SOKE distances side by side; 95 % intervals, sentences drawn again. (CPU)

usage: known_content.py make <corpus> [<run to swap> ...]
       known_content.py report <corpus> [tuned] <name in the translation file>[=<output of parts.outputs>] ...     tuned: reader_tune.py
"""

import json
import re
import sys

import numpy as np
from kit import ROOT, Scorer, fk_model, split
from parts import outputs

PRED = ROOT.parent / "caf_improve/pred"


def stretch(x, n):
    at, own = np.linspace(0, len(x) - 1, n), np.arange(len(x))
    return np.stack([np.interp(at, own, x[:, d]) for d in range(x.shape[1])], 1).astype(np.float32)


def others(texts, rng):
    """for every clip another clip with a different sentence; every clip is used once"""
    p = rng.permutation(len(texts))
    for _ in range(100):
        bad = [i for i in range(len(p)) if texts[i] == texts[p[i]]]
        if not bad:
            return p
        for i in bad:
            j = rng.integers(len(p))
            p[i], p[j] = p[j], p[i]
    raise RuntimeError("no exchange found")


def make(c, *runs):
    sp = split(c)
    real, texts, rng = sp.targets, [x["text"] for x in sp.inputs], np.random.default_rng(0)
    n, p, q = len(real), others(texts, rng), others(texts, rng)
    still = [np.repeat(x.mean(0, keepdims=True), len(x), 0) for x in real]
    twin = outputs(c, "other signer", sp)
    new = {
        "known_still": still,
        "known_damp25": [m + 0.25 * (x - m) for x, m in zip(real, still)],
        "known_wrong": [stretch(np.asarray(real[p[i]]), len(real[i])) for i in range(n)],
        "known_other": [twin.get(i, still[i]) for i in range(n)],
    }
    for r in runs:
        z = outputs(c, f"caf:{r}", sp)
        new[f"{r}_swapped"] = [z[int(k)] for k in q]
    for name, xs in new.items():
        np.savez(PRED / f"{c}_{name}.npz", **{str(i): np.asarray(x, np.float32) for i, x in enumerate(xs)})
        print(name, n, "clips", "two signers:" if name == "known_other" else "", len(twin) if name == "known_other" else "")


def report(c, *names):
    sys.argv = ["bt_report.py"]  # its helpers only
    from bt_report import bleu, counts
    from bt_report import units as plain

    def units(c, t):
        return re.findall(r"\w+", t.lower()) if c == "phoenix" else plain(c, t)

    tuned, names = "tuned" in names, [a for a in names if a != "tuned"]
    d, sp = json.loads((ROOT / "bt" / f"{c}_{'tuned' if tuned else 'bt'}.json").read_text()), split(c)
    texts, n = [x["text"] for x in sp.inputs], len(sp.inputs)
    assert d["refs"] == texts
    twin = np.isin(np.arange(n), list(outputs(c, "other signer", sp)))
    ref, S, rng = [units(c, t) for t in texts], Scorer(c, fk_model("cpu")), np.random.default_rng(0)
    draws = {}
    for part, keep in (("all", np.ones(n, bool)), ("twin", twin if twin.sum() > 100 else np.ones(n, bool))):
        ids = np.flatnonzero(keep)
        _, g = np.unique([texts[i] for i in ids], return_inverse=True)
        rows = [ids[g == k] for k in range(g.max() + 1)]
        draws[part] = ids, [np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))]) for _ in range(1000)]
    print(f"{c}: {n} clips, {twin.sum()} with another signer of the same sentence\n{'':26s}{'length':>7s}{'Body':>8s}{'Hand':>8s}{'BLEU-4, all clips':>26s}{'% real':>8s}{'BLEU-4, two signers':>26s}{'% real':>8s}")
    table = {}
    for a in ("gt=GT", *names):
        key, _, src = a.partition("=")
        z = outputs(c, src or f"caf:{key}", sp)
        x = [np.asarray(z[i] if i in z else np.zeros((1, 133)), np.float32) for i in range(n)]  # a missing clip: one still frame, an empty translation
        S(f"known_{key}", x)
        m = np.array([counts(units(c, h), r) for h, r in zip(d[key], ref)])
        table[key] = {p: (bleu(m[i], 4), [bleu(m[b], 4) for b in B]) for p, (i, B) in draws.items()}
        line = f"{key:26s}{np.mean([len(q) / len(t) for q, t in zip(x, sp.targets)]):7.2f}"
        only = twin if key == "known_other" else np.ones(n, bool)
        line += f"{S.last['body'][only].mean():8.3f}{S.last['hand'][only].mean():8.3f}"
        for p in ("all", "twin"):
            v, q = table[key][p]
            line += f"{'(only two signers)':>34s}" if key == "known_other" and p == "all" else f"{v:9.2f} [{np.quantile(q, .025):5.2f}, {np.quantile(q, .975):5.2f}]{100 * v / table['gt'][p][0]:9.0f}"
        print(line, flush=True)


if __name__ == "__main__":
    {"make": make, "report": report}[sys.argv[1]](*sys.argv[2:])
