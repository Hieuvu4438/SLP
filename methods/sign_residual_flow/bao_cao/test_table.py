"""Test table of the report from stored motion: ours against V23, paired, plus clip lengths and signs that a reader finds. (CPU; no network of ours runs)

usage: test_table.py [corpus ...]      -> methods/sign_residual_flow/bao_cao/test_<corpus>.json
Confidence intervals: bootstrap over sentences (CSL), videos (How2Sign) or broadcasts (PHOENIX), 95 %.
The reader was trained with glosses on training clips only; it scores, it never helped to generate.
"""

import glob
import json
import sys
from pathlib import Path

import kit
import numpy as np
import torch
import yaml

from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import soke_protocol_scores

torch.set_num_threads(8)
DATA = dict(phoenix="phoenix_smplx", csl="csl_smplx", how2sign="how2sign_smplx_soke")
runs = {}
for m in sorted(glob.glob("outputs/runs/report_residual_test/articulator_flow/*/metrics.json")):
    d = yaml.safe_load((Path(m).parent / "config.yaml").read_text())["data"]
    if (Path(m).parent / "predictions.npz").exists():
        runs[d["source"]] = Path(m).parent
for c in sys.argv[1:] or DATA:
    s = load_sign_smplx_split(yaml.safe_load(Path(f"configs/data/{DATA[c]}.yaml").read_text()), "test")
    gt = [np.asarray(t, np.float32) for t in s.targets]
    names = [x["name"] for x in s.inputs]
    z = np.load(runs[c] / "predictions.npz")
    ours = [z[n.replace("/", "__")] for n in names]
    v = np.load(f"outputs/chereme_anchor_flow/v23/frozen_test/{c}/run/predictions.npz")
    old = [v[n.replace("/", "__")] for n in names]
    # a YouTube id has 11 characters: <id>_<sentence>-<part>-rgb_front
    group = [x["text"].strip() if c == "csl" else n[:11] if c == "how2sign" else n.rsplit("-", 1)[0] for x, n in zip(s.inputs, names)]
    _, g = np.unique(group, return_inverse=True)
    out, per = dict(corpus=c, clips=len(names), groups=int(g.max()) + 1, run=str(runs[c])), {}
    for tag, p in (("V23", old), ("ours", ours)):
        q = soke_protocol_scores(p, gt)
        per[tag] = dict(body=q["jpe_body"], hand=0.5 * (q["jpe_lhand"] + q["jpe_rhand"]))
        out[tag] = {k: float(x.mean()) for k, x in per[tag].items()} | dict(length=sum(map(len, p)) / sum(map(len, gt)))
    if c != "how2sign":
        gloss, judge, fk = [x["gloss"].split() for x in s.inputs], kit.Judge(c), kit.fk_model("cpu")
        n = np.array([len(q) for q in gloss])
        for tag, p in (("V23", old), ("ours", ours), ("real", gt)):
            for k, h in judge(fk, p, gloss).items():
                h = np.asarray(h, float)
                out.setdefault(tag, {})[k] = 100 * h.sum() / n.sum()
                per.setdefault(tag, {})[k] = h
    np.savez(f"outputs/caf_improve/report/test_per_clip_{c}.npz", group=g, **{f"{t}_{k}": x for t, q in per.items() for k, x in q.items()})
    rng = np.random.default_rng(0)
    for k in per["ours"]:
        d = np.bincount(g, per["ours"][k] - per["V23"][k])
        w = np.bincount(g, n if k in ("judge", "reader") else np.ones(len(g)))
        i = rng.integers(0, len(d), (4000, len(d)))
        b = d[i].sum(1) / w[i].sum(1) * (100 if k in ("judge", "reader") else 1)
        out[f"difference_{k}"] = [float(d.sum() / w.sum() * (100 if k in ("judge", "reader") else 1)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]
    Path(f"methods/sign_residual_flow/bao_cao/test_{c}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
