"""Does a generated clip lie nearer to ITS reference clip than to the clips of other sentences? (CPU)

The motion encoder of SiCLIP (not ours) gives one vector per 4 frames. Two similarities of two clips:
  mean    cosine of the mean vectors, the mean of all real clips taken away
  token   every vector with its nearest one of the other clip, averaged, both ways
Rank of the reference among the real clips with another sentence -> MRR, R@1 [95 % by resampling sentences].
Real motion of another signer of the same sentence says what is possible; clips without content say what is chance.
usage: siclip_p2p.py <corpus> <system>[::label] ...     systems as in parts.outputs; needs the venv of siclip.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def ranks(q, g, text, keep):
    """q[i] a clip for sentence i, g[i] the reference -> rank of g[i] for q[i] among g[j] with another sentence, two ways"""
    mean = np.mean([x.mean(0) for x in g], 0)
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
    a, b = (unit(np.stack([x.mean(0) for x in z]) - mean) for z in (q, g))
    G, own = np.concatenate(g), np.concatenate([np.full(len(x), k) for k, x in enumerate(g)])
    start, size = np.r_[0, np.cumsum([len(x) for x in g])[:-1]], np.array([len(x) for x in g])
    G, out = unit(G - mean), {"mean": [], "token": []}
    assert own[-1] == len(g) - 1
    for i in keep:
        s = unit(q[i] - mean) @ G.T  # [tokens of the clip, all real tokens]
        near = np.maximum.reduceat(s, start, axis=1).mean(0) + np.add.reduceat(s.max(0), start) / size
        for k, v in (("mean", b @ a[i]), ("token", near)):
            out[k].append(1 + int((v[text != text[i]] > v[i]).sum()))
    return {k: np.array(v) for k, v in out.items()}


def score(d):
    import torch
    from configs.experiments.morae_slp import score_ssl_siclip as S
    from lightning_fabric.utilities.device_dtype_mixin import _DeviceDtypeModuleMixin as Lightning
    from slp.data.sign_smplx import load_stats

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 6)))
    Lightning.cuda = torch.nn.Module.cuda = torch.Tensor.cuda = lambda self, *a, **k: self
    m = json.loads((d / "manifest.json").read_text())
    root = Path.cwd()  # the loader changes it
    model, size, stats, crop = S.load_scorer(m["corpus"])
    source, text = load_stats(root / "third_party/SOKE/deps/stats"), np.array(m["texts"])
    seen, now = [], {}
    forward = model.val_clip_forward
    model.val_clip_forward = lambda data: (now.update(length=data["length"]), forward(data))[1]
    model.pose_proj.register_forward_hook(lambda _, i, o: seen.extend(v[: max(1, n // 4)].float().cpu().numpy().astype(np.float32) for v, n in zip(o, now["length"])))
    name, count = np.unique(text, return_inverse=True)[1], None
    count = np.bincount(name)[name]
    rng, real = np.random.default_rng(0), None
    f = root / f"outputs/slp_redesign/siclip_p2p_{m['corpus']}.json"
    T = json.loads(f.read_text()) if f.exists() else {}
    for k, label in enumerate(m["names"]):
        with np.load(d / f"{k}.npz") as z:
            x = [z[str(i)] for i in m["ids"]]
        seen.clear()
        S.evaluate(model, size, m["texts"], x, source, stats, crop)
        assert len(seen) == len(text), (len(seen), len(text))
        q = list(seen)
        if k == 0:
            real = q
            continue
        keep = np.flatnonzero(count > 1) if "other" in label else np.arange(len(text))
        T[label] = dict(n=len(keep))
        line = f"{label:26s} n {len(keep):4d}"
        for how, r in ranks(q, real, text, keep).items():
            groups = [np.flatnonzero(name[keep] == g) for g in np.unique(name[keep])]
            boot = [np.mean(1 / r[np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])]) for _ in range(500)]
            T[label][how] = dict(mrr=float(np.mean(1 / r)), r1=float(np.mean(r == 1)), low=float(np.quantile(boot, 0.025)), high=float(np.quantile(boot, 0.975)), median=float(np.median(r)))
            v = T[label][how]
            line += f" | {how:5s} MRR {v['mrr']:.3f} [{v['low']:.3f}, {v['high']:.3f}] R@1 {100 * v['r1']:5.1f} median rank {v['median']:.0f}"
        print(line, flush=True)
        f.write_text(json.dumps(T, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(Path(sys.argv[2]))
    else:
        from siclip import export

        d = export(*sys.argv[1:])
        subprocess.run([str(Path("outputs/slp_redesign/venv_siclip/bin/python").absolute()), "-u", __file__, "score", str(d)], check=True, env=dict(os.environ, PYTHONPATH=".:src"))
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
