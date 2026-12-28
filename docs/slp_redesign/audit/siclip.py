"""SiCLIP R@1, the content score that MaDiS and SEEL publish, for any stored validation output.

release    the released scorer as it is, batches of 45 in the order of the split: comparable with the published columns.
           Its length mask is taken from the wrong axis (methods/motion_alignment/.../01_evaluator.md), so that most of the
           score on How2Sign does not depend on the text; real motion does not reach the top either.
corrected  the mask on the right axis, motion -> sentence, a sentence with the same text counts as right. Chance is 2.2 %.
frechet    Frechet distance between the features this scorer gives to generated and to real motion (one per token of four frames, all
           clips together): how far the motions of a system as a whole are from those of people, by an evaluator that is not ours.
usage: siclip.py <corpus> <system>[::label] [...] [--gpu]      systems as in parts.outputs; runs in outputs/slp_redesign/venv_siclip
           (python -m venv --system-site-packages, then transformers==4.51.0 pytorch_lightning==2.4.0)
Results are also kept in outputs/slp_redesign/siclip_<corpus>.json.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

TMP = Path("/dev/shm/siclip")


def export(c, *names):
    from kit import split
    from parts import outputs

    sp, tag = split(c), {a.split("::")[0]: a.split("::")[-1] for a in names}
    Z = {a: outputs(c, a, sp) for a in tag}
    Z = {"GT": outputs(c, "GT", sp), **{a: z for a, z in Z.items() if a != "GT"}}  # real motion comes first: the others are held against it
    tag = {a: tag.get(a, a) for a in Z}
    ids = [i for i in range(len(sp.inputs)) if all(i in z for z in Z.values())]
    d = TMP / f"{c}_{os.getpid()}"  # its own folder: several may run at a time
    d.mkdir(parents=True, exist_ok=True)
    for a, z in Z.items():
        np.savez(d / f"{list(tag).index(a)}.npz", **{str(i): np.asarray(z[i], np.float32) for i in ids})
    (d / "manifest.json").write_text(json.dumps(dict(corpus=c, ids=ids, texts=[sp.inputs[i]["text"] for i in ids], names=list(tag.values()))))
    return d


def frechet(a, b):
    from scipy.linalg import sqrtm

    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ca, cb = np.cov(a.T), np.cov(b.T)
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb - 2 * np.real(sqrtm(ca @ cb))))


def score(d, gpu):
    import inspect
    import textwrap

    import torch
    from configs.experiments.morae_slp import score_ssl_siclip as S
    from slp.data.sign_smplx import load_stats

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 6)))
    if not gpu:
        from lightning_fabric.utilities.device_dtype_mixin import _DeviceDtypeModuleMixin as Lightning

        Lightning.cuda = torch.nn.Module.cuda = torch.Tensor.cuda = lambda self, *a, **k: self
    m = json.loads((d / "manifest.json").read_text())
    root = Path.cwd()
    model, size, stats, crop = S.load_scorer(m["corpus"])
    source = load_stats(root / "third_party/SOKE/deps/stats")
    fn = type(model).get_clip_logits
    code, ns = textwrap.dedent(inspect.getsource(fn)), dict(fn.__globals__)
    assert code.count("motion_mask.squeeze(0)") == 1
    exec(code.replace("motion_mask.squeeze(0)", "motion_mask.squeeze(2)"), ns)
    text = np.array(m["texts"])

    class Right:  # keeps the corrected similarity [sentence, motion] of every batch
        def __init__(self):
            self.keep, self.seen = [], []

        def val_clip_forward(self, data):
            h = model.pose_proj.register_forward_hook(lambda m, i, o: self.seen.extend(torch.nn.functional.normalize(v[: n // 4], dim=-1).float().cpu().numpy() for v, n in zip(o, data["length"])))
            self.keep.append(ns["get_clip_logits"](model, data)[1])
            h.remove()
            return self.keep[-1]

    print(f"{m['corpus']}: {len(text)} clips, batches of {size}", flush=True)
    real = None
    for k, name in enumerate(m["names"]):
        with np.load(d / f"{k}.npz") as z:
            x = [z[str(i)] for i in m["ids"]]
        r = S.evaluate(model, size, m["texts"], x, source, stats, crop)["recall"]
        right, hit = Right(), []
        S.evaluate(right, size, m["texts"], x, source, stats, crop)
        for b, s in enumerate(right.keep):
            t = text[b * size : b * size + s.shape[1]]
            hit += (t[s.argmax(0).cpu().numpy()] == t).tolist()
        f = root / f"outputs/slp_redesign/siclip_{m['corpus']}.json"
        T = json.loads(f.read_text()) if f.exists() else {}
        seen = np.concatenate(right.seen)
        real = seen if k == 0 else real
        T[name] = dict(release=float(r["R@1"]), release5=float(r["R@5"]), corrected=100 * float(np.mean(hit)), frechet=1000 * frechet(seen, real), n=len(text))
        f.write_text(json.dumps(T, indent=1, ensure_ascii=False))
        print(f"   {name:34s} release R@1 {r['R@1']:5.1f} R@5 {r['R@5']:5.1f} | corrected R@1 {100 * np.mean(hit):5.1f} | Frechet x 1000 {T[name]['frechet']:6.2f}", flush=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--gpu"]
    gpu = "--gpu" in sys.argv
    if a[0] == "score":
        score(Path(a[1]), gpu)
    else:
        d = export(*a)
        env = dict(os.environ, PYTHONPATH=".:src")
        subprocess.run([str(Path("outputs/slp_redesign/venv_siclip/bin/python").absolute()), "-u", __file__, "score", str(d), *["--gpu"] * gpu], check=True, env=env)
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
