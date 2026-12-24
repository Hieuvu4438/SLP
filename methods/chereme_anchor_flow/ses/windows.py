"""Gloss windows for TRAIN clips, stored as fractions of the cached clip length.

phoenix: RWTH forced alignment of the real video, CTC reader for clips it does not cover.
csl:     CTC reader forced alignment.
Usage: python -m methods.chereme_anchor_flow.ses.windows --corpus csl --reader R.pt --cache-dir C --out F.pt
"""

import argparse
import pickle
import gzip
import re
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from torch.nn.utils.rnn import pad_sequence

from ..geometry import unpack_chereme_state
from ..train import _preload_split, atomic_save
from .reader import GlossReader, ctc_windows, reader_features

RAW = Path("data/raw/soke/Phoenix_2014T")
ARCHIVE = Path("outputs/morae_slp/lexical_bridge/phoenix/rwth_multistream.tar.gz")


def _glosses(corpus):
    import yaml

    from slp.data.sign_smplx import load_sign_smplx_split

    from ..train import CORPORA

    sp = load_sign_smplx_split(yaml.safe_load(Path(CORPORA[corpus][0]).read_text()), "train")
    return [x["gloss"].split() for x in sp.inputs], [x["name"] for x in sp.inputs]


def _rwth(names, gloss):
    """Windows on the cropped 4-multiple pose timeline, in frames."""
    from configs.experiments.morae_slp.audit_rwth_gloss_alignment import alignments, gloss_segments

    lab, frames = alignments(ARCHIVE, "train")
    out = {}
    for i, name in enumerate(names):
        fr = sorted(frames.get(name, []))
        files = sorted((RAW / name).glob("images*.pkl"))
        if not fr or not files or any(k != j for j, (k, _) in enumerate(fr, 1)):
            continue
        seg = gloss_segments(fr, lab)
        if [s[0] for s in seg] != gloss[i]:
            continue
        src = np.array([int(p.stem.removeprefix("images")) - 1 for p in files])
        n = len(src)
        if n < 40:
            src = src[np.linspace(0, n - 1, 40, dtype=int)]
        elif n > 400:
            src = src[np.linspace(0, n - 1, 400, dtype=int)]
        else:
            u = n // 4 * 4
            src = src[(n - u) // 2 : (n - u) // 2 + u]
        rows = []
        for g, lo, hi in seg:
            k = np.flatnonzero((src >= lo) & (src < hi))
            if len(k) >= 4:
                rows.append((g, int(k[0]), int(k[-1]) + 1))
        out[i] = rows
    return out


@torch.no_grad()
def _reader(path, cache, gloss, todo):
    d = torch.load(path, map_location="cpu", weights_only=False)
    ix = {g: k for k, g in enumerate(d["vocab"])}
    net = GlossReader(81, len(ix)).cuda().eval()
    net.load_state_dict(d["state"])
    todo = sorted((i for i in todo if gloss[i] and all(g in ix for g in gloss[i])), key=lambda i: len(cache["state3d"][i]))
    lps = {}
    for s in range(0, len(todo), 64):
        ids = todo[s : s + 64]
        xs = []
        for i in ids:
            f = reader_features(unpack_chereme_state(cache["state3d"][i].float()[None].cuda()))[0]
            # cached state is every second frame, the reader expects the full rate
            xs.append(torch.nn.functional.interpolate(f.T[None], size=2 * len(f), mode="linear", align_corners=True)[0].T)
        v = pad_sequence([torch.ones(len(x), dtype=torch.bool) for x in xs], batch_first=True).cuda()
        lp, n = net(pad_sequence(xs, batch_first=True), v)
        for k, i in enumerate(ids):
            lps[i] = lp[k, : int(n[k])].cpu().numpy()
    w = Parallel(n_jobs=6)(delayed(ctc_windows)(lps[i], [ix[g] for g in gloss[i]], 2 * len(cache["state3d"][i])) for i in todo)
    return {i: [(g, a, b) for g, (a, b) in zip(gloss[i], r)] for i, r in zip(todo, w) if r is not None}


def signers(corpus, names):
    if corpus == "phoenix":
        rows = pickle.load(gzip.open("data/processed/madis/Phoenix_2014T/phoenix14t.train", "rb"))
        who = {r["name"]: r["signer"] for r in rows}
        return [who[n] for n in names]
    return [re.search(r"_P(\d+)_", n).group(1) for n in names]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", choices=("phoenix", "csl"), required=True)
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cache = torch.load(a.cache_dir / a.corpus / "train.pt", map_location="cpu", weights_only=True)
    gloss, names = _glosses(a.corpus)
    if names != cache["names"]:
        raise ValueError("cache and split list different clips")
    found = _rwth(names, gloss) if a.corpus == "phoenix" else {}
    n0 = len(found)
    found.update(_reader(a.reader, cache, gloss, [i for i in range(len(names)) if i not in found]))
    rows = []
    for i in range(len(names)):
        n = 4 * len(cache["y"][i])
        rows.append([(g, max(0.0, lo / n), min(1.0, hi / n)) for g, lo, hi in found.get(i, []) if lo < n - 2 and hi - lo >= 4])
    atomic_save(dict(windows=rows, names=names, gloss=gloss, signer=signers(a.corpus, names)), a.out)
    print(a.corpus, "clips", len(names), "from RWTH", n0, "with windows", sum(bool(r) for r in rows), "signs", sum(map(len, rows)), "of", sum(map(len, gloss)))


if __name__ == "__main__":
    main()
