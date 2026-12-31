"""Cached latents and 3D states of the training clips as batches.

Taken unchanged from methods/chereme_anchor_flow/train.py (V23); only what is used here was kept.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from .language import Qwen3TokenizerAdapter

CORPORA = {
    "phoenix": ("configs/data/phoenix_smplx.yaml", 0),
    "csl": ("configs/data/csl_smplx.yaml", 1),
    "how2sign": ("configs/data/how2sign_smplx_soke.yaml", 2),
}


def atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def cosine_warmup(step: int, warmup: int, total: int, min_fac: float = 0.05) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_fac + 0.5 * (1.0 - min_fac) * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))


def _sample_bucket_indices(lens: np.ndarray, batch: int, rng: np.random.Generator) -> list[int]:
    cands = rng.integers(len(lens), size=batch * 8)
    cands = cands[lens[cands].argsort()]
    bkt = int(rng.integers(8))
    return cands[bkt * batch : (bkt + 1) * batch].tolist()


def _resample_seq_1d(x: Tensor, new_len: int) -> Tensor:
    if len(x) == new_len or len(x) <= 1:
        return x.float()
    return F.interpolate(x.float().T.unsqueeze(0), size=new_len, mode="linear", align_corners=True)[0].T


def _collate_cache(
    cache: dict,
    indices: list[int],
    tok: Qwen3TokenizerAdapter,
    dev: torch.device,
    *,
    speed_aug: float = 0.0,
    rng: np.random.Generator | None = None,
):
    ys = [cache["y"][i] for i in indices]
    s3 = [cache["state3d"][i] for i in indices]
    if speed_aug > 0.0 and rng is not None:
        ys_w, s3_w = [], []
        for yi, si in zip(ys, s3, strict=True):
            fac = float(rng.uniform(1.0 - speed_aug, 1.0 + speed_aug))
            nm = max(10, min(100, int(round(len(yi) * fac))))
            ys_w.append(_resample_seq_1d(yi, nm))
            s3_w.append(_resample_seq_1d(si, nm * 2))
        ys, s3 = ys_w, s3_w
    texts = [cache["texts"][i] for i in indices]
    y_lens = torch.tensor([len(v) for v in ys], dtype=torch.long)
    s2_lens = torch.tensor([len(v) for v in s3], dtype=torch.long)
    pmask = (torch.arange(int(y_lens.max()))[None] < y_lens[:, None]).to(dev)
    s2mask = (torch.arange(int(s2_lens.max()))[None] < s2_lens[:, None]).to(dev)
    y = pad_sequence(ys, batch_first=True).to(dev).float()
    state_packed = pad_sequence(s3, batch_first=True).to(dev).float()
    tids, tmask = tok.encode_batch(texts, device=dev)
    lang = torch.tensor([cache["lang"][i] for i in indices], dtype=torch.long, device=dev)
    return y, state_packed, pmask, s2mask, tids, tmask, lang, y_lens.to(dev), texts
