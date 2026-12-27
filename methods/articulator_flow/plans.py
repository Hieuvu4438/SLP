"""Plans of signs as tensors: [still part at the start, signs in order, still part at the end] for every clip."""

from __future__ import annotations

import gzip
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

RARE, START, END = 0, 1, 2
GAP = "<gap>"  # an item of a plan: the way from the core of one sign to the core of the next


def evidence_of_names(index: dict[str, int], plans: list[list | None], evidence: list[list[float] | None], over: float = 2.0, lean: float = 5.0) -> tuple[torch.Tensor, torch.Tensor]:
    """how clearly every sign is signed in the training clips: its mean evidence over all uses, and over those uses where it is signed
    at all (evidence above `over`). The second leans on the mean of all names as if that had been seen `lean` times more: a name with
    few such uses is asked for like the others"""
    use = [(index.get(w, RARE), z) for q, e in zip(plans, evidence, strict=True) if q and e for (w, *_), z in zip(q, e, strict=True)]
    at, z = torch.tensor([k for k, _ in use], dtype=torch.long), torch.tensor([v for _, v in use], dtype=torch.float)
    out = []
    for keep, pull in ((torch.ones_like(z, dtype=torch.bool), 0.0), (z > over, lean)):
        total = torch.zeros(len(index)).index_add_(0, at[keep], z[keep])
        count = torch.zeros(len(index)).index_add_(0, at[keep], torch.ones(int(keep.sum())))
        out.append((total + (pull * z[keep].mean() if pull and keep.any() else 0.0)) / (count + pull).clamp_min(1))
    return out[0], out[1]


def signers(corpus: str, names: list[str], root: str | Path) -> list[str]:
    """who signs a TRAINING clip: from the training annotations (PHOENIX) or the clip name (CSL-Daily, How2Sign)"""
    if corpus == "phoenix":
        f = Path(root) / "phoenix14t.train"
        with (gzip.open if f.read_bytes()[:2] == b"\x1f\x8b" else open)(f, "rb") as h:
            who = {r["name"]: r["signer"] for r in pickle.load(h)}
        return [who[n] for n in names]
    return [m.group(1) if (m := re.search(r"_P(\d+)_" if corpus == "csl" else r"-(\d+)-rgb", n)) else "?" for n in names]


class SignBook:
    """names -> entries and word pieces; a name with fewer than `least` training clips shares one entry and keeps its pieces"""

    def __init__(self, names: list[str], tok, longest: int = 8):
        self.names, self.tok, self.longest = list(names), tok, longest
        self.index = {g: k + 3 for k, g in enumerate(self.names)}
        self.known: dict[str, list[int]] = {}

    @classmethod
    def of(cls, plans: list[list[str]], tok, least: int = 5) -> SignBook:
        n = Counter(g for q in plans for g in set(q))
        return cls(sorted(g for g, k in n.items() if k >= least), tok)

    def __len__(self) -> int:
        return len(self.names) + 3

    def pieces(self, name: str) -> list[int]:
        if name not in self.known:
            i = self.tok.tokenizer(name.lower().replace("-", " "), add_special_tokens=False)["input_ids"][: self.longest]
            self.known[name] = [self.tok.tok_to_emb.get(q, self.tok.pad_emb_id) for q in i]
        return self.known[name]

    def batch(self, plans: list[list[str]], borders: list[np.ndarray] | None = None, device="cpu") -> dict[str, Tensor]:
        """borders: per clip [signs, 2] as fractions of the clip -> `log_len` in fractions, `cut` [B,K,2]"""
        k = max(map(len, plans)) + 2
        sign = torch.zeros(len(plans), k, dtype=torch.long)
        pieces = torch.full((len(plans), k, self.longest), -1)
        item, cut = torch.zeros(len(plans), k, dtype=torch.bool), torch.zeros(len(plans), k, 2)
        for b, q in enumerate(plans):
            n = len(q)
            sign[b, 0], sign[b, n + 1], item[b, : n + 2] = START, END, True
            for j, g in enumerate(q):
                sign[b, j + 1] = self.index.get(g, RARE)
                p = self.pieces(g)
                pieces[b, j + 1, : len(p)] = torch.tensor(p, dtype=torch.long)
            if borders is not None:
                c = torch.as_tensor(np.asarray(borders[b], np.float32).reshape(-1, 2))
                e = torch.cat([c[:1, 0], c[1:, 0], c[-1:, 1]]) if n else torch.zeros(1)  # a sign lasts until the next one begins
                cut[b, : n + 2, 0] = torch.cat([torch.zeros(1), e])
                cut[b, : n + 2, 1] = torch.cat([e, torch.ones(1)])
        out = dict(sign=sign, pieces=pieces, item=item)
        if borders is not None:
            out["cut"] = cut
        return {k: v.to(device) for k, v in out.items()}
