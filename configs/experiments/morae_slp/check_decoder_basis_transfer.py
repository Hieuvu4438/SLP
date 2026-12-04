"""Check whether one decoder readout subspace transfers across latent calibrations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def response(axes, gram):
    return (torch.einsum("ir,sij,jr->s", axes, gram, axes) / axes.shape[1]).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("oracle", type=Path, help="Directory with phoenix and csl oracle results")
    p.add_argument("--phoenix-codec", type=Path, required=True)
    p.add_argument("--csl-codec", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    names = ("phoenix", "csl")
    bases = [torch.load(args.oracle / d / "basis.pt", weights_only=True, map_location="cpu")
             for d in names]
    a, b = [torch.load(p, weights_only=True, map_location="cpu", mmap=True)["model"]
            for p in (args.phoenix_codec, args.csl_codec)]
    same = all(k in b and torch.equal(x, b[k]) for k, x in a.items() if k.startswith("decoder."))
    if not same:
        raise ValueError("This check assumes both spaces share the same native decoder")
    lo, hi = [x["latent_std"] for x in (a, b)]
    scale = lo / hi
    t = {"same_decoder_weights": same,
         "mean_max_abs_diff": (a["latent_mean"] - b["latent_mean"]).abs().max().item(),
         "std_ratio_range": [scale.min().item(), scale.max().item()]}
    for tag, ref, source, ratio in zip(names, bases, bases[::-1], (1 / scale, scale), strict=True):
        axis = ref["basis"]
        transferred = torch.linalg.qr(source["basis"] * ratio[:, None]).Q
        t[tag] = {"in_domain": response(axis, ref["heldout_moments"]),
                  "transferred": response(transferred, ref["heldout_moments"]),
                  "overlap": (axis.T @ transferred).square().sum().item() / axis.shape[1]}
    (args.oracle / "cross_corpus.json").write_text(json.dumps(t, indent=2) + "\n")
    print(t)


if __name__ == "__main__":
    main()
