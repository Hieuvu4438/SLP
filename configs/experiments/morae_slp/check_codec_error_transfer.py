"""Compare the error structure of outside-fold generators and the native V3 rollout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def descriptors(error):
    centered = error.float() - error.float().mean(0)
    d = centered.shape[-1]
    x = centered.reshape(-1, d)
    c = x.T @ x / len(x)
    off = c - torch.diag(c.diag())
    lag = [(centered[:, i:] * centered[:, :-i]).sum() /
           ((centered[:, i:].square().sum() * centered[:, :-i].square().sum()).sqrt().clamp_min(1e-7))
           for i in (1, 2, 4, 8)]
    spectrum = torch.fft.rfft(centered, dim=1)
    power = spectrum.abs().square().mean((0, 2))
    return c, off, torch.stack(lag), power / power.sum().clamp_min(1e-8)


def gram_alignment(a, b):
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--basis", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    stored = torch.load(args.directory / "coding_examples.pt", weights_only=True, map_location="cpu")
    axes = torch.load(args.basis, weights_only=True, map_location="cpu")["basis"]
    fit = stored["fit"]["residual"]
    dev = stored["dev"]["residual"]
    truth = stored["dev"]["v3_residual"]
    a, b, c = [descriptors(e) for e in (fit, dev, truth)]
    variants = ("oof_train", "coarse_dev", "v3_dev")
    result = {"lags": [1, 2, 4, 8], "coarse_train_vs_coarse_dev": {}, "coarse_train_vs_v3_dev": {},
              "error_structure": {}}
    for name, signals in zip(variants, (a, b, c), strict=True):
        cov, off, lag, spectral = signals
        hand_share = (axes.T @ cov @ axes).trace() / cov.trace().clamp_min(1e-7)
        result["error_structure"][name] = {"lag_correlations": lag.tolist(),
                                           "low_frequency_fraction": float(spectral[:5].sum()),
                                           "hand_subspace_energy_fraction": float(hand_share)}
    for name, other in (("coarse_train_vs_coarse_dev", b), ("coarse_train_vs_v3_dev", c)):
        result[name] = {"channel_covariance_cosine": gram_alignment(a[0], other[0]),
                        "off_diagonal_cosine": gram_alignment(a[1], other[1]),
                        "power_spectrum_cosine": gram_alignment(a[3], other[3])}
    (args.directory / "error_transfer.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
