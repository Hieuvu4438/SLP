"""Replay the pilot sampler without the GPU. Counts are before gradient-norm filtering."""

from pathlib import Path
import json
import numpy as np
import torch
from .train import donors


def count(folder, ds, batch):
    cache = torch.load(folder / ds / "train.pt", map_location="cpu", weights_only=True)
    pool = donors(cache, ds)
    lengths = np.array(list(map(len, cache["y"])))
    valid = np.asarray([int(m.sum()) >= 16 for m in cache["observed"]])
    rng = np.random.default_rng(0)
    donor_rng = np.random.default_rng(1800)
    eligible = []
    for _ in range(600 * 8 // batch):
        sample = rng.integers(len(lengths), size=batch * 8)
        bucket = int(rng.integers(8))
        idx = sample[lengths[sample].argsort()].reshape(8, batch)[bucket]
        for i in idx:
            if pool[i] and valid[donor_rng.choice(pool[i])]:
                eligible.append(i)
    return dict(
        eligible_train=sum(map(bool, pool)),
        sampled=4800,
        eligible_samples=len(eligible),
        unique=len(set(eligible)),
    )


if __name__ == "__main__":
    folder = Path("outputs/motion_alignment/bind")
    result = {d: count(folder, d, 4 if d == "csl" else 2) for d in ["csl", "phoenix", "how2sign"]}
    print(result)
    (folder / "exposure.json").write_text(json.dumps(result, indent=2))
