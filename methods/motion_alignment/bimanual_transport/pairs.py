import torch
from ..bidiflow_llm import PATCH_DIM, sample_smooth_gp_noise


def sample(lengths, texts, rng):
    buckets = {}
    for i, n in enumerate(lengths):
        buckets.setdefault(n, []).append(i)
    while True:
        i = int(rng.integers(len(texts)))
        others = [j for j in buckets[lengths[i]] if texts[i] != texts[j]]
        if not others:
            others = sorted(
                (j for j, t in enumerate(texts) if t != texts[i]),
                key=lambda j: abs(lengths[j] - lengths[i]),
            )[:8]
        yield [i, int(rng.choice(others))]


def paired_noise(mask, ell, shared=True):
    ns = mask.sum(1).tolist()
    if len(ns) != 2:
        raise ValueError("one pair expected")

    def draw(n):
        return sample_smooth_gp_noise((1, n, PATCH_DIM), device=mask.device, ell=ell)[0]

    draws = []
    for _ in range(2):
        a = draw(ns[0])
        draws.extend([a, a if shared and ns[0] == ns[1] else draw(ns[1])])
    return torch.nn.utils.rnn.pad_sequence(draws, batch_first=True)
