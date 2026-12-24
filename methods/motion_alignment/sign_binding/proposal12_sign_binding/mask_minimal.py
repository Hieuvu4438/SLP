"""Tensor-only counterexample. No weights, datasets, or dependence on MaDiS."""

import torch

torch.manual_seed(42)
# After text pooling, score indices are [query, candidate, time].
values = torch.randn(3, 3, 5, dtype=torch.float64)
lengths = torch.tensor([2, 5, 3])
perm = torch.tensor([2, 0, 1])


def aggregate(x, length, axis):
    mask = (torch.arange(x.shape[-1])[None, :] < length[:, None])[None, :, None, :]
    w = mask.squeeze(axis)
    return (x * w).sum(-1) / w.sum(-1)


for lengths_for_case in [lengths, torch.tensor([3, 3, 3])]:
    matrices = []
    for axis in [0, 2]:
        a = aggregate(values, lengths_for_case, axis)
        b = aggregate(values[:, perm], lengths_for_case[perm], axis)
        err = (b - a[:, perm]).abs().max().item()
        print(lengths_for_case.tolist(), axis, err)
        if axis == 2 or lengths_for_case.unique().numel() == 1:
            assert err == 0.0
        else:
            assert err > 0.01
        matrices.append(a)
    assert torch.equal(matrices[0].diag(), matrices[1].diag())
