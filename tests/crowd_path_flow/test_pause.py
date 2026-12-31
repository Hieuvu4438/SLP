"""A training that was interrupted ends where the uninterrupted one ends, bit for bit."""

import numpy as np
import pytest
import torch

from methods.crowd_path_flow.pause import resume, store


def run(steps, rest=None, at=None, back=None):
    torch.manual_seed(0)
    net, rng = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.5), torch.nn.Linear(8, 1)), {"people": np.random.default_rng(0)}
    named = list(net.named_parameters())
    ema = {n: q.detach().clone() for n, q in named}
    opt = torch.optim.AdamW([dict(params=[named[0][1]], lr=1e-2), dict(params=[q for _, q in named[1:]], lr=3e-2)])
    done = resume(back, named, ema, opt, rng) if back else 0
    for k in range(done, steps):
        opt.param_groups[0]["lr"] = 1e-2 / (k + 1)
        opt.zero_grad()
        (net(torch.randn(3, 4)) * float(rng["people"].random())).square().mean().backward()
        opt.step()
        for n, q in named:
            ema[n].lerp_(q.detach(), 0.1)
        if k + 1 == at:
            store(rest, k + 1, named, ema, opt, rng)
    return {n: q.detach() for n, q in named}, ema


def test_an_interrupted_training_ends_at_the_same_weights(tmp_path):
    whole, whole_ema = run(20, tmp_path / "a/rest.pt", 9)
    again, again_ema = run(20, back=tmp_path / "a/rest.pt")
    assert all(torch.equal(whole[n], again[n]) and torch.equal(whole_ema[n], again_ema[n]) for n in whole)
    assert [f.name for f in (tmp_path / "a").iterdir()] == ["rest.pt"]


def test_the_state_of_another_training_is_refused(tmp_path):
    run(3, tmp_path / "rest.pt", 2)
    net = torch.nn.Linear(2, 2)
    named = list(net.named_parameters())
    with pytest.raises(ValueError, match="another training"):
        resume(tmp_path / "rest.pt", named, {}, torch.optim.AdamW(net.parameters()), {"people": np.random.default_rng(0)})
